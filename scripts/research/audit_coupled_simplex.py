#!/usr/bin/env python3
"""Independent CPU audit of frozen Coupled Normal Simplex Rescue.

Never imports the producer/evaluator. Every saved simplex map is reconstructed
from its weights and original FP32 vertices in FP64; first-order simplex KKT
conditions certify all kept tokens. Fixed first cal/normal/anomaly records in
each class/seed receive 8 uniformly spaced token checks against full original
banks (SciPy cdist FP64) and independently initialized SciPy SLSQP. All scores,
thresholds, decisions, inherited GT-grid intersections and bootstrap statistics
are recomputed. GT arrays are inherited, hash-bound post-seal evidence; this
script does not decode native GT/RGB or run an encoder/GPU.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

ARMS = ['raw_two_layer', 'joint_nearest', 'independent_simplex',
        'coupled_simplex', 'mismatched_simplex']
CLASSES = ['capsules', 'cashew']
SEEDS = [0, 1, 2]
PARENTS = {'protocol.json', 'cohort.json', 'prediction_seal.json',
           'predictions/manifest.json', 'feature_manifest.json', 'bank_manifest.json'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, obj):
    with Path(path).open('x') as stream:
        json.dump(obj, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def need(ok, why):
    if not bool(ok):
        raise AssertionError(why)


class Audit:
    def __init__(self, seconds=900):
        self.start = time.monotonic()
        self.seconds = seconds
        self.checks = 0
        self.numeric_comparisons = 0
        self.errors = {}
        self.inputs = {}

    def check(self, ok, why):
        self.checks += 1
        need(ok, why)
        need(time.monotonic()-self.start < self.seconds, 'audit wall cap')

    def close(self, actual, expected, field, tol=1e-12, family='exact_score_stat'):
        a = np.asarray(actual, dtype=np.float64)
        b = np.asarray(expected, dtype=np.float64)
        self.check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), field+':shape/finite')
        error = float(np.max(np.abs(a-b))) if a.size else 0.0
        self.numeric_comparisons += a.size
        old = self.errors.get(family, {'max_abs_error': -1})
        if error > old['max_abs_error']:
            self.errors[family] = dict(max_abs_error=error, field=field, tolerance=tol)
        self.check(error <= tol, field+':numeric '+str(error))

    def equal(self, a, b, field):
        if isinstance(b, dict):
            self.check(isinstance(a, dict) and set(a) == set(b), field+':keys')
            for key in b:
                self.equal(a[key], b[key], field+':'+str(key))
        elif isinstance(b, (list, tuple)):
            self.check(isinstance(a, (list, tuple)) and len(a) == len(b), field+':length')
            for i, value in enumerate(b):
                self.equal(a[i], value, field+':'+str(i))
        elif isinstance(b, (bool, np.bool_)):
            self.check(isinstance(a, (bool, np.bool_)) and bool(a) == bool(b), field)
        elif isinstance(b, (int, np.integer)):
            self.check(isinstance(a, (int, np.integer)) and not isinstance(a, bool) and a == b, field)
        elif isinstance(b, (float, np.floating)):
            self.close(a, b, field)
        else:
            self.check(a == b, field)

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        key = str(path)
        h = sha(path)
        if expected is not None:
            self.check(h == expected, 'sha:'+key)
        if key in self.inputs:
            self.check(h == self.inputs[key], 'changed during read:'+key)
        self.inputs[key] = h
        return h

    def final_hashes(self):
        for path, expected in self.inputs.items():
            self.check(sha(path) == expected, 'input changed:'+path)


def q95(values):
    # Independent linear interpolation at 0.95*(n-1), not np.quantile.
    a = sorted(float(x) for x in values)
    p = (len(a)-1)*.95
    lo, hi = math.floor(p), math.ceil(p)
    return a[lo]+(a[hi]-a[lo])*(p-lo)


def top1(grid):
    a = sorted(np.asarray(grid).ravel().tolist())
    k = max(1, len(a)//100)
    return math.fsum(a[-k:])/k


def residual_and_kkt(q, vertices, weights, a, tag, divisor):
    """Direct weighted-vector residual and simplex first-order optimality.

    g_j=(v_j-q) dot (Vw-q)/divisor. A feasible w is globally optimal
    for the convex objective iff every g_j >= ||Vw-q||^2/divisor.
    This uses no face enumeration, pseudoinverse or producer Gram code.
    """
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(vertices, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    a.check(w.shape == v.shape[:2] and q.shape == (len(v), v.shape[2]), tag+':shape')
    a.check(np.isfinite(w).all() and w.min() >= -1e-10, tag+':feasible_nonnegative')
    a.close(w.sum(1), np.ones(len(w)), tag+':sum1', 1e-8, 'weights')
    displacement = np.sum(v*w[:, :, None], axis=1)-q
    objective = np.sum(displacement*displacement, axis=1)/divisor
    slopes = np.sum((v-q[:, None, :])*displacement[:, None, :], axis=2)/divisor
    violation = np.maximum(objective-slopes.min(1), 0)
    a.close(violation, np.zeros(len(w)), tag+':KKT', 1.0001e-8, 'kkt')
    return objective


def slsqp(q, vertices):
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(vertices, dtype=np.float64)
    k = len(v)
    opt = minimize(lambda w: float(np.sum((w@v-q)**2)), np.full(k, 1/k),
        jac=lambda w: 2*((w@v-q)@v.T), method='SLSQP', bounds=[(0, 1)]*k,
        constraints={'type': 'eq', 'fun': lambda w: float(np.sum(w)-1),
                     'jac': lambda w: np.ones(k)},
        options={'ftol': 1e-13, 'maxiter': 400})
    need(opt.success, 'independent SLSQP failed:'+opt.message)
    need(opt.x.min() >= -1e-9 and abs(opt.x.sum()-1) < 1e-8, 'SLSQP feasibility')
    return float(np.sum((opt.x@v-q)**2))


def prediction_audit(p, run, protocol, a):
    a.check(p['status'] == 'FROZEN' and p['arms'] == ARMS and p['classes'] == CLASSES and p['seeds'] == SEEDS, 'protocol fixed schema')
    a.check(p['new_encoder_forwards'] == p['training_updates'] == p['new_images'] == 0, 'no new data/model')
    a.check(set(p['parent_sha256']) == PARENTS, 'six fixed parent identities')
    root = Path(p['source_run'])
    for name, expected in p['parent_sha256'].items():
        a.bind(root/name, expected)
    a.bind(protocol)
    source = Path(protocol).parent/'source'
    a.bind(source/'coupled_normal_simplex.py', p['runner_sha256'])
    a.bind(source/'evaluate_coupled_simplex.py', p['evaluator_sha256'])
    seal = read(run/'prediction_seal.json')
    a.bind(run/'prediction_seal.json')
    a.check(seal['status'] == 'SEALED_BEFORE_LABEL_EVALUATION', 'pre-GT seal')
    a.equal(seal['protocol_sha256'], sha(protocol), 'sealed protocol')
    a.equal(seal['runner_sha256'], p['runner_sha256'], 'sealed producer')
    for key in ['encoder_forwards', 'training_updates', 'GT_decodes', 'fit_images']:
        a.equal(seal[key], 0, 'seal:'+key)
    a.equal(seal['records'], 504, 'seal records')
    a.equal(seal['nearest_source_searches'], 2016, 'source search count')
    a.check(seal['elapsed_seconds'] < p['wall_seconds'] and seal['peak_gpu_bytes'] <= p['gpu_bytes'], 'producer resource limits')
    a.bind(run/'predictions.json', seal['predictions_sha256'])
    a.bind(run/'thresholds.json', seal['thresholds_sha256'])
    pred = read(run/'predictions.json')
    parents = read(root/'predictions/manifest.json')
    meta = {(r['id'], r['seed']): r for r in parents}
    lookup = {(r['id'], r['seed']): r for r in pred}
    a.check(len(pred) == len(parents) == len(meta) == len(lookup) == 504 and set(meta) == set(lookup), 'complete504 identities')
    cohort = read(root/'cohort.json')
    fm = read(root/'feature_manifest.json')
    features = {r['file']: r for r in fm}
    a.check(len(features) == len(fm), 'unique feature files')
    banks = read(root/'bank_manifest.json')
    a.check(len(banks) == 6 and {(r['class_name'],r['seed']) for r in banks} == {(c,s) for c in CLASSES for s in SEEDS}, 'six banks')
    required = {}
    for r in parents:
        required[str((root/'predictions'/r['file']).resolve())] = r['sha256']
        required[str((root/r['feature_file']).resolve())] = features[r['feature_file']]['sha256']
    for bank in banks:
        required[str((root/bank['file']).resolve())] = bank['sha256']
        for block in bank['blocks']:
            required[str((root/block['feature_file']).resolve())] = features[block['feature_file']]['sha256']
    a.equal(seal['input_sha256'], required, 'producer complete used-input list')
    for path, expected in required.items():
        a.bind(path, expected)
    # All new maps and inherited assets verified before any GT array read.
    for r in pred:
        a.bind(run/r['file'], r['sha256'])
        m = meta[r['id'], r['seed']]
        for field in ['id', 'image', 'class_name', 'seed', 'role', 'feature_file']:
            a.equal(r[field], m[field], 'record identity:'+field)
        a.equal(r['parent_prediction'], m['file'], 'parent prediction')
    sampled = []
    computed = {}
    total_kept = 0
    for cls in CLASSES:
        for seed in SEEDS:
            group = sorted([r for r in pred if r['class_name'] == cls and r['seed'] == seed], key=lambda r:(r['role'] != 'cal',r['id']))
            cal = [r for r in group if r['role'] == 'cal']
            normals = [r for r in group if r['role'] == 'query' and meta[r['id'],seed]['label'] == 0]
            anomalies = [r for r in group if r['role'] == 'query' and meta[r['id'],seed]['label'] == 1]
            a.check(len(cal) == 20 and len(normals) == len(anomalies) == 32, '20cal32N32A:'+cls+str(seed))
            a.check(all(meta[r['id'],seed]['label'] == 0 for r in cal), 'normal-only calibration')
            select = {cal[0]['id'], normals[0]['id'], anomalies[0]['id']}
            br = next(x for x in banks if x['class_name'] == cls and x['seed'] == seed)
            with np.load(root/br['file'], allow_pickle=False) as z:
                bm = z['mid']; bd = z['deep']
            a.check(bm.shape == bd.shape == (br['rows'],384) and bm.dtype == bd.dtype == np.float32, 'bank arrays')
            intervals = []
            source_names = []
            offset = 0
            order = [(name,angle) for name in cohort['references'][cls][str(seed)] for angle in range(0,360,45)]
            a.equal([(x['image'],x['angle']) for x in br['blocks']], order, 'source rotation order')
            a.check(set(cohort['references'][cls][str(seed)]).isdisjoint({r['image'] for r in group}), 'reference/cal/query disjoint')
            for block in br['blocks']:
                with np.load(root/block['feature_file'], allow_pickle=False) as z:
                    m, d = z['mid'], z['deep']
                n = len(m)
                a.check(np.array_equal(bm[offset:offset+n],m) and np.array_equal(bd[offset:offset+n],d), 'bank source bytes')
                if not source_names or source_names[-1] != block['image']:
                    source_names.append(block['image']); intervals.append([offset,offset])
                offset += n; intervals[-1][1] = offset
            a.check(len(intervals) == len(set(source_names)) == 4 and offset == len(bm), 'four unique reference intervals')
            a.equal(source_names, cohort['references'][cls][str(seed)], 'four original source identities/order')
            full_joint = np.concatenate((bm,bd),axis=1).astype(np.float64)
            for r in group:
                m = meta[r['id'],seed]
                tag = r['id']+'|'+str(seed)
                with np.load(root/'predictions'/m['file'], allow_pickle=False) as z:
                    old = z['grid_scores']; keep = z['keep']; native_hw = z['native_hw']; hw = z['grid_hw']; old_score = float(z['image_scores'][0])
                with np.load(root/m['feature_file'], allow_pickle=False) as z:
                    qm = z['mid'][keep].astype(np.float64); qd = z['deep'][keep].astype(np.float64)
                a.check(keep.dtype == np.bool_ and keep.ndim == 1 and keep.sum()>0 and old.shape == (5,*hw), tag+':geometry')
                a.equal(r['grid_hw'], hw.tolist(), tag+':grid_hw')
                a.equal(r['source_names'], source_names, tag+':source names')
                a.equal(r['bank_file'], br['file'], tag+':bank file')
                a.close(r['official_score'], old_score, tag+':inherited official')
                a.close(old_score, top1(old[0]), tag+':independent top1%')
                with np.load(run/r['file'], allow_pickle=False) as z:
                    maps = z['maps']; idx = z['indices']; own_keep = z['keep']; own_intervals = z['intervals']
                    w = z['weights']; wm = z['mid_weights']; wd = z['deep_weights']; ww = z['wrong_weights']
                a.check(np.array_equal(own_keep,keep) and np.array_equal(own_intervals,np.asarray(intervals)), tag+':keep/interval parity')
                a.check(maps.shape == old.shape and np.isfinite(maps).all() and maps.min() >= 0 and maps.max() <= 2+1e-6, tag+':map domain')
                a.check(np.all(maps.reshape(5,-1)[:,~keep] == 0), tag+':masked cells zero')
                a.check(idx.shape == (int(keep.sum()),4) and np.issubdtype(idx.dtype,np.integer), tag+':indices shape')
                for j,(start,end) in enumerate(intervals):
                    a.check(np.all((idx[:,j]>=start)&(idx[:,j]<end)), tag+':index source'+str(j))
                pm = bm[idx].astype(np.float64); pd = bd[idx].astype(np.float64)
                q = np.concatenate((qm,qd),axis=1); v = np.concatenate((pm,pd),axis=2)
                joint = residual_and_kkt(q,v,w,a,tag+':shared',4)
                mid = residual_and_kkt(qm,pm,wm,a,tag+':mid',2)
                deep = residual_and_kkt(qd,pd,wd,a,tag+':deep',2)
                wrong_v = np.concatenate((pm[:,[3,0,1,2]],pd),axis=2)
                wrong = residual_and_kkt(q,wrong_v,ww,a,tag+':mismatch',4)
                expected = np.zeros_like(maps).reshape(5,-1)
                reconstructed_mid = 2*old[1].astype(np.float64)-old[0]
                a.check(reconstructed_mid.min() >= -1e-12, tag+':mid reconstruction lower bound')
                expected[0] = np.sqrt(old[0]*np.maximum(reconstructed_mid,0)).ravel()
                expected[1] = old[3].ravel()
                expected[2,keep] = (mid+deep)/2
                expected[3,keep] = joint
                expected[4,keep] = wrong
                a.close(maps.reshape(5,-1)[:2],expected[:2],tag+':old raw/joint exact')
                a.close(maps.reshape(5,-1)[2:],expected[2:],tag+':all weights reconstruct',1e-10,'reconstruction')
                vertex = np.min(np.sum((v-q[:,None,:])**2,axis=2)/4,axis=1)
                a.check(np.all((mid+deep)/2 <= joint+1e-8) and np.all(joint <= vertex+1e-8), tag+':nested feasible sets')
                a.close(vertex,old[3].ravel()[keep],tag+':saved joint nearest',2e-5,'joint_nn')
                scores = np.max(expected,axis=1)
                witnesses = np.argmax(expected,axis=1)
                a.close(r['scores'],scores,tag+':all max scores',1e-10,'reconstruction')
                # Argmax requires saved map equality; independent residual arithmetic may perturb tied maxima.
                a.check(r['witnesses'] == np.argmax(maps.reshape(5,-1),axis=1).tolist(), tag+':saved map argmax')
                for j,witness in enumerate(r['witnesses']):
                    a.close(expected[j,witness],scores[j],tag+':witness objective',1e-10,'reconstruction')
                computed[r['id'],seed] = dict(official=top1(old[0]), scores=maps.reshape(5,-1).max(1).tolist(),
                    native_hw=native_hw.tolist(), grid_hw=hw.tolist())
                total_kept += int(keep.sum())
                if r['id'] in select:
                    tokens = np.linspace(0,len(q)-1,8,dtype=int)
                    distances = cdist(q[tokens],full_joint,metric='sqeuclidean')/4
                    for j,(begin,end) in enumerate(intervals):
                        oracle = distances[:,begin:end].min(1)
                        selected = distances[np.arange(len(tokens)),idx[tokens,j]]
                        a.close(selected,oracle,tag+':FP64 source NN'+str(j),2e-5,'fp64_nn')
                    for token in tokens:
                        t0 = int(token)
                        goals = [slsqp(qm[t0],pm[t0])/2,slsqp(qd[t0],pd[t0])/2,
                                 slsqp(q[t0],v[t0])/4,slsqp(q[t0],wrong_v[t0])/4]
                        a.close([mid[t0],deep[t0],joint[t0],wrong[t0]],goals,tag+':SLSQP'+str(t0),2e-8,'slsqp')
                    sampled.append(dict(id=r['id'],seed=seed,class_name=cls,role=r['role'],
                        kept_token_ordinals=tokens.tolist(),flat_grid_indices=np.flatnonzero(keep)[tokens].tolist(),
                        source_names=source_names,source_nn_checks=32,slsqp_problems=32))
                del pm,pd,v,wrong_v
            del full_joint,bm,bd
            print(json.dumps(dict(stage='prediction_audit',class_name=cls,seed=seed,elapsed_seconds=time.monotonic()-a.start)),flush=True)
    thresholds = read(run/'thresholds.json')
    a.check(len(thresholds)==6 and len({(r['class_name'],r['seed']) for r in thresholds})==6, 'threshold groups')
    for rec in thresholds:
        cls,seed=rec['class_name'],rec['seed']
        cr=sorted([r for r in pred if r['class_name']==cls and r['seed']==seed and r['role']=='cal'],key=lambda r:r['id'])
        a.equal(rec['cal_ids'],[r['id'] for r in cr],'calibration identities')
        a.close(rec['official'],q95([computed[r['id'],seed]['official'] for r in cr]),'official manual q95')
        a.equal(set(rec['rescue']),set(ARMS),'rescue threshold arms')
        for j,arm in enumerate(ARMS):
            a.close(rec['rescue'][arm],max(computed[r['id'],seed]['scores'][j] for r in cr),'max20:'+arm)
    return pred,meta,computed,thresholds,sampled,total_kept


def metric_audit(p,run,pred,meta,computed,thresholds,a):
    spatial=Path(p['spatial_run'])
    a.bind(spatial/'receipt.json',p['spatial_receipt_sha256'])
    sr=read(spatial/'receipt.json')
    evaluation=run/'evaluation'
    er=read(evaluation/'receipt.json');a.bind(evaluation/'receipt.json')
    a.equal(er['evaluator_sha256'],p['evaluator_sha256'],'evaluator receipt source')
    a.equal(er['seal_sha256'],sha(run/'prediction_seal.json'),'evaluator seal binding')
    a.equal(er['encoder_forwards'],0,'evaluation no encoder')
    a.equal(er['normal_records'],192,'normal decisions')
    a.equal(er['anomaly_records'],192,'anomaly decisions')
    a.equal(er['all_arms_records'],2304,'all evaluated decisions')
    for name,h in er['output_sha256'].items():
        a.bind(evaluation/name,h)
    all_files={str(f.relative_to(evaluation)) for f in evaluation.rglob('*') if f.is_file() and f.name!='receipt.json'}
    a.equal(set(er['output_sha256']),all_files,'complete evaluation output hash list')
    paths={}
    for r in pred:
        if r['role']!='query':continue
        m=meta[r['id'],r['seed']]
        key=m['class_name']+('_A_' if m['label'] else '_N_')+Path(m['image']).stem
        name='arrays/'+key+'.npz';paths[r['id']]=(key,spatial/name)
        a.bind(spatial/name,sr['output_sha256'][name])
    # All 128 inherited evidence-file hashes checked before first array read.
    fractions={}
    for id,(key,path) in paths.items():
        with np.load(path,allow_pickle=False) as z:
            for seed in SEEDS:
                frac=z['gt_fraction_'+str(seed)].ravel()
                a.check(np.isfinite(frac).all() and frac.min()>=0 and frac.max()<=1+1e-6,'GT fraction domain')
                if not meta[id,seed]['label']:a.check(not np.any(frac),'normal GT zero')
                fractions[id,seed]=frac
    tau={(r['class_name'],r['seed']):r for r in thresholds}
    rows=[];changes=[]
    for r in pred:
        if r['role']!='query':continue
        m=meta[r['id'],r['seed']];y=int(m['label']);t=tau[r['class_name'],r['seed']]
        base=computed[r['id'],r['seed']]['official']>t['official']
        with np.load(run/r['file'],allow_pickle=False) as z:maps=z['maps'].reshape(5,-1)
        frac=fractions[r['id'],r['seed']]
        a.check(frac.shape==(maps.shape[1],),'GT/map geometry')
        for j,arm in enumerate(['official']+ARMS):
            if j==0:
                score=computed[r['id'],r['seed']]['official'];threshold=t['official'];active=[];witness=-1;hit=False;whit=False;trigger=base
            else:
                vector=maps[j-1];score=float(max(vector));threshold=t['rescue'][arm]
                active=[i for i,x in enumerate(vector) if x>threshold];witness=int(np.argmax(vector))
                hit=any(frac[i]>0 for i in active);whit=bool(frac[witness]>0);trigger=bool(active)
            alarm=bool(base or trigger);changed=bool(alarm and not base)
            row=dict(id=r['id'],image=r['image'],class_name=r['class_name'],seed=r['seed'],label=y,
                arm=arm,official_score=computed[r['id'],r['seed']]['official'],official_threshold=t['official'],
                score=score,threshold=threshold,baseline_alarm=bool(base),alarm=alarm,changed=changed,
                firing_count=len(active),GT_firing_count=sum(frac[i]>0 for i in active),
                firing_GT_supported=bool(hit),witness_index=witness,witness_GT_supported=whit)
            row['GT_firing_count']=int(row['GT_firing_count']);rows.append(row)
            a.check(not base or alarm,'OR no lost TP/FP')
            if changed:
                changes.append(dict(**row,firing_indices=active,map_file=r['file'],spatial_key=paths[r['id']][0],
                    GT_class='GT_GRID_SUPPORTED' if hit else ('NORMAL_FP' if not y else 'NON_GT_REQUIRES_VISUAL')))
    with (evaluation/'per_image.csv').open(newline='') as f:saved=list(csv.DictReader(f))
    a.check(len(saved)==len(rows)==2304,'2304 csv decisions')
    for got,want in zip(saved,rows):
        a.check(set(got)==set(want),'CSV keys')
        for k,v in want.items():
            if isinstance(v,bool):a.check(got[k]==str(v),'CSV bool:'+k)
            elif isinstance(v,int):a.check(int(got[k])==v,'CSV int:'+k)
            elif isinstance(v,float):a.close(float(got[k]),v,'CSV numeric:'+k)
            else:a.check(got[k]==v,'CSV text:'+k)
    a.equal(read(evaluation/'changes.json'),changes,'all changed records and active GT cells')
    summaries=[];groups=[]
    for arm in ['official']+ARMS:
        rr=[x for x in rows if x['arm']==arm];ch=[x for x in rr if x['changed']]
        s=dict(arm=arm,FP=sum(x['alarm'] and not x['label'] for x in rr),
            FN=sum(not x['alarm'] and x['label'] for x in rr),
            rescued_FN=sum(x['label'] for x in ch),new_FP=sum(not x['label'] for x in ch),
            GT_supported_rescues=sum(x['label'] and x['firing_GT_supported'] for x in ch),
            non_GT_rescues=sum(x['label'] and not x['firing_GT_supported'] for x in ch),
            rescued_unique=sorted({x['id'] for x in ch if x['label']}),
            added_FP_unique=sorted({x['id'] for x in ch if not x['label']}))
        unique=sorted({x['id'] for x in rr});vectors={id:[0,0] for id in unique}
        for x in rr:
            if x['changed']:vectors[x['id']][0 if x['label'] else 1]+=1
        strata=[sorted({x['id'] for x in rr if x['class_name']==cls and x['label']==y}) for cls in CLASSES for y in [0,1]]
        denominator=[sum(x['label'] for x in rr),sum(not x['label'] for x in rr)]
        a.check(denominator==[192,192] and [len(x) for x in strata]==[32]*4,'source bootstrap strata/denominators')
        rng=np.random.default_rng(p['bootstrap_seed']);draws=np.zeros((2000,2))
        for draw in range(2000):
            for stratum in strata:
                counts=np.bincount(rng.integers(0,len(stratum),size=len(stratum)),minlength=len(stratum))
                draws[draw]+=counts@np.asarray([vectors[id] for id in stratum])
        draws/=np.asarray(denominator)
        intervals=[]
        for quantile in [.025,.975]:
            pos=quantile*(len(draws)-1);lo=int(math.floor(pos));hi=int(math.ceil(pos))
            sort=np.sort(draws,axis=0);intervals.append((sort[lo]+(sort[hi]-sort[lo])*(pos-lo)).tolist())
        s['descriptive_bootstrap95_recall_gain_FPR_increase']=intervals;summaries.append(s)
        for cls in CLASSES:
            for seed in SEEDS:
                sub=[x for x in rr if x['class_name']==cls and x['seed']==seed]
                groups.append(dict(arm=arm,class_name=cls,seed=seed,FP=sum(x['alarm'] and not x['label'] for x in sub),
                    FN=sum(not x['alarm'] and x['label'] for x in sub),
                    GT_rescues=sum(x['changed'] and x['label'] and x['firing_GT_supported'] for x in sub)))
    actual=read(evaluation/'summary.json')
    a.equal(actual['arms'],summaries,'summary arms/bootstrap');a.equal(actual['groups'],groups,'all36groups')
    lk={r['arm']:r for r in summaries};c=lk['coupled_simplex'];raw=lk['raw_two_layer']
    empirical=c['rescued_FN']>0 and c['new_FP']==0
    spatial_value=c['GT_supported_rescues']>raw['GT_supported_rescues'] or (c['GT_supported_rescues']==raw['GT_supported_rescues'] and c['non_GT_rescues']<raw['non_GT_rescues'])
    control=all(c['GT_supported_rescues']>lk[k]['GT_supported_rescues'] for k in ['joint_nearest','independent_simplex'])
    for k,v in dict(unique_query_images=128,unique_normal_images=64,unique_anomaly_images=64,
        primary_empirical_pass=empirical,spatial_value_over_rawdual=spatial_value,
        mechanism_value_over_joint_and_independent=control,mechanism_supported=bool(empirical and spatial_value and control),
        status='EMPIRICAL_PASS_REQUIRES_CONFIRMATION' if empirical else 'NO_GO_FIXED_RECIPE').items():a.equal(actual[k],v,'gate:'+k)
    chosen={(r['id'],r['seed']) for r in changes if r['arm'] in ['coupled_simplex','raw_two_layer']}
    for cls in CLASSES:
        for seed in SEEDS:
            normals=[r for r in rows if r['arm']=='coupled_simplex' and not r['label'] and r['class_name']==cls and r['seed']==seed]
            highest=max(normals,key=lambda r:r['score']-r['threshold']);chosen.add((highest['id'],highest['seed']))
    a.equal(read(evaluation/'visual_queue.json'),[dict(id=id,seed=seed) for id,seed in sorted(chosen)],'fixed visual queue')
    cards=read(evaluation/'cards/manifest.json')
    a.check(len(cards)==len(chosen) and {(r['id'],r['seed']) for r in cards}==chosen,'all required visual cards')
    for r in cards:a.bind(evaluation/r['file'],r['sha256'])
    return dict(arms=summaries,groups=groups,primary_empirical_pass=empirical,
        spatial_value_over_rawdual=spatial_value,mechanism_supported=bool(empirical and spatial_value and control),
        native_GT_or_RGB_decodes=0,inherited_GT_arrays=128,visual_cards=len(cards),
        visual_semantics_independently_reviewed=False)


def selftest():
    a=Audit(60)
    a.close(q95(range(20)),18.05,'q95 interpolation')
    a.close(top1(np.arange(1536)),np.mean(np.arange(1521,1536)),'floor top1%')
    a.check(not (1.0>1.0),'strict equality no alarm')
    # Shared weights must expose incompatible layer explanations.
    q=np.array([[0.,1.]])
    v=np.array([[[0.,0.],[1.,1.]]])
    objective=residual_and_kkt(q,v,np.array([[.5,.5]]),a,'known shared',4)
    a.close(objective,[.125],'shared optimum')
    a.close(slsqp(q[0],v[0])/4,.125,'SLSQP analytic')
    # Duplicate vertices/zero residual/boundary/K1 all have valid KKT.
    for qq,vv,ww in [(np.array([[2.]]),np.array([[[0.],[1.]]]),np.array([[0.,1.]])),
                     (np.array([[1.]]),np.array([[[1.],[1.]]]),np.array([[.3,.7]])),
                     (np.array([[2.]]),np.array([[[1.]]]),np.array([[1.]]))]:
        got=residual_and_kkt(qq,vv,ww,a,'boundary/degenerate',1)
        a.close(got,[slsqp(qq[0],vv[0])],'independent optimum')
    rejected=0
    for bad in [np.array([[1.,0.]]),np.array([[.4,.4]]),np.array([[-.1,1.1]])]:
        try:residual_and_kkt(q,v,bad,a,'reject wrong/subsimplex/negative',4)
        except AssertionError:rejected+=1
    a.check(rejected==3,'three invalid weights rejected')
    rng1=np.random.default_rng(12);rng2=np.random.default_rng(12)
    names=np.array(['a','b','c','d'])
    a.check(np.array_equal(rng1.choice(names,32,replace=True),names[rng2.integers(0,4,size=32)]),'bootstrap choice/index RNG equivalence')
    normal=np.zeros(8);active=[0,7];a.check(not any(normal[x]>0 for x in active),'normal no GT support')
    frac=np.array([.25,0,0,0]);score=np.array([2,0,3,0]);ids=np.flatnonzero(score>1)
    a.check(np.any(frac[ids]>0) and frac[np.argmax(score)]==0,'all-active support differs from argmax')
    print(json.dumps(dict(status='PASS',checks=a.checks,numeric_comparisons=a.numeric_comparisons,rejections=rejected)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--selftest',action='store_true')
    parser.add_argument('--protocol',type=Path)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.selftest:selftest();return
    need(all(x is not None for x in [args.protocol,args.run,args.output]),'protocol/run/output required')
    need(not args.output.exists(),'fresh independent audit output required')
    args.output.mkdir(parents=True)
    a=Audit(min(900,read(args.protocol)['audit_seconds']))
    try:
        p=read(args.protocol)
        pred,meta,computed,thresholds,samples,kept=prediction_audit(p,args.run,args.protocol,a)
        result=metric_audit(p,args.run,pred,meta,computed,thresholds,a)
        a.final_hashes()
        save(args.output/'samples.json',samples)
        receipt=dict(status='PASS',auditor_sha256=sha(__file__),checks=a.checks,
            numeric_comparisons=a.numeric_comparisons,error_families=a.errors,
            prediction_records=504,query_records=384,calibration_records=120,query_sources=128,
            all_kept_tokens_reconstructed=kept,all_simplex_KKT_problems=kept*4,
            fixed_sample_records=len(samples),fixed_sample_tokens=len(samples)*8,
            FP64_full_source_NN_checks=len(samples)*32,SLSQP_problems=len(samples)*32,
            source_NN_tie_policy='Selected index objective within 2e-5 of FP64 full-source minimum; do not require identical tie index.',
            inputs_sha256=a.inputs,samples_sha256=sha(args.output/'samples.json'),
            result=result,elapsed_seconds=time.monotonic()-a.start,
            native_GT_or_RGB_decodes=0,new_encoder_forwards=0,GPU_used=False,
            runtime=dict(numpy=np.__version__,scipy=scipy.__version__,threads=2),
            limitations=['This is numerical/evidence integrity review, not a novelty or effectiveness certificate.',
                'Inherited projected GT is recomputed against active cells; native pixel projection was independently audited in the prior source run, not redecoded here.',
                'Visual semantics of non-GT rescue cards require a separate read-only visual review.',
                'Historical development sources and calibration thresholds are reused; zero observed new FP is not a population guarantee.'])
        save(args.output/'receipt.json',receipt)
        print(json.dumps({k:receipt[k] for k in ['status','checks','numeric_comparisons','elapsed_seconds','error_families']},indent=2))
    except Exception as exc:
        save(args.output/'failure.json',dict(status='FAILED',auditor_sha256=sha(__file__),error=repr(exc),
            traceback=traceback.format_exc(),checks=a.checks,error_families=a.errors,elapsed_seconds=time.monotonic()-a.start))
        raise


if __name__=='__main__':
    main()
