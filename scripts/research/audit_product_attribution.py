#!/usr/bin/env python3
"""Independent CPU audit of Product-attributed Rescue saved artifacts.

No producer/evaluator imports and no neural-network/gradient execution.
Rebuilds RGB support, all mass-to-map arithmetic, selected nearest-neighbor
objectives in FP64 against full banks, qualification finite differences,
thresholds, decisions, inherited GT support and paired changes. Saved main
absolute gradient mass is audited as input, not independently differentiated.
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
from scipy import ndimage
from PIL import Image
import cv2
from scipy.spatial.distance import cdist

ARMS = ['raw_two_layer','raw_top2','location_full','location_top2','product_gradient','shifted_gradient','gradient_magnitude','location_old_threshold']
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


MEAN=np.array([.485,.456,.406],np.float32)[:,None,None]
STD=np.array([.229,.224,.225],np.float32)[:,None,None]


def prepared_rgb(path):
    rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
    h,w=rgb.shape[:2]
    size=(int(448*w/h),448) if h<=w else (448,int(448*h/w))
    pil=Image.fromarray(rgb).resize(size,Image.Resampling.BICUBIC)
    out=np.asarray(pil).transpose(2,0,1).astype(np.float32)/255
    # Replay the declared normalize/inverse roundtrip used by producer's F.
    out=(out-MEAN)/STD
    out=out[:,:out.shape[1]//14*14,:out.shape[2]//14*14]
    return (out*STD+MEAN).transpose(1,2,0)


def rule_from_four(images):
    arrays=[]
    for rgb in images:
        h,w=rgb.shape[:2];dy=max(1,int(.05*h));dx=max(1,int(.05*w))
        y,x=np.indices((h,w));use=(y<dy)|(y>=h-dy)|(x<dx)|(x>=w-dx)
        arrays.append(rgb[use])
    pixels=np.concatenate(arrays)
    center=np.median(pixels,axis=0)
    scale=np.maximum(np.median(np.abs(pixels-center),axis=0)*1.4826,.02)
    d=np.sqrt(np.sum(np.square((pixels-center)/scale),axis=1))
    return dict(center=center.tolist(),scale=scale.tolist(),threshold=float(np.quantile(d,.99)))


def product_mask(rgb,rule):
    d=np.sqrt(np.sum(np.square((rgb-np.array(rule['center']))/np.array(rule['scale'])),axis=2))
    binary=d>rule['threshold'];h,w=binary.shape
    padded=np.pad(binary,1,constant_values=False)
    dilation=np.zeros_like(binary)
    for y in range(3):
        for x in range(3):dilation|=padded[y:y+h,x:x+w]
    padded=np.pad(dilation,1,constant_values=False)
    erosion=np.ones_like(binary)
    for y in range(3):
        for x in range(3):erosion&=padded[y:y+h,x:x+w]
    outside=~erosion;seed=np.zeros_like(outside)
    seed[0]=outside[0];seed[-1]=outside[-1];seed[:,0]=outside[:,0];seed[:,-1]=outside[:,-1]
    filled=~ndimage.binary_propagation(seed,mask=outside)
    labels,n=ndimage.label(filled)
    counts=np.bincount(labels.ravel())
    valid=(counts>=.01*labels.size);valid[0]=False
    return valid[labels]


def maps_from_mass(raw,keep,mask,masses,a,tag):
    valid=np.flatnonzero(keep)
    ix=np.array(sorted(valid,key=lambda i:(-float(raw.ravel()[i]),int(i)))[:2])
    a.check(len(ix)==2 and mask.shape==(raw.shape[0]*14,raw.shape[1]*14),'geometry:'+tag)
    a.check(masses.shape==(2,*mask.shape) and np.isfinite(masses).all() and masses.min()>=0,'mass:'+tag)
    # Sum exact 14x14 prepared-image footprints, independent of reshape/mean.
    loc=np.add.reduceat(np.add.reduceat(mask.astype(np.float64),np.arange(0,len(mask),14),axis=0),np.arange(0,mask.shape[1],14),axis=1)/196
    shifted=mask[(np.arange(mask.shape[0])-mask.shape[0]//2)%mask.shape[0]][:,(np.arange(mask.shape[1])-mask.shape[1]//2)%mask.shape[1]]
    result=np.zeros((8,*raw.shape),np.float64);result[0]=raw;result[2]=raw*loc;result[7]=result[2]
    total=[];alpha=[];shift=[];informative=[]
    for j,token in enumerate(ix):
        mass=masses[j];den=float(np.sum(mass));good=den>1e-12
        ratio=float(np.sum(mass[mask]))/den if good else 1.
        sham=float(np.sum(mass[shifted]))/den if good else 1.
        result[1].flat[token]=raw.flat[token];result[3].flat[token]=result[2].flat[token]
        result[4].flat[token]=raw.flat[token]*ratio;result[5].flat[token]=raw.flat[token]*sham
        result[6].flat[token]=raw.flat[token]*den/(1+den)
        total.append(den);alpha.append(ratio);shift.append(sham);informative.append(good)
    return result,ix,dict(alpha=alpha,shifted_alpha=shift,total_mass=total,informative=informative,
        support_fraction=float(mask.mean()),location_at_top=loc.ravel()[ix].tolist())


def check_qualification(p,run,a):
    q=read(run/'qualification.json');a.bind(run/'qualification.json')
    selection=read(run/'qualification_selection.json');a.bind(run/'qualification_selection.json')
    ledger=[json.loads(x) for x in (run/'operations.jsonl').read_text().splitlines()];a.bind(run/'operations.jsonl')
    count=dict(forward=0,backward=0)
    for row in ledger:
        a.check(row['kind'] in count,'ledger kind');count[row['kind']]+=1
        a.equal(row['counts'],count,'cumulative operations')
    a.equal(q['counts'],dict(forward=40,backward=4),'qualification operations')
    a.check(len(q['rows'])==4 and len({x['image'] for x in q['rows']})==4,'four qualification sources')
    a.equal(selection['images'],[r['image'] for r in q['rows']],'qualification selection order')
    passes=0;expected_ledger=[];diagnostics=[]
    for r in q['rows']:
        name=r['image'];expected_ledger.extend([('forward','qualification|'+name),('backward','qualification|'+name),('forward','identity|'+name)])
        a.close(r['score'],r['identity'],'identity repeated score',2e-5,'identity')
        a.check(r['feature_parity']<=2e-5,'qualification feature parity')
        a.equal([z['region'] for z in r['directions']],['product','background'],'two directions')
        for direction in r['directions']:
            if p.get('qualification_direction_norm')=='L2':a.close(direction['direction_L2'],1.,'unit L2',2e-5,'direction_norm')
            a.equal([t['eps'] for t in direction['checks']],p['qualification_eps'],'fixed epsilon pair')
            errors=[]
            for t in direction['checks']:
                expected_ledger.extend([('forward','finite_difference|'+name+'|'+direction['region'])]*2)
                derivative=(t['values'][1]-t['values'][0])/(2*t['eps'])
                a.close(derivative,t['observed'],'FD scalar exact')
                a.check(np.isfinite(t['expected']),'finite AD')
                good=abs(derivative-t['expected'])<=p['fd_atol']+p['fd_rtol']*abs(t['expected'])
                a.equal(t['passed'],bool(good),'FD criterion')
                errors.append(abs(derivative-t['expected'])/max(abs(t['expected']),1e-30))
            passes+=int(direction['checks'][-1]['passed'])
            diagnostics.append(dict(image=name,region=direction['region'],relative_errors=errors))
    a.equal([(x['kind'],x['reason']) for x in ledger[:44]],expected_ledger,'qualification ledger order')
    a.equal(q['passed_directions'],passes,'qualification pass count');a.equal(q['total_directions'],8,'eight FD directions')
    a.equal(q['status'],'PASS' if passes>=7 else 'STOP_QUALIFICATION','qualification status')
    a.check(sum(count.values())+p.get('prior_operations',0)<=p.get('cumulative_cap',p['operation_cap']),'aggregate operation cap')
    return q,ledger,count,diagnostics


def audit_all(protocol,run,out):
    a=Audit(1200);p=read(protocol);a.bind(protocol)
    a.check(p['status']=='FROZEN' and p['arms']==ARMS and p['classes']==CLASSES and p['seeds']==SEEDS,'fixed protocol')
    source=Path(protocol).parent
    a.bind(source/'product_attributed_rescue.py',p['runner_sha256'])
    a.bind(source/'evaluate_product_attribution.py',p['evaluator_sha256'])
    q,ledger,count,qual=check_qualification(p,run,a)
    if p.get('prior_operations',0):
        prior=Path('/data/disk1/home/kgliang033/runs/product_attributed_rescue_v1_20261103')
        a.bind(prior/'source/protocol.json',p['revision']['original_protocol_sha256'])
        oldp=read(prior/'source/protocol.json')
        a.bind(prior/'source/product_attributed_rescue.py',oldp['runner_sha256'])
        a.bind(prior/'results/operations.jsonl');a.bind(prior/'results/qualification.json')
        oldq=read(prior/'results/qualification.json')
        oldledger=[json.loads(x) for x in (prior/'results/operations.jsonl').read_text().splitlines()]
        oldcounts={k:sum(r['kind']==k for r in oldledger) for k in ['forward','backward']}
        a.equal(oldcounts,p['revision']['original_counts'],'prior actual operations')
        a.equal(sum(oldcounts.values()),p['prior_operations'],'prior operation budget')
        a.check(oldq['status']=='STOP_QUALIFICATION' and not (prior/'results/prediction_seal.json').exists() and not (prior/'results/evaluation').exists(),'preserved original STOP/no GT')
        a.equal(p['operation_cap']+p['prior_operations'],p['cumulative_cap'],'aggregate cap split')
    if q['status']!='PASS':
        a.check(not (run/'prediction_seal.json').exists() and not (run/'evaluation').exists(),'failed qualification did not evaluate')
        a.final_hashes();return dict(status='VERIFIED_STOP_QUALIFICATION',qualification=qual,counts=count,checks=a.checks,new_encoder_forwards=0,new_VJP=0,inputs_sha256=a.inputs)
    seal=read(run/'prediction_seal.json');a.bind(run/'prediction_seal.json')
    a.check(seal['status']=='SEALED_BEFORE_LABEL_EVALUATION' and seal['GT_decodes']==seal['training_updates']==0,'sealed no GT/training')
    a.equal(seal['protocol_sha256'],sha(protocol),'protocol seal');a.equal(seal['runner_sha256'],p['runner_sha256'],'runner seal')
    for name in ['predictions','thresholds','support_rules','qualification']:a.bind(run/(name+'.json'),seal[name+'_sha256'])
    a.bind(run/'operations.jsonl',seal['operations_sha256'])
    a.equal(count,seal['counts'],'seal ledger counts');a.equal(count,dict(forward=p['planned_forward'],backward=p['planned_backward']),'planned operation counts')
    a.check(seal['seconds']<p['wall_seconds'] and seal['peak_gpu_bytes']<p['gpu_bytes'],'resource cap')
    for path,h in seal['input_sha256'].items():a.bind(path,h)
    parent=Path(p['source_run']);data=Path(p['data_root'])
    for name,h in p['parent_sha256'].items():a.bind(parent/name,h)
    cohort=read(parent/'cohort.json');meta={(r['id'],r['seed']):r for r in read(parent/'predictions/manifest.json')}
    banks=read(parent/'bank_manifest.json');features={r['file']:r for r in read(parent/'feature_manifest.json')}
    pred=read(run/'predictions.json');rules=read(run/'support_rules.json');thresholds=read(run/'thresholds.json')
    a.check(len(meta)==len(pred)==len({(r['id'],r['seed']) for r in pred})==504 and {(r['id'],r['seed']) for r in pred}==set(meta),'complete504 unique identities')
    actual_qual=[]
    for cls in CLASSES:actual_qual+=sorted({r['id'] for r in meta.values() if r['class_name']==cls and r['role']=='query' and '/Normal/' in r['id']})[:2]
    a.equal([r['image'] for r in q['rows']],actual_qual,'qualification preselected normals')
    prepared={}
    def rgb(name):
        if name not in prepared:
            a.bind(data/name,cohort['identities'][name]['sha256']);prepared[name]=prepared_rgb(data/name)
        return prepared[name]
    for cls in CLASSES:
        for seed in SEEDS:
            key=cls+'|'+str(seed);refs=cohort['references'][cls][str(seed)]
            a.check(len(refs)==len(set(refs))==4,'four original reference sources')
            a.equal(rules[key]['references'],refs,'support references')
            expected=rule_from_four([rgb(n) for n in refs])
            for k,v in expected.items():a.close(rules[key][k],v,'K4 RGB support rule:'+k,1e-7,'support_rule')
    for r in pred:
        m=meta[r['id'],r['seed']]
        for k in ['image','class_name','seed','role']:a.equal(r[k],m[k],'row identity:'+k)
        a.bind(run/r['file'],r['sha256']);a.bind(run/r['gradient_file'],r['gradient_sha256'])
        a.bind(parent/'predictions'/m['file'],m['sha256']);a.bind(parent/m['feature_file'],features[m['feature_file']]['sha256'])
    computed={};expected_main=[];nn_checks=0;pixel_cells=0;mask_pixels=0;support_extremes=[]
    for cls in CLASSES:
        bankdata={}
        for seed in SEEDS:
            b=next(x for x in banks if x['class_name']==cls and x['seed']==seed)
            a.bind(parent/b['file'],b['sha256'])
            with np.load(parent/b['file'],allow_pickle=False) as z:bankdata[seed]=(z['mid'].astype(np.float64),z['deep'].astype(np.float64))
        names=sorted({r['id'] for r in pred if r['class_name']==cls})
        for name in names:
            expected_main.append(('forward',name))
            rr=sorted([r for r in pred if r['id']==name],key=lambda r:r['seed'])
            a.equal([r['seed'] for r in rr],SEEDS,'same image all3seeds')
            with np.load(parent/meta[name,0]['feature_file'],allow_pickle=False) as z:fm,fd=z['mid'].astype(np.float64),z['deep'].astype(np.float64)
            image=rgb(name)
            for r in rr:
                seed=r['seed'];m=meta[name,seed];tag=name+'|'+str(seed)
                with np.load(parent/'predictions'/m['file'],allow_pickle=False) as z:
                    old=z['grid_scores'].astype(np.float64);keep=z['keep'];hw=z['grid_hw'];official=float(z['image_scores'][0])
                raw=np.sqrt(old[0]*np.maximum(2*old[1]-old[0],0))
                with np.load(run/r['file'],allow_pickle=False) as z:maps=z['maps'];savedmask=z['mask'];indices=z['indices'];nn=z['nn'];savedkeep=z['keep']
                with np.load(run/r['gradient_file'],allow_pickle=False) as z:mass=z['mass']
                a.check(np.array_equal(savedkeep,keep) and keep.dtype==np.bool_,'original keep')
                mask=product_mask(image,rules[cls+'|'+str(seed)])
                a.check(np.array_equal(savedmask,mask),'all RGB support pixels exact:'+tag)
                new,ix,diag=maps_from_mass(raw,keep,mask,mass,a,tag)
                a.check(np.array_equal(indices,ix),'original top2:'+tag)
                a.equal(r['top_indices'],ix.tolist(),'record top2')
                a.close(maps,new,'all reconstructed maps:'+tag,1e-12,'map')
                a.check(np.isfinite(maps).all() and np.all(maps.reshape(8,-1)[:,~keep]==0),'valid masked maps')
                a.close(r['scores'],new.reshape(8,-1).max(1),'all image max scores')
                a.equal(r['witnesses'],new.reshape(8,-1).argmax(1).tolist(),'all image witnesses')
                a.close(r['official_score'],official,'saved official');a.close(official,top1(old[0]),'independent official top1')
                for k,v in diag.items():
                    if k=='informative':a.equal(r[k],v,'uninformative fallback')
                    else:a.close(r[k],v,'gradient diagnostic:'+k,1e-10,'mass_diagnostic')
                a.equal(r['grid_hw'],hw.tolist(),'grid geometry');a.check(r['feature_parity']<=2e-5,'all feature parity')
                a.equal(r['nn_indices'],nn.tolist(),'NN manifest indices');a.check(nn.shape==(2,2),'two tokens two layer indices')
                selected=[]
                for layer,(f,bank) in enumerate(zip([fm,fd],bankdata[seed])):
                    a.check(np.all(nn[:,layer]>=0) and np.all(nn[:,layer]<len(bank)),'NN index range')
                    distances=cdist(f[ix],bank,metric='sqeuclidean')/2
                    got=distances[np.arange(2),nn[:,layer]];want=distances.min(1)
                    a.close(got,want,'fullbank selected NN objective:'+tag,2e-5,'nearest_neighbor');nn_checks+=2
                    selected.append(got)
                a.close(r['gradient_scores'],np.sqrt(selected[0]*selected[1]),'cached witness score:'+tag,2e-5,'gradient_score')
                a.close(r['gradient_scores'],raw.ravel()[ix],'cached raw score:'+tag,2e-5,'gradient_score')
                for token in ix:expected_main.append(('backward',tag+'|'+str(token)))
                pixel_cells+=new.size;mask_pixels+=mask.size
                if mask.mean() in [0,1] or not all(diag['informative']):support_extremes.append(dict(id=name,seed=seed,**diag))
                computed[name,seed]=dict(official=official,scores=new.reshape(8,-1).max(1).tolist())
            print('',end='',flush=True)
        del bankdata
        print(json.dumps(dict(stage='reconstruction',class_name=cls,seconds=time.monotonic()-a.start)),flush=True)
    a.equal([(x['kind'],x['reason']) for x in ledger[44:]],expected_main,'complete main forward/VJP ledger')
    a.check(len(thresholds)==6 and len({(r['class_name'],r['seed']) for r in thresholds})==6,'six thresholds')
    for t in thresholds:
        cr=[r for r in pred if r['class_name']==t['class_name'] and r['seed']==t['seed'] and r['role']=='cal']
        a.check(len(cr)==20 and all(meta[r['id'],r['seed']]['label']==0 for r in cr),'normal-only cal20')
        a.equal(t['cal_ids'],[r['id'] for r in cr],'cal20 identities')
        a.close(t['official'],q95([r['official_score'] for r in cr]),'manual q95')
        for j,arm in enumerate(ARMS):
            col=0 if arm=='location_old_threshold' else j
            a.close(t['rescue'][arm],max(computed[r['id'],r['seed']]['scores'][col] for r in cr),'max20:'+arm)
    result=audit_metrics(p,run,pred,meta,thresholds,a)
    a.final_hashes()
    return dict(status='PASS',auditor_sha256=sha(__file__),checks=a.checks,numeric_comparisons=a.numeric_comparisons,
        error_families=a.errors,inputs_sha256=a.inputs,prediction_records=504,query_records=384,
        maps_cells_reconstructed=pixel_cells,support_pixels_reconstructed=mask_pixels,fullbank_FP64_NN_checks=nn_checks,
        saved_gradient_mass_arrays_checked=1008,qualification=qual,counts=count,
        cumulative_operations=sum(count.values())+p.get('prior_operations',0),support_or_mass_edge_cases=support_extremes,
        result=result,elapsed_seconds=time.monotonic()-a.start,new_encoder_forwards=0,new_VJP=0,GPU_used=False,
        limitations=['All saved mass-to-map arithmetic verified, but main VJPs were not recomputed; four frozen FD checks are the numerical gradient qualification.',
        'RGB preparation/support reconstructed CPU-only; connected-component/flood-fill primitives use SciPy, morphology closing uses independent explicit shifts.',
        'Inherited projected GT hashes and all active-cell intersections verified; no native GT/RGB visualization or new mask decoding in metric evaluation.',
        'Engineering PASS is not semantic attribution or method efficacy.'])


def audit_metrics(p,run,pred,meta,thresholds,a):
    out=run/'evaluation';er=read(out/'receipt.json');a.bind(out/'receipt.json')
    a.equal(er['protocol_sha256'],read(run/'prediction_seal.json')['protocol_sha256'],'evaluation protocol')
    a.equal(er['producer_seal_sha256'],sha(run/'prediction_seal.json'),'evaluation prediction seal')
    a.equal(er['evaluator_sha256'],p['evaluator_sha256'],'evaluation source')
    for name,h in er['output_sha256'].items():a.bind(out/name,h)
    spatial=Path(p['spatial_run']);a.bind(spatial/'receipt.json',p['spatial_receipt_sha256']);sr=read(spatial/'receipt.json')
    evidence={}
    for r in pred:
        if r['role']!='query':continue
        m=meta[r['id'],r['seed']];key=m['class_name']+('_A_' if m['label'] else '_N_')+Path(m['image']).stem
        path=spatial/'arrays'/(key+'.npz');a.bind(path,sr['output_sha256']['arrays/'+key+'.npz']);evidence[r['id']]=path
    frac={}
    for id,path in evidence.items():
        with np.load(path,allow_pickle=False) as z:
            for s in SEEDS:
                v=z['gt_fraction_'+str(s)].ravel();a.check(np.isfinite(v).all() and v.min()>=0 and v.max()<=1+1e-6,'GT fraction domain')
                if not meta[id,s]['label']:a.check(not v.any(),'normal zero GT')
                frac[id,s]=v
    tau={(t['class_name'],t['seed']):t for t in thresholds};rows=[];changes=[]
    for r in pred:
        if r['role']!='query':continue
        m=meta[r['id'],r['seed']];y=int(m['label']);t=tau[r['class_name'],r['seed']];base=r['official_score']>t['official']
        with np.load(run/r['file'],allow_pickle=False) as z:maps=z['maps'].reshape(8,-1)
        f=frac[r['id'],r['seed']]
        for j,arm in enumerate(['official']+ARMS):
            if not j:score=r['official_score'];threshold=t['official'];active=[];trigger=base;witness=-1
            else:
                vector=maps[j-1];score=float(max(vector));threshold=t['rescue'][arm];active=[i for i,x in enumerate(vector) if x>threshold];trigger=bool(active);witness=int(np.argmax(vector))
            hit=any(f[i]>0 for i in active);alarm=bool(base or trigger);changed=bool(alarm and not base)
            row=dict(id=r['id'],class_name=r['class_name'],seed=r['seed'],label=y,arm=arm,score=score,threshold=threshold,
                baseline_alarm=bool(base),alarm=alarm,changed=changed,GT_supported=bool(hit),GT_firing_count=sum(bool(f[i]>0) for i in active),firing_count=len(active),witness=witness)
            rows.append(row);a.check(not base or alarm,'OR structural preservation')
            if changed:changes.append(dict(**row,firing_indices=active,map_file=r['file']))
    with (out/'per_image.csv').open(newline='') as f:saved=list(csv.DictReader(f))
    a.check(len(rows)==len(saved)==3456,'all384x9 decisions')
    for actual,want in zip(saved,rows):
        a.check(set(actual)==set(want),'csv schema')
        for k,v in want.items():
            if isinstance(v,bool):a.check(actual[k]==str(v),'csv boolean:'+k)
            elif isinstance(v,int):a.check(int(actual[k])==v,'csv integer:'+k)
            elif isinstance(v,float):a.close(float(actual[k]),v,'csv numeric:'+k)
            else:a.check(actual[k]==v,'csv text:'+k)
    a.equal(read(out/'changes.json'),changes,'all changes/active GT cells')
    summary=[];groups=[]
    for arm in ['official']+ARMS:
        rr=[r for r in rows if r['arm']==arm];n={r['id'] for r in rr if not r['label']};pos={r['id'] for r in rr if r['label']}
        a.check(len(n)==len(pos)==64 and len(rr)==384,'all64normal64anomaly')
        summary.append(dict(arm=arm,FN=sum(r['label'] and not r['alarm'] for r in rr),FP=sum(not r['label'] and r['alarm'] for r in rr),
            rescued_FN=sum(r['changed'] and r['label'] for r in rr),new_FP=sum(r['changed'] and not r['label'] for r in rr),
            GT_supported_rescues=sum(r['changed'] and r['label'] and r['GT_supported'] for r in rr),non_GT_rescues=sum(r['changed'] and r['label'] and not r['GT_supported'] for r in rr)))
        for cls in CLASSES:
            for seed in SEEDS:
                s=[r for r in rr if r['class_name']==cls and r['seed']==seed]
                groups.append(dict(arm=arm,class_name=cls,seed=seed,FN=sum(r['label'] and not r['alarm'] for r in s),FP=sum(not r['label'] and r['alarm'] for r in s)))
    original=read(out/'summary.json');a.equal(original['arms'],summary,'summary all arms');a.equal(original['groups'],groups,'all54groups')
    lookup={r['arm']:r for r in summary};c=lookup['product_gradient'];primary=c['new_FP']==0 and c['GT_supported_rescues']>lookup['raw_two_layer']['GT_supported_rescues']
    mechanism=primary and all(c['GT_supported_rescues']>lookup[k]['GT_supported_rescues'] for k in ['location_full','location_top2','shifted_gradient','gradient_magnitude'])
    a.equal(original['primary_pass'],bool(primary),'primary gate');a.equal(original['mechanism_supported'],bool(mechanism),'mechanism gate')
    a.equal(original['status'],'EMPIRICAL_PASS_REQUIRES_CONFIRMATION' if mechanism else 'NO_GO_FIXED_RECIPE','decision')
    raw={(r['id'],r['seed']):r for r in rows if r['arm']=='raw_two_layer'};paired=[]
    for r in rows:
        if r['arm']=='product_gradient':
            old=raw[r['id'],r['seed']]
            if (r['alarm'],r['GT_supported'])!=(old['alarm'],old['GT_supported']):paired.append(dict(id=r['id'],seed=r['seed'],label=r['label'],old=old,new=r))
    a.equal(read(out/'paired_vs_raw.json'),paired,'all paired differences')
    cases=[r for r in rows if ('/303.' in r['id'] or '/064.' in r['id'] or '/070.' in r['id'] or '/072.' in r['id'] or '/059.' in r['id'])]
    return dict(arms=summary,groups=groups,primary_pass=bool(primary),mechanism_supported=bool(mechanism),mechanism_case_rows=cases)


def selftest():
    a=Audit(60);raw=np.array([[1.,2.],[3.,4.]]);keep=np.ones(4,bool);mask=np.zeros((28,28),bool);mask[14:]=True
    mass=np.zeros((2,28,28));mass[0,14:]=1;mass[1,:14]=1
    maps,ix,diag=maps_from_mass(raw,keep,mask,mass,a,'synthetic')
    a.equal(ix.tolist(),[3,2],'top2');a.equal(diag['alpha'],[1.,0.],'known alpha');a.equal(diag['shifted_alpha'],[0.,1.],'known sham')
    a.close(maps[4].max(),4.,'attributed max');a.close(maps[5].max(),3.,'sham max')
    a.check(np.array_equal(maps[0],raw) and np.array_equal(maps[2],maps[7]),'preserved controls')
    _,ix,diag=maps_from_mass(np.ones((2,2)),keep,mask,np.zeros_like(mass),a,'ties')
    a.equal(ix.tolist(),[0,1],'row-major tie');a.equal(diag['alpha'],[1.,1.],'uninformative fallback')
    rng=np.random.default_rng(1)
    for i in range(5):
        rgb=rng.uniform(0,1,(42,56,3));rule=dict(center=[.5]*3,scale=[1]*3,threshold=.45)
        expected=np.linalg.norm(rgb-.5,axis=2)>.45
        expected=ndimage.binary_fill_holes(ndimage.binary_closing(expected,structure=np.ones((3,3))))
        labels,n=ndimage.label(expected);sizes=np.bincount(labels.ravel());good=sizes>=.01*labels.size;good[0]=False
        a.check(np.array_equal(product_mask(rgb,rule),good[labels]),'independent morphology')
    a.close(q95(range(20)),18.05,'manual q95')
    print(json.dumps(dict(status='PASS',checks=a.checks,numeric_comparisons=a.numeric_comparisons)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--selftest',action='store_true');parser.add_argument('--protocol',type=Path);parser.add_argument('--run',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.selftest:selftest();return
    need(not args.output.exists(),'new audit output only');args.output.mkdir(parents=True)
    try:
        result=audit_all(args.protocol,args.run,args.output);save(args.output/'receipt.json',result)
        print(json.dumps({k:result.get(k) for k in ['status','checks','numeric_comparisons','elapsed_seconds','counts','error_families']},indent=2))
    except Exception as exc:
        save(args.output/'failure.json',dict(status='FAILED',auditor_sha256=sha(__file__),error=repr(exc),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':main()
