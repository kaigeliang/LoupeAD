#!/usr/bin/env python3
"""Independent cached-feature and evaluation audit for memory-token interventions.

No producer/evaluator import, no encoder. Directly masks each designated column
and reduces the full similarity matrix; does not reuse the producer's top-two
optimization to construct DROP arms. --self-test opens synthetic data only.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(4 << 20), b''):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def index(rows, keys):
    d = {tuple(str(r[k]) for k in keys): r for r in rows}
    need(len(d) == len(rows), 'Duplicate table identity')
    return d


class Compare:
    def __init__(self):
        self.counts, self.errors = Counter(), Counter()

    def eq(self, actual, expected, context):
        scope = context.split('/')[0]
        if isinstance(expected, dict):
            need(isinstance(actual, dict) and set(actual) == set(expected), context + ': keys differ')
            for k, v in expected.items():
                self.eq(actual[k], v, context+'/'+str(k))
            return
        if isinstance(expected, list):
            need(isinstance(actual, list) and len(actual) == len(expected), context + ': list differs')
            for k, v in enumerate(expected):
                self.eq(actual[k], v, context+'/'+str(k))
            return
        if expected is None:
            need(actual is None or actual == '', context + ': expected NA')
        elif isinstance(expected, (bool, np.bool_)):
            need(actual is bool(expected) or actual == str(bool(expected)), context + ': boolean differs')
        elif isinstance(expected, (int, np.integer)):
            need(not isinstance(actual, (bool, np.bool_)), context + ': boolean is not an integer count')
            parsed = int(actual)
            need(parsed == int(expected) and (isinstance(actual, str) or actual == parsed), context + ': integer differs')
        elif isinstance(expected, (float, np.floating)):
            diff = abs(float(actual)-float(expected))
            self.errors[scope] = max(self.errors[scope], diff)
            need(math.isfinite(float(actual)) and diff <= 1e-12, context+f': difference {diff}')
        else:
            need(actual == expected, context + ': value differs')
        self.counts[scope] += 1

    def array(self, actual, expected, context):
        scope = context.split('/')[0]
        need(actual.shape == expected.shape and actual.dtype == expected.dtype, context + ': array shape/dtype')
        if np.issubdtype(expected.dtype, np.floating):
            need(np.isfinite(actual).all() and np.isfinite(expected).all(), context + ': nonfinite')
            err = float(np.max(np.abs(actual.astype(np.float64)-expected.astype(np.float64))))
            self.errors[scope] = max(self.errors[scope], err)
            need(err <= 1e-12, context+f': difference {err}')
        else:
            need(np.array_equal(actual, expected), context + ': array differs')
        self.counts[scope] += actual.size


def direct_block(sim, tokens):
    """Independent per-token full-column exclusion, with stable original IDs."""
    import torch
    best, pos = torch.max(sim, dim=1)
    # Diagnostic second-neighbor fields are checked separately, never used to
    # construct a designated-token removal arm.
    second_matrix = sim.clone()
    second_matrix[torch.arange(len(sim), device=sim.device), pos] = -torch.inf
    second, second_pos = torch.max(second_matrix, dim=1)
    del second_matrix
    out = dict(target_original_distances=(1-best).clamp_min(0), target_original_indices=pos,
               target_second_distances=(1-second).clamp_min(0), target_second_indices=second_pos,
               token_distances=torch.stack([(1-sim[:, t]).clamp_min(0) for t in tokens]))
    for t in tokens:
        without = sim.clone()
        without[:, t] = -torch.inf
        best_without, where = torch.max(without, dim=1)
        out[f'drop_distance_{t}'] = (1-best_without).clamp_min(0)
        out[f'drop_index_{t}'] = where
        del without
    return out


def direct_features(query_features, bank, tokens, device, budget):
    import torch
    import torch.nn.functional as F
    q = F.normalize(torch.as_tensor(query_features, device=device), dim=1)
    pieces = {}
    with torch.inference_mode():
        for first in range(0, len(q), 512):
            direct = direct_block(torch.mm(q[first:first+512], bank.T), tokens)
            for k, v in direct.items():
                pieces.setdefault(k, []).append(v.cpu().numpy())
            budget()
    return {k: np.concatenate(v, axis=1 if k == 'token_distances' else 0) for k, v in pieces.items()}


def merge_direct(old, old_idx, fresh, target, tokens, names):
    """Eight-reference minima with original ascending reference/token identity."""
    result = []; ref_ids = []; token_ids = []
    for name in names:
        if name == 'K4':
            members = list(range(4))
        elif name == 'K7':
            members = [i for i in range(8) if i != target]
        else:
            members = list(range(8))
        distance_rows = []; index_rows = []
        for ref in members:
            if ref != target:
                distance_rows.append(old[ref]); index_rows.append(old_idx[ref]); continue
            if name.startswith('DROP_'):
                t = int(name[5:]); distance_rows.append(fresh[f'drop_distance_{t}']); index_rows.append(fresh[f'drop_index_{t}'])
            elif name.startswith('ADD_'):
                t = int(name[4:]); distance_rows.append(fresh['token_distances'][tokens.index(t)])
                index_rows.append(np.full(old.shape[1], t, np.int64))
            else:
                distance_rows.append(fresh['target_original_distances']); index_rows.append(fresh['target_original_indices'])
        ds, ids = np.stack(distance_rows), np.stack(index_rows)
        winners = np.argmin(ds, axis=0); cells = np.arange(old.shape[1])
        result.append(ds[winners, cells]); ref_ids.append(np.asarray(members, np.int64)[winners]); token_ids.append(ids[winners, cells])
    return dict(arm_distances=np.stack(result).astype(np.float32),
                arm_winner_reference_indices=np.stack(ref_ids).astype(np.int64),
                arm_winner_token_indices=np.stack(token_ids).astype(np.int64))


def measure(c, name, raw, keep, gt, fraction, component_ids, components, scale):
    values = (raw.reshape(32, 32)*keep).astype(np.float64)
    top = sorted(range(1024), key=lambda i: (-float(values.ravel()[i]), i))[:10]
    score = math.fsum(float(values.ravel()[i]) for i in top)/10
    amap = gaussian_filter(cv2.resize(values, (448, 448), interpolation=cv2.INTER_LINEAR), 4).astype(np.float32)
    area = int(np.count_nonzero(gt)); mass = math.fsum(float(v) for v in fraction.ravel())
    mean = math.fsum(float(x)*float(w) for x, w in zip(values.ravel(), fraction.ravel()))/mass if mass else None
    peak = float(np.max(amap[gt])) if area else None
    row = {k: c[k] for k in ('key', 'image', 'class_name', 'seed', 'label')}
    row.update(arm=name, score=score, gt_pixels=area, gt_peak=peak, gt_mean=mean)
    for j in (4, 8):
        tau, eta = c[f'threshold{j}'], c[f'map_threshold{j}']
        hot = amap > eta; hits = np.count_nonzero(hot & gt)
        row.update({f'image_alarm{j}': score > tau, f'image_margin{j}': score-tau,
                    f'image_boundary{j}': abs(score-tau) <= scale, f'positive_pixels{j}': int(hot.sum()),
                    f'gt_hit{j}': bool(hits), f'gt_coverage{j}': hits/area if area else None,
                    f'gt_boundary{j}': abs(peak-eta) <= scale if area else None,
                    f'gated_gt_hit{j}': bool(score > tau and hits)})
    parts = []
    for cid in range(1, components+1):
        region = component_ids == cid; count = int(region.sum())
        r = dict(key=c['key'], image=c['image'], arm=name, component=cid, pixels=count, peak=float(amap[region].max()))
        for j in (4, 8):
            hits = int(np.count_nonzero(amap[region] > c[f'map_threshold{j}']))
            r[f'hit{j}'], r[f'coverage{j}'] = bool(hits), hits/count
        parts.append(r)
    return row, parts, amap


def contrast(c, token, origin, arms):
    baseline = arms[c['key'], 'K8']; without_ref = arms[c['key'], 'K7']
    dropped = arms[c['key'], f'DROP_{token}']; added = arms[c['key'], f'ADD_{token}']
    hit = lambda r: r[f'gt_hit{origin}']
    anomaly = bool(c['label']); eligible = anomaly and not hit(baseline) and hit(without_ref)
    necessary = eligible and hit(dropped); sufficient = eligible and not hit(added)
    clear = lambda r: not r[f'gt_boundary{origin}']
    nc = necessary and clear(baseline) and clear(dropped)
    sc = sufficient and clear(without_ref) and clear(added)
    out = {k: c[k] for k in ('key', 'image', 'label')}
    out.update(token_id=token, threshold_origin=origin, eligible=bool(eligible), necessary=bool(necessary),
               sufficient=bool(sufficient), joint=bool(necessary and sufficient), necessary_clear=bool(nc),
               sufficient_clear=bool(sc), joint_clear=bool(nc and sc))
    for name, before, after in [('drop', baseline, dropped), ('add', without_ref, added)]:
        out[name+'_image_alarm_delta'] = int(after[f'image_alarm{origin}'])-int(before[f'image_alarm{origin}'])
        out[name+'_positive_pixels_delta'] = after[f'positive_pixels{origin}']-before[f'positive_pixels{origin}']
        out[name+'_score_delta'] = after['score']-before['score']
        out[name+'_gt_hit_delta'] = int(hit(after))-int(hit(before)) if anomaly else None
        out[name+'_gt_coverage_delta'] = after[f'gt_coverage{origin}']-before[f'gt_coverage{origin}'] if anomaly else None
        out[name+'_gt_peak_delta'] = after['gt_peak']-before['gt_peak'] if anomaly else None
    return out


def aggregate(cases, effects, focus, tokens, focal):
    labels = {c['key']: c['label'] for c in cases}; result = []
    sets = {'ALL': set(labels), 'FOCUS9': set(focus), 'OTHER_THAN_FOCUS9': set(labels)-set(focus)}
    for stratum, keys in sets.items():
        for token in tokens:
            for j in (4, 8):
                selected = [r for r in effects if r['key'] in keys and r['token_id'] == token and r['threshold_origin'] == j]
                a = [r for r in selected if labels[r['key']] == 1]; n = [r for r in selected if labels[r['key']] == 0]
                row = dict(stratum=stratum, token_id=token, role='target' if token == focal else 'neighbor_control',
                           threshold_origin=j, anomalous_records=len(a), normal_records=len(n))
                for field in ('eligible', 'necessary', 'sufficient', 'joint', 'necessary_clear', 'sufficient_clear', 'joint_clear'):
                    row[field] = sum(bool(r[field]) for r in a) if a else None
                for mode in ('drop', 'add'):
                    da = Counter(r[mode+'_image_alarm_delta'] for r in a); dn = Counter(r[mode+'_image_alarm_delta'] for r in n)
                    row[mode+'_image_FN_recovered'], row[mode+'_image_TP_lost'] = da[1], da[-1]
                    row[mode+'_normal_FP_added'] = dn[1] if n else None
                    row[mode+'_normal_FP_removed'] = dn[-1] if n else None
                    row[mode+'_normal_map_pixels_delta_mean'] = math.fsum(r[mode+'_positive_pixels_delta'] for r in n)/len(n) if n else None
                result.append(row)
    return result


def audit(args):
    import torch
    import torch.nn.functional as F
    start = time.monotonic(); check = Compare()
    p, parent, extraction = read(args.protocol), read(args.parent_bundle), read(args.extraction_bundle)
    summary = read(args.evaluation_dir/'summary.json'); fm = read(args.feature_manifest); cfg = p['evaluation']
    need(parent['status'] == extraction['status'] == 'PASS' and summary['status'] == 'COMPLETE', 'Inputs not sealed PASS/COMPLETE')
    need(sha(args.protocol) == extraction['protocol_sha256'] == summary['protocol_sha256'], 'Protocol SHA mismatch')
    need(sha(args.parent_bundle) == p['bundle_sha256'] == extraction['input_bundle_sha256'] == summary['parent_bundle_sha256'], 'Parent SHA mismatch')
    need(sha(args.feature_manifest) == p['feature_manifest_sha256'] == extraction['feature_manifest_sha256'], 'Feature manifest SHA mismatch')
    need(sha(args.extraction_bundle) == summary['extraction_bundle_sha256'], 'Extraction bundle SHA mismatch')
    need(sha(args.source_root/'scripts/research/extract_reference_token.py') == p['source_sha256'] == extraction['source_sha256'], 'Extractor source SHA mismatch')
    need(sha(args.source_root/'scripts/research/evaluate_reference_token.py') == cfg['source_sha256'] == summary['source_sha256'], 'Evaluator source SHA mismatch')
    need(sha(args.extraction_bundle.parent/'input_hashes.json') == extraction['input_hashes_sha256'], 'Input hash receipt mismatch')
    need(extraction['model_forwards'] == extraction['training_updates'] == summary['model_forwards'] == summary['training_updates'] == 0, 'Nonzero model/training work')
    for name, digest in summary['output_sha256'].items():
        need(sha(args.evaluation_dir/name) == digest, 'CSV SHA mismatch: '+name)
    parent_cases = {c['key']: c for c in parent['cases']}; selected = [parent_cases[k] for k in p['case_keys']]
    need(len(parent_cases) == len(parent['cases']) and len(set(p['case_keys'])) == len(selected), 'Duplicate cohort identity')
    need([c['key'] for c in extraction['cases']] == p['case_keys'], 'Extraction order mismatch')
    focus, tokens, target = cfg['focus_keys'], p['token_ids'], p['target_reference_index']
    need(len(set(focus)) == len(focus) == 9 and set(focus) <= set(p['case_keys']), 'Focus identity')
    need(all(parent_cases[k]['label'] == 1 for k in focus), 'Focus must all be anomalous')
    need(len(selected) == 160 and sum(c['label'] for c in selected) == 100, 'Complete100A/60N cohort')
    refs = selected[0]['references']; angles = list(range(0,360,45))
    need(all(c['references'] == refs and c['angles'] == angles for c in selected), 'Reference identity differs')
    need(refs[target] == p['target_reference'] and tokens == [458,426,457,459,490] and target == 5, 'Prespecified target/control differs')
    names = [a['name'] for a in p['arms']]
    need(names == extraction['arm_names'] and len(names) == 13 and len(set(names)) == 13, 'Arm identity')
    features = {(r['image'],r['angle']):r for r in fm['features']}
    needed = {(c['image'],0) for c in selected}|{(r,a) for r in refs for a in angles}
    used = {(c['image'],0) for c in selected}|{(refs[target],a) for a in angles}
    need(len(features) == len(fm['features']) == 224 and set(features) == needed and len(used) == 168, 'Feature cohort')
    for ident, record in features.items():
        need(sha(record['path']) == record['sha256'], 'Feature bytes differ: '+str(ident))
    device = torch.device(args.device); need(device.type in ('cpu','cuda'), 'Unsupported device')
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest'); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    if device.type == 'cuda':
        need(torch.cuda.is_available(), 'CUDA unavailable')
        torch.cuda.set_per_process_memory_fraction((2*1024**3)/torch.cuda.get_device_properties(device).total_memory,device)
        torch.cuda.reset_peak_memory_stats(device)
    def budget():
        need(time.monotonic()-start <= 600, 'Audit wall cap exceeded')
        if device.type == 'cuda': need(torch.cuda.max_memory_allocated(device) <= 2*1024**3,'Audit allocation cap exceeded')
    def feature(ident):
        with np.load(features[ident]['path'],allow_pickle=False) as z: f,g=z['features'],z['grid']
        need(f.shape==(1024,384) and f.dtype==np.float32 and np.isfinite(f).all() and g.tolist()==[32,32],'Feature format')
        return f
    bank=F.normalize(torch.as_tensor(np.concatenate([feature((refs[target],a)) for a in angles]),device=device),dim=1)
    outputs={}; fingerprints=[]; parity_rows=[]; field_names=('target_original_distances','target_original_indices','target_second_distances','target_second_indices','token_distances')
    for entry,c in zip(extraction['cases'],selected):
        need(entry['image'] == c['image'], 'Extracted image identity differs')
        ip=(args.parent_bundle.parent/c['npz']).resolve(); op=(args.extraction_bundle.parent/entry['npz']).resolve()
        need(args.parent_bundle.parent.resolve() in ip.parents and sha(ip)==c['npz_sha256'],'Parent case path/SHA')
        need(args.extraction_bundle.parent.resolve() in op.parents and sha(op)==entry['npz_sha256'],'Extracted case path/SHA')
        with np.load(ip,allow_pickle=False) as z: keep,old,old_idx=z['keep'],z['distances_by_ref'],z['indices_by_ref']
        with np.load(op,allow_pickle=False) as z: saved={k:z[k] for k in z.files}
        fresh=direct_features(feature((c['image'],0)),bank,tokens,device,budget)
        direct=merge_direct(old,old_idx,fresh,target,tokens,names)
        expected=dict(direct,**{k:fresh[k] for k in field_names},keep=keep,old_target_distances=old[target],old_K8_from_perref=old.min(0))
        need(set(saved)==set(expected),'Unexpected saved NPZ fields')
        for k,v in expected.items(): check.array(saved[k],v,'arrays/'+c['key']+'/'+k)
        for t in tokens:
            need(np.all(direct['arm_distances'][names.index(f'DROP_{t}')] >= direct['arm_distances'][names.index('K8')]),'Nonmonotone DROP')
            need(np.all(direct['arm_distances'][names.index(f'ADD_{t}')] <= direct['arm_distances'][names.index('K7')]),'Nonmonotone ADD')
        parity_rows.append(dict(key=c['key'],
                                target_distance_maxabs=float(np.abs(fresh['target_original_distances'].astype(float)-old[target]).max()),
                                target_indices_exact=bool(np.array_equal(fresh['target_original_indices'],old_idx[target])),
                                K8_vs_old_perref_min_maxabs=float(np.abs(direct['arm_distances'][names.index('K8')].astype(float)-old.min(0)).max()),
                                K4_exact=bool(np.array_equal(direct['arm_distances'][names.index('K4')],old[:4].min(0))),
                                K7_exact=bool(np.array_equal(direct['arm_distances'][names.index('K7')],old[[i for i in range(8) if i != target]].min(0)))))
        need(parity_rows[-1]['target_indices_exact'] and parity_rows[-1]['target_distance_maxabs'] <= p['numerical']['distance_atol'], 'Original target reference parity')
        outputs[c['key']]=dict(arms=direct['arm_distances'],keep=keep)
        fingerprints.append(dict(key=c['key'],parent_sha256=c['npz_sha256'],extraction_sha256=entry['npz_sha256']))
        budget()
    check.eq(extraction['parity'],parity_rows,'extraction_parity')
    for key,value in dict(feature_files_hashed=224,feature_files_loaded=168,unused_feature_files_hashed=56,
                          target_reference_index=target,target_reference=refs[target],token_ids=tokens,
                          case_npz_fields_read=['keep','distances_by_ref','indices_by_ref']).items():
        check.eq(extraction[key],value,'extraction_metadata/'+key)
    gpu_peak=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else 0
    del bank
    if device.type=='cuda':torch.cuda.synchronize(device);torch.cuda.empty_cache()
    # GT is read only after all feature-to-arm checks finish.
    tables={}; metrics=[]; parts=[]; endpoints=[]
    for c in selected:
        with np.load(args.parent_bundle.parent/c['npz'],allow_pickle=False) as z:
            gt,frac=z['gt448'],z['gt_frac32']; original={k:z[k] for k in ('d4_pre','d8_pre','map4','map8')}
        need(bool(c['label'])==bool(gt.any()),'GT label support')
        nc,ids=cv2.connectedComponentsWithAlgorithm(gt.astype(np.uint8),8,cv2.CV_32S,cv2.CCL_SAUF)
        saved=outputs[c['key']]
        for i,name in enumerate(names):
            r,components,amap=measure(c,name,saved['arms'][i],saved['keep'],gt,frac,ids,nc-1,cfg['numerical_scale'])
            metrics.append(r);parts.extend(components)
            if name in ('K4','K8'):
                k=int(name[1:]); raw_err=float(np.abs(saved['arms'][i].reshape(32,32)-original[f'd{k}_pre']).max())
                map_err=float(np.abs(amap.astype(np.float64)-original[f'map{k}']).max()); score_err=abs(r['score']-c[f'score{k}_historical'])
                need(raw_err<=p['numerical']['distance_atol'] and map_err<=cfg['map_atol'] and score_err<=cfg['score_atol'],'Endpoint numerical admission')
                for j in (4,8):
                    oldmap=original[f'map{k}']>c[f'map_threshold{j}']
                    need(r[f'positive_pixels{j}']==int(oldmap.sum()) and r[f'gt_hit{j}']==bool((oldmap & gt).any()),'Endpoint discrete admission')
                    need(r[f'image_alarm{j}']==bool(c[f'score{k}_historical']>c[f'threshold{j}']),'Endpoint image admission')
                endpoints.append(dict(key=c['key'],arm=name,raw=raw_err,map=map_err,score=score_err))
        budget()
    lookup={(r['key'],r['arm']):r for r in metrics}
    effects=[contrast(c,t,j,lookup) for c in selected for t in tokens for j in (4,8)]
    aggregate_rows=aggregate(selected,effects,focus,tokens,p['focal_token_id'])
    definitions={'arm_metrics.csv':(metrics,('key','arm')),'component_metrics.csv':(parts,('key','arm','component')),
                 'token_effects.csv':(effects,('key','token_id','threshold_origin')),'summary_by_token.csv':(aggregate_rows,('stratum','token_id','threshold_origin'))}
    for name,(expected,fields) in definitions.items():
        with (args.evaluation_dir/name).open(newline='') as f: actual=index(list(csv.DictReader(f)),fields)
        expected=index(expected,fields);need(set(actual)==set(expected),'CSV identities differ: '+name)
        for identity,value in expected.items():check.eq(actual[identity],value,name+'/'+str(identity))
        tables[name]=len(expected)
    focal_effects=[r for r in effects if r['key'] in focus and r['token_id']==p['focal_token_id'] and r['threshold_origin']==8]
    gate=any(r['necessary_clear'] or r['sufficient_clear'] for r in focal_effects)
    expected_summary=dict(cases=len(selected),anomalous=100,normal=60,arm_records=len(metrics),effect_records=len(effects),
                          component_records=len(parts),endpoint_checks=endpoints,focus_keys=focus,model_forwards=0,training_updates=0,
                          stage_B_gate='QUALIFIED_PENDING_INDEPENDENT_AUDIT' if gate else 'NOT_QUALIFIED_NOT_RUN',
                          focus_target_eta8=[r for r in aggregate_rows if r['stratum']=='FOCUS9' and r['token_id']==p['focal_token_id'] and r['threshold_origin']==8])
    for k,v in expected_summary.items():check.eq(summary[k],v,'summary/'+k)
    budget()
    return dict(status='PASS',utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start,
                independent_implementation='Same AI system, separate implementation; not human review. No extractor/evaluator imports.',
                method='Same declared FP32 CUDA matmul and normalize; independently mask each full similarity column and argmax for DROP, direct single column for ADD; other7 reference distances are sealed inputs. Stable Python top-score sort/math.fsum; SAUF components; independent effects and full CSV/summary reduction.',
                audit_source_sha256=sha(__file__),protocol_sha256=sha(args.protocol),feature_manifest_sha256=sha(args.feature_manifest),
                parent_bundle_sha256=sha(args.parent_bundle),extraction_bundle_sha256=sha(args.extraction_bundle),
                extractor_source_sha256=p['source_sha256'],evaluator_source_sha256=cfg['source_sha256'],evaluation_summary_sha256=sha(args.evaluation_dir/'summary.json'),
                command=sys.argv,input_cases=fingerprints,feature_files_hashed=len(features),feature_files_loaded=len(used),
                extraction_parity=parity_rows,csv_rows=tables,checked_values=dict(check.counts),maximum_absolute_error=dict(check.errors),endpoint_checks=endpoints,
                recomputed_summary=expected_summary,focus_target_effects=focal_effects,model_forwards=0,training_updates=0,
                gpu_peak_allocated_bytes=gpu_peak,versions=dict(torch=torch.__version__,numpy=np.__version__,cv2=cv2.__version__),
                limitations=['Other7 references are not recomputed from their features; their per-query distances/indices are hash-bound prior inputs.',
                             'Shared FP32 matmul backend is intentional to preserve numerical/index semantics; the single-token exclusion algorithm and all evaluation formulas are independent.',
                             'GT-guided development diagnostic of memory embeddings only; no physical RGB-patch or generalization claim.','StageB gate does not establish a usable GT-free signal or authorize an unsealed method.'])


def self_test():
    import torch
    sim=torch.tensor([[.8,.8,.7,.2],[.1,.9,.9,.4],[1.0000001,.3,.2,.1]],dtype=torch.float32)
    tokens=[0,1,3]; d={k:v.numpy() for k,v in direct_block(sim,tokens).items()}
    need(d['target_original_indices'].tolist()==[0,1,0] and d['drop_index_0'].tolist()==[1,1,1],'Stable direct exclusion ties')
    need(d['target_second_indices'].tolist()==[1,2,1] and d['target_original_distances'][2]==0,'Second and clamp')
    old=np.full((8,3),.6,np.float32); idx=np.zeros((8,3),np.int64); names=['K4','K8','K7']+[x for t in tokens for x in (f'DROP_{t}',f'ADD_{t}')]
    merged=merge_direct(old,idx,d,5,tokens,names);need(np.all(merged['arm_distances'][0]==.6),'K4 unchanged')
    for t in tokens:
        need(np.all(merged['arm_distances'][names.index(f'DROP_{t}')]>=merged['arm_distances'][1]),'DROP monotonic')
        need(np.all(merged['arm_distances'][names.index(f'ADD_{t}')]<=merged['arm_distances'][2]),'ADD monotonic')
    c=dict(key='x',image='synthetic',class_name='fixture',seed=17,label=1,threshold4=.5,threshold8=.5,map_threshold4=.5,map_threshold8=.5)
    gt=np.zeros((448,448),bool);gt[20:24,30:34]=True;frac=np.ones((32,32),np.float64);n,ids=cv2.connectedComponentsWithAlgorithm(gt.astype(np.uint8),8,cv2.CV_32S,cv2.CCL_SAUF)
    r,parts,amap=measure(c,'K8',np.full(1024,.25,np.float32),np.ones((32,32),bool),gt,frac,ids,n-1,2e-5)
    need(r['score']==.25 and r['gt_mean']==.25 and len(parts)==1 and not r['gt_hit8'],'Independent rendering fixture')
    def fixture(hit):
        v=dict(r);v.update(gt_hit8=hit,gt_coverage8=float(hit),gt_peak=float(hit),gt_boundary8=False,image_alarm8=hit,positive_pixels8=int(hit),score=float(hit));return v
    arms={('x',name):fixture(h) for name,h in [('K8',False),('K7',True),('DROP_458',True),('ADD_458',False)]}
    e=contrast(c,458,8,arms);need(e['joint_clear'] and e['drop_image_alarm_delta']==1 and e['add_image_alarm_delta']==-1,'N/S fixture')
    normal=dict(c,key='n',label=0);normal_arms={('n',name):v for (_,name),v in arms.items()};ne=contrast(normal,458,8,normal_arms)
    need(not ne['eligible'] and ne['drop_gt_hit_delta'] is None and ne['drop_gt_peak_delta'] is None,'Normal NA')
    agg=aggregate([c,normal],[e,ne],['x'],[458],458);focus=next(r for r in agg if r['stratum']=='FOCUS9' and r['threshold_origin']==8)
    need(focus['normal_records']==0 and focus['drop_normal_FP_added'] is None,'Zero normal denominator')
    cmp=Compare();cmp.eq('False',False,'fixture');cmp.eq('',None,'fixture');cmp.array(np.array([1],np.int64),np.array([1],np.int64),'fixture')
    try:index([{'key':'x'},{'key':'x'}],('key',))
    except ValueError:pass
    else:raise AssertionError('Duplicate identity accepted')
    cmp.eq('1',1,'integer_fixture')
    for invalid in (1.9, True):
        try:cmp.eq(invalid,1,'integer_fixture')
        except ValueError:pass
        else:raise AssertionError('Fractional or boolean count accepted')
    return dict(status='PASS',checks=12,scientific_cases_opened=0,model_forwards=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source-root','protocol','feature-manifest','parent-bundle','extraction-bundle','evaluation-dir','output'):
        parser.add_argument('--'+name,type=Path)
    parser.add_argument('--device',default='cuda:0');parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:print(json.dumps(self_test()));return
    need(all(getattr(args,k) is not None for k in ('source_root','protocol','feature_manifest','parent_bundle','extraction_bundle','evaluation_dir','output')),'All paths required')
    need(not args.output.exists(),'Refusing existing audit output')
    result=audit(args);result['self_test']=self_test();args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k] for k in ('status','elapsed_seconds','csv_rows','maximum_absolute_error','gpu_peak_allocated_bytes')}))


if __name__=='__main__':main()
