#!/usr/bin/env python3
"""Evaluate sealed memory-token counterfactuals after GT-free extraction.

No model, fitting or token selection. Both original thresholds and every
prespecified neighbor control are reported on the complete declared cohort.
"""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def write_csv(path, rows):
    with Path(path).open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)


def render(raw, keep):
    d = np.where(keep, raw.reshape(32, 32), 0).astype(np.float64)
    score = float(np.partition(d.ravel(), 1014)[-10:].mean())
    amap = gaussian_filter(cv2.resize(d, (448, 448), interpolation=cv2.INTER_LINEAR), 4).astype(np.float32)
    return d, score, amap


def measures(c, name, raw, keep, gt, frac, ids, n, scale):
    d, score, amap = render(raw, keep)
    r = {k: c[k] for k in ('key', 'image', 'class_name', 'seed', 'label')}
    pixels = int(gt.sum())
    r.update(arm=name, score=score, gt_pixels=pixels, gt_peak=float(amap[gt].max()) if pixels else None,
             gt_mean=float((d * frac).sum() / frac.sum()) if frac.sum() else None)
    parts = []
    for j in (4, 8):
        tau, eta = c[f'threshold{j}'], c[f'map_threshold{j}']
        positive = amap > eta
        r.update({f'image_alarm{j}': bool(score > tau), f'image_margin{j}': score-tau,
                  f'image_boundary{j}': abs(score-tau) <= scale,
                  f'positive_pixels{j}': int(positive.sum()), f'gt_hit{j}': bool((positive & gt).any()),
                  f'gt_coverage{j}': float(positive[gt].mean()) if pixels else None,
                  f'gt_boundary{j}': abs(r['gt_peak']-eta) <= scale if pixels else None,
                  f'gated_gt_hit{j}': bool(score > tau and (positive & gt).any())})
    for component in range(1, n+1):
        mask = ids == component
        q = dict(key=c['key'], image=c['image'], arm=name, component=component,
                 pixels=int(mask.sum()), peak=float(amap[mask].max()))
        for j in (4, 8):
            q.update({f'hit{j}': bool((amap[mask] > c[f'map_threshold{j}']).any()),
                      f'coverage{j}': float((amap[mask] > c[f'map_threshold{j}']).mean())})
        parts.append(q)
    return r, parts, amap


def effect(c, token, j, lookup):
    b8, b7, drop, add = [lookup[c['key'], name] for name in ('K8', 'K7', f'DROP_{token}', f'ADD_{token}')]
    h, alarm, boundary = f'gt_hit{j}', f'image_alarm{j}', f'gt_boundary{j}'
    eligible = bool(c['label'] and not b8[h] and b7[h])
    necessary = bool(eligible and drop[h])
    sufficient = bool(eligible and not add[h])
    clear_drop = bool(necessary and not b8[boundary] and not drop[boundary])
    clear_add = bool(sufficient and not b7[boundary] and not add[boundary])
    r = {k: c[k] for k in ('key', 'image', 'label')}
    r.update(token_id=token, threshold_origin=j, eligible=eligible,
             necessary=necessary, sufficient=sufficient, joint=necessary and sufficient,
             necessary_clear=clear_drop, sufficient_clear=clear_add, joint_clear=clear_drop and clear_add)
    for mode, before, after in (('drop', b8, drop), ('add', b7, add)):
        r.update({f'{mode}_image_alarm_delta': int(after[alarm])-int(before[alarm]),
                  f'{mode}_positive_pixels_delta': after[f'positive_pixels{j}']-before[f'positive_pixels{j}'],
                  f'{mode}_score_delta': after['score']-before['score'],
                  f'{mode}_gt_hit_delta': int(after[h])-int(before[h]) if c['label'] else None,
                  f'{mode}_gt_coverage_delta': after[f'gt_coverage{j}']-before[f'gt_coverage{j}'] if c['label'] else None,
                  f'{mode}_gt_peak_delta': after['gt_peak']-before['gt_peak'] if c['label'] else None})
    return r


def run(args):
    start = time.monotonic()
    p, b, parent = read(args.protocol), read(args.bundle), read(args.parent_bundle)
    cfg = p['evaluation']
    need(sha(__file__) == cfg['source_sha256'], 'Evaluator source not sealed')
    need(sha(args.parent_bundle) == p['bundle_sha256'] == cfg['parent_bundle_sha256'], 'Parent bundle SHA')
    need(b['status'] == 'PASS', 'Extractor not PASS')
    need(b['protocol_sha256'] == sha(args.protocol), 'Extraction protocol differs')
    need(bool(p['source_sha256']) and b['source_sha256'] == p['source_sha256'], 'Extractor source binding')
    need(b['feature_manifest_sha256'] == p['feature_manifest_sha256'], 'Feature manifest binding')
    need(b['arm_names'] == [a['name'] for a in p['arms']], 'Arm order differs')
    need([c['key'] for c in b['cases']] == p['case_keys'], 'Case identity/order differs')
    cases = {c['key']: c for c in parent['cases']}
    selected = [cases[k] for k in p['case_keys']]
    need(len(selected) == cfg['cases'] and sum(c['label'] for c in selected) == cfg['anomalous'], 'Cohort denominator')
    need(len(selected)-sum(c['label'] for c in selected) == cfg['normal'], 'Normal denominator')
    need(len(set(cfg['focus_keys'])) == len(cfg['focus_keys']) == 9, 'Nine unique focus cases required')
    need(set(cfg['focus_keys']) <= set(p['case_keys']) and all(cases[k]['label'] == 1 for k in cfg['focus_keys']), 'Focus identity/label')
    need(not args.out.exists(), 'Refusing existing output')
    args.out.mkdir(parents=True)
    rows, components, endpoints = [], [], []
    for entry in b['cases']:
        c = cases[entry['key']]
        path = (args.bundle.parent / entry['npz']).resolve()
        original = (args.parent_bundle.parent / c['npz']).resolve()
        need(args.bundle.parent.resolve() in path.parents and sha(path) == entry['npz_sha256'], 'Extracted array hash/path')
        need(args.parent_bundle.parent.resolve() in original.parents and sha(original) == c['npz_sha256'], 'Original array hash/path')
        with np.load(path, allow_pickle=False) as z:
            raw, keep = z['arm_distances'], z['keep']
        with np.load(original, allow_pickle=False) as z:
            a = {k: z[k] for k in ('gt448', 'gt_frac32', 'keep', 'd4_pre', 'd8_pre', 'map4', 'map8', 'distances_by_ref')}
        need(raw.shape == (13, 1024) and raw.dtype == np.float32 and np.isfinite(raw).all(), 'Bad raw arm distances')
        need(np.array_equal(keep, a['keep']), 'Keep changed')
        need(bool(c['label']) == bool(a['gt448'].any()), 'Label/GT support')
        expected_k7 = a['distances_by_ref'][[i for i in range(8) if i != p['target_reference_index']]].min(0)
        need(np.array_equal(raw[b['arm_names'].index('K7')], expected_k7), 'K7 anchor differs from original seven-reference minimum')
        ids, n = label(a['gt448'], np.ones((3, 3), np.uint8))
        for index, name in enumerate(b['arm_names']):
            row, comp, amap = measures(c, name, raw[index], keep, a['gt448'], a['gt_frac32'], ids, n, cfg['numerical_scale'])
            rows.append(row); components.extend(comp)
            if name in ('K4', 'K8'):
                k = int(name[1:])
                errors = dict(raw=float(np.abs(raw[index].reshape(32, 32)-a[f'd{k}_pre']).max()),
                              map=float(np.abs(amap.astype(float)-a[f'map{k}']).max()),
                              score=abs(row['score']-c[f'score{k}_historical']))
                need(errors['raw'] <= p['numerical']['distance_atol'] and errors['map'] <= cfg['map_atol'] and errors['score'] <= cfg['score_atol'], 'Endpoint numerical parity')
                for j in (4, 8):
                    old = a[f'map{k}'] > c[f'map_threshold{j}']
                    need(row[f'positive_pixels{j}'] == int(old.sum()) and row[f'gt_hit{j}'] == bool((old & a['gt448']).any()), 'Endpoint discrete parity')
                    need(row[f'image_alarm{j}'] == bool(c[f'score{k}_historical'] > c[f'threshold{j}']), 'Endpoint image parity')
                endpoints.append(dict(key=c['key'], arm=name, **errors))
        need(time.monotonic()-start < cfg['max_wall_seconds'], 'Evaluation time cap')
    lookup = {(r['key'], r['arm']): r for r in rows}
    effects = [effect(c, token, j, lookup) for c in selected for token in p['token_ids'] for j in (4, 8)]
    need(len(rows) == cfg['arm_records'] and len(effects) == cfg['effect_records'], 'Output counts')
    aggregates = []
    for stratum in ('ALL', 'FOCUS9', 'OTHER_THAN_FOCUS9'):
        keys = {c['key'] for c in selected if stratum == 'ALL' or (c['key'] in cfg['focus_keys']) == (stratum == 'FOCUS9')}
        for token in p['token_ids']:
            for j in (4, 8):
                es = [r for r in effects if r['key'] in keys and r['token_id'] == token and r['threshold_origin'] == j]
                anomalies, normals = [r for r in es if r['label']], [r for r in es if not r['label']]
                z = dict(stratum=stratum, token_id=token, role='target' if token == p['focal_token_id'] else 'neighbor_control', threshold_origin=j,
                         anomalous_records=len(anomalies), normal_records=len(normals))
                for field in ('eligible', 'necessary', 'sufficient', 'joint', 'necessary_clear', 'sufficient_clear', 'joint_clear'):
                    z[field] = sum(r[field] for r in anomalies) if anomalies else None
                for mode in ('drop', 'add'):
                    z[mode+'_image_FN_recovered'] = sum(r[mode+'_image_alarm_delta'] == 1 for r in anomalies)
                    z[mode+'_image_TP_lost'] = sum(r[mode+'_image_alarm_delta'] == -1 for r in anomalies)
                    z[mode+'_normal_FP_added'] = sum(r[mode+'_image_alarm_delta'] == 1 for r in normals) if normals else None
                    z[mode+'_normal_FP_removed'] = sum(r[mode+'_image_alarm_delta'] == -1 for r in normals) if normals else None
                    z[mode+'_normal_map_pixels_delta_mean'] = float(np.mean([r[mode+'_positive_pixels_delta'] for r in normals])) if normals else None
                aggregates.append(z)
    focal = [r for r in effects if r['key'] in cfg['focus_keys'] and r['token_id'] == p['focal_token_id'] and r['threshold_origin'] == 8]
    gate = any(r['necessary_clear'] or r['sufficient_clear'] for r in focal)
    for name, data in (('arm_metrics', rows), ('component_metrics', components), ('token_effects', effects), ('summary_by_token', aggregates)):
        write_csv(args.out / (name+'.csv'), data)
    summary = dict(status='COMPLETE', utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha(__file__),
                   protocol_sha256=sha(args.protocol), extraction_bundle_sha256=sha(args.bundle), parent_bundle_sha256=sha(args.parent_bundle),
                   cases=len(selected), anomalous=cfg['anomalous'], normal=cfg['normal'], arm_records=len(rows), effect_records=len(effects),
                   component_records=len(components), endpoint_checks=endpoints, focus_keys=cfg['focus_keys'],
                   stage_B_gate='QUALIFIED_PENDING_INDEPENDENT_AUDIT' if gate else 'NOT_QUALIFIED_NOT_RUN',
                   focus_target_eta8=[r for r in aggregates if r['stratum']=='FOCUS9' and r['token_id']==p['focal_token_id'] and r['threshold_origin']==8],
                   model_forwards=0, training_updates=0, elapsed_seconds=time.monotonic()-start,
                   output_sha256={f.name:sha(f) for f in args.out.iterdir()},
                   limitations=['GT chooses the original target and evaluates counterfactuals; no deployable selector is evaluated.',
                                'Memory-token counterfactual, not physical RGB patch causation or encoder receptive-field isolation.',
                                'All original report cases are exposed development; focus9 and other-than-focus9 are not independent holdouts.',
                                'Original fixed tau/eta reused without new calibration; image alarm and raw local hit are distinct endpoints.'])
    save(args.out / 'summary.json', summary)
    need(sum(f.stat().st_size for f in args.out.iterdir()) < cfg['max_output_bytes'], 'Output cap')
    need(time.monotonic()-start < cfg['max_wall_seconds'], 'Evaluation time cap')
    print(json.dumps({k:summary[k] for k in ('status','cases','arm_records','effect_records','stage_B_gate','focus_target_eta8','elapsed_seconds')}))


def self_test():
    keep = np.ones((32, 32), bool)
    _, score, amap = render(np.full(1024, .25, np.float32), keep)
    need(score == .25 and np.all(amap == .25), 'Constant rendering')
    c = dict(key='a', image='synthetic', label=1)
    def row(hit, alarm):
        return dict(gt_hit8=hit, image_alarm8=alarm, gt_boundary8=False, score=float(alarm), positive_pixels8=int(hit), gt_coverage8=float(hit), gt_peak=float(hit))
    lookup = {('a',n): row(h,h) for n,h in [('K8',False),('K7',True),('DROP_458',True),('ADD_458',False)]}
    e = effect(c,458,8,lookup)
    need(e['joint_clear'] and e['drop_image_alarm_delta']==1 and e['add_image_alarm_delta']==-1, 'Necessary/sufficient signs')
    c['label']=0
    e=effect(c,458,8,lookup)
    need(not e['eligible'] and e['drop_gt_hit_delta'] is None, 'Normal GT is undefined')
    print('PASS: rendering, necessity/sufficiency, direction, normal GT NA; zero scientific cases')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','bundle','parent-bundle','out'):
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--self-test', action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        need(all(getattr(args,n) is not None for n in ('protocol','bundle','parent_bundle','out')), 'All paths required')
        run(args)
