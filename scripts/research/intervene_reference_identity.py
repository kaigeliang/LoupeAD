#!/usr/bin/env python3
"""Sealed CPU-only single-reference interventions; no model or threshold fitting.

All arms are evaluated. GT never selects a reference. Normal costs describe
only the selected changed-image controls, not full-cohort false-positive rates.
"""
import argparse
import csv
import hashlib
import json
import platform
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import scipy
from scipy.ndimage import gaussian_filter, label

from reference_rotation_geometry import reference_token_geometry, lookup_geometry


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def write_csv(path, rows):
    with Path(path).open('x', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=sorted({k for row in rows for k in row}))
        w.writeheader()
        w.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)


def mean(values, weights):
    return float(np.sum(values * weights) / weights.sum()) if weights.sum() else None


def score_map(distances, keep, members):
    selected = distances[members]
    winner = np.asarray(members)[selected.argmin(0)]
    pre = selected.min(0).reshape(32, 32)
    d = np.where(keep, pre, 0).astype(np.float64)
    order = np.lexsort((np.arange(1024), -d.ravel()))
    score = float(d.ravel()[order[:10]].mean())
    amap = gaussian_filter(cv2.resize(d, (448, 448), interpolation=cv2.INTER_LINEAR), sigma=4).astype(np.float32)
    return pre, d, winner, order, score, amap


def arm_row(c, a, arm, geometry, component_ids, component_count, tol):
    pre, d, winners, order, score, m = score_map(a['distances_by_ref'], a['keep'], arm['members'])
    r = {k: c[k] for k in ('key', 'image', 'class_name', 'seed', 'label', 'transition')}
    r.update(arm=arm['name'], members=arm['members'], k=len(arm['members']), focal_index=arm.get('focal_index'),
             focal_reference=c['references'][arm['focal_index']] if 'focal_index' in arm else None,
             score=score, gt_mean=mean(d, a['gt_frac32']), gt_mean_pre=mean(pre, a['gt_frac32']),
             outside_mean=mean(d, 1-a['gt_frac32']), gt_pixels=int(a['gt448'].sum()),
             gt_peak=float(m[a['gt448']].max()) if a['gt448'].any() else None,
             top_boundary_gap=float(d.ravel()[order[9]]-d.ravel()[order[10]]))
    r['top_boundary_sensitive'] = r['top_boundary_gap'] <= 2*tol
    source_idx = a['indices_by_ref'][winners, np.arange(1024)]
    g = lookup_geometry(source_idx, geometry)
    weights = (a['gt_frac32'] * a['keep']).ravel()
    r.update(gt_winner_border_fraction=mean(g['outside_any'], weights),
             gt_winner_border_weight=mean(g['outside_weight_mean'], weights),
             top10_winner_border_fraction=float(g['outside_any'][order[:10]].mean()))
    if a['gt_frac32'].sum():
        token = int(np.argmax(np.where(a['gt_frac32'] > 0, a['d4'], -np.inf)))
        r.update(fixed_gt_token=token, fixed_gt_token_kept=bool(a['keep'].ravel()[token]),
                 fixed_gt_token_fraction=float(a['gt_frac32'].ravel()[token]),
                 fixed_gt_winner_reference=c['references'][int(winners[token])],
                 fixed_gt_winner_index=int(winners[token]), fixed_gt_winner_token_index=int(source_idx[token]))
        for name in ('angle_degrees', 'patch_row', 'patch_col', 'outside_any', 'outside_pixel_fraction',
                     'outside_weight_mean', 'center_source_x', 'center_source_y', 'center_inside_pixel_center_hull'):
            r['fixed_gt_winner_'+name] = g[name][token].item()
    components = []
    for j in (4, 8):
        tau, eta = c[f'threshold{j}'], c[f'map_threshold{j}']
        positive = m > eta
        r.update({f'image_alarm{j}': bool(score > tau), f'image_margin{j}': score-tau,
                  f'image_boundary{j}': abs(score-tau) <= tol,
                  f'positive_pixels{j}': int(positive.sum()),
                  f'gt_hit{j}': bool((positive & a['gt448']).any()),
                  f'gt_coverage{j}': float(positive[a['gt448']].mean()) if a['gt448'].any() else None,
                  f'gt_margin{j}': r['gt_peak']-eta if r['gt_peak'] is not None else None,
                  f'gt_boundary{j}': abs(r['gt_peak']-eta) <= tol if r['gt_peak'] is not None else None,
                  f'gated_gt_hit{j}': bool(score > tau and (positive & a['gt448']).any()),
                  f'near_threshold_pixels{j}': int((np.abs(m.astype(float)-eta) <= tol).sum())})
    for component in range(1, component_count+1):
        mask = component_ids == component
        z = {k: r[k] for k in ('key', 'class_name', 'seed', 'transition', 'arm')}
        z.update(component=component, pixels=int(mask.sum()), peak=float(m[mask].max()))
        for j in (4, 8):
            z.update({f'hit{j}': bool((m[mask] > c[f'map_threshold{j}']).any()),
                      f'coverage{j}': float((m[mask] > c[f'map_threshold{j}']).mean())})
        components.append(z)
    return r, components, m


def classify(add_loss, remove_restore, eligible):
    if not eligible:
        return 'NOT_ELIGIBLE'
    return {(True, True): 'SINGLE_SUFFICIENT_AND_DELETION_RESTORES',
            (True, False): 'SINGLE_SUFFICIENT_BUT_OTHER_SUPPORT_MAINTAINS',
            (False, True): 'JOINT_EFFECT_WITH_DELETION_RESTORATION',
            (False, False): 'NO_SINGLE_HIT_CHANGE'}[add_loss, remove_restore]


def effects(cases, rows):
    lookup = {(r['key'], r['arm']): r for r in rows}
    output = []
    for c in cases:
        k4, k8 = lookup[c['key'], 'K4'], lookup[c['key'], 'K8']
        for i in range(4, 8):
            add, remove = lookup[c['key'], f'K5_add_{i}'], lookup[c['key'], f'K7_remove_{i}']
            for j in (4, 8):
                r = {k: c[k] for k in ('key', 'image', 'class_name', 'seed', 'label', 'transition')}
                r.update(reference_index=i, reference=c['references'][i], threshold_origin=j,
                         gt_eligible=bool(c['label'] and k4[f'gt_hit{j}'] and not k8[f'gt_hit{j}']))
                r['addition_gt_loss'] = bool(c['label'] and k4[f'gt_hit{j}'] and not add[f'gt_hit{j}'])
                r['removal_gt_restore'] = bool(c['label'] and not k8[f'gt_hit{j}'] and remove[f'gt_hit{j}'])
                r['taxonomy'] = classify(r['addition_gt_loss'], r['removal_gt_restore'], r['gt_eligible'])
                r.update(add_score_delta=add['score']-k4['score'], remove_score_delta=remove['score']-k8['score'],
                         add_image_alarm_delta=int(add[f'image_alarm{j}'])-int(k4[f'image_alarm{j}']),
                         remove_image_alarm_delta=int(remove[f'image_alarm{j}'])-int(k8[f'image_alarm{j}']),
                         add_gt_peak_delta=add['gt_peak']-k4['gt_peak'] if c['label'] else None,
                         remove_gt_peak_delta=remove['gt_peak']-k8['gt_peak'] if c['label'] else None,
                         add_gt_coverage_delta=add[f'gt_coverage{j}']-k4[f'gt_coverage{j}'] if c['label'] else None,
                         remove_gt_coverage_delta=remove[f'gt_coverage{j}']-k8[f'gt_coverage{j}'] if c['label'] else None,
                         any_gt_boundary=any(x[f'gt_boundary{j}'] for x in (k4,k8,add,remove)) if c['label'] else None,
                         any_image_boundary=any(x[f'image_boundary{j}'] for x in (k4,k8,add,remove)))
                require(r['add_score_delta'] <= 1e-12 and r['remove_score_delta'] >= -1e-12, 'Nonmonotone intervention')
                output.append(r)
    costs = []
    for cls, seed in sorted({(c['class_name'], c['seed']) for c in cases}):
        refs = next(c['references'] for c in cases if (c['class_name'], c['seed']) == (cls, seed))
        for i in range(4, 8):
            for j in (4, 8):
                group = [r for r in output if not r['label'] and (r['class_name'],r['seed'],r['reference_index'],r['threshold_origin']) == (cls,seed,i,j)]
                row = dict(class_name=cls, seed=seed, reference_index=i, reference=refs[i], threshold_origin=j,
                           selected_normal_records=len(group), selected_normal_images=len({r['image'] for r in group}),
                           cost_status='SELECTED_CONTROLS_ONLY' if group else 'UNKNOWN_NO_CONTROLS')
                for mode in ('add', 'remove'):
                    for name, val in (('increases',1),('decreases',-1),('unchanged',0)):
                        row[f'{mode}_alarm_{name}'] = sum(r[f'{mode}_image_alarm_delta']==val for r in group) if group else None
                costs.append(row)
    cost_lookup = {(r['class_name'],r['seed'],r['reference_index'],r['threshold_origin']):r for r in costs}
    for r in output:
        cost = cost_lookup[r['class_name'],r['seed'],r['reference_index'],r['threshold_origin']]
        r.update({k:cost[k] for k in ('selected_normal_records','selected_normal_images','cost_status',
                                    'add_alarm_decreases','remove_alarm_increases')})
    return output, costs


def figure(path, cases, rows, focus):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = ['K4']+[f'K5_add_{i}' for i in range(4,8)]+[f'K7_remove_{i}' for i in range(4,8)]+['K8']
    cases = [c for c in cases if c['key'] in focus]
    lookup = {(r['key'],r['arm']):r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(18,9), constrained_layout=True)
    for col,j in enumerate((4,8)):
        for row,field in enumerate(('gt_margin','image_margin')):
            ax=axes[row,col]
            values=np.array([[lookup[c['key'],n][f'{field}{j}'] for n in names] for c in cases])
            lim=max(float(np.abs(values).max()),1e-12)
            im=ax.imshow(values,cmap='RdBu_r',vmin=-lim,vmax=lim,aspect='auto')
            ax.set_xticks(range(10),names,rotation=45,ha='right')
            ax.set_yticks(range(len(cases)),[f"{c['class_name']} {Path(c['image']).stem} s{c['seed']}" for c in cases])
            meaning='at least one GT pixel above threshold' if field=='gt_margin' else 'image alarm'
            ax.set_title(f'{field}: fixed K{j}; positive = {meaning}',fontsize=10)
            for y in range(len(cases)):
                for x in range(10):ax.text(x,y,f'{values[y,x]:+.3f}',ha='center',va='center',fontsize=8,color='white' if abs(values[y,x])>.6*lim else 'black')
            fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle('Five prior local hit losses; all single-reference interventions; zero model forwards')
    fig.savefig(path,dpi=150);plt.close(fig)


def run(args):
    start=time.monotonic(); p=read(args.protocol); b=read(args.bundle)
    require(sha(__file__)==p['source_sha256'], 'Source not sealed')
    require(sha(Path(__file__).with_name('reference_rotation_geometry.py'))==p['geometry_source_sha256'], 'Geometry source not sealed')
    require(sha(args.bundle)==p['bundle_sha256'] and b['status']=='PASS', 'Unexpected bundle')
    require([c['key'] for c in b['cases']]==p['case_keys'], 'Case set differs')
    for group in {(c['class_name'],c['seed']) for c in b['cases']}:
        records=[c for c in b['cases'] if (c['class_name'],c['seed'])==group]
        require(len({tuple(c['references']) for c in records})==1,'Inconsistent same-group references')
        for name in ('threshold4','threshold8','map_threshold4','map_threshold8'):
            require(len({c[name] for c in records})==1,'Inconsistent same-group thresholds')
    require(not args.out.exists(), 'Refusing existing output')
    args.out.mkdir(parents=True)
    rows,parts,endpoint_checks=[],[],[]
    geometry=reference_token_geometry();tol=p['numerical']['sensitivity_scale']
    try:
        for c in b['cases']:
            path=(args.bundle.parent/c['npz']).resolve()
            require(args.bundle.resolve().parent in path.parents and sha(path)==c['npz_sha256'], 'NPZ hash/path mismatch')
            with np.load(path,allow_pickle=False) as z:a={name:z[name] for name in z.files}
            require(a['distances_by_ref'].shape==(8,1024) and np.isfinite(a['distances_by_ref']).all(),'Bad distances')
            require(bool(c['label'])==bool(a['gt448'].any()),'Label/GT mismatch')
            ids,n=label(a['gt448'],np.ones((3,3),np.uint8))
            for arm in p['arms']:
                row,components,m=arm_row(c,a,arm,geometry,ids,n,tol)
                if arm['name'] in ('K4','K8'):
                    k=len(arm['members']);err=float(np.abs(m.astype(float)-a[f'map{k}'].astype(float)).max())
                    require(err<=p['numerical']['endpoint_map_atol'],'Endpoint map error')
                    require(abs(row['score']-c[f'score{k}_historical'])<=p['numerical']['scalar_atol'],'Endpoint score error')
                    for j in (4,8):
                        saved=a[f'map{k}']>c[f'map_threshold{j}']
                        require(row[f'positive_pixels{j}']==int(saved.sum()) and row[f'gt_hit{j}']==bool((saved&a['gt448']).any()),'Endpoint discrete parity')
                    endpoint_checks.append(dict(key=c['key'],arm=arm['name'],map_maxabs=err,score_error=abs(row['score']-c[f'score{k}_historical'])))
                rows.append(row);parts.extend(components)
            require(time.monotonic()-start < p['budget']['max_cpu_seconds'],'CPU time cap exceeded')
        ef,costs=effects(b['cases'],rows)
        require(len(rows)==p['budget']['arm_records'] and len(ef)==p['budget']['effect_records'],'Unexpected record count')
        focus=[r for r in ef if r['key'] in p['focus_keys']]
        for name,records in [('arm_metrics.csv',rows),('component_metrics.csv',parts),('identity_effects.csv',ef),('normal_costs.csv',costs),('focus_effects.csv',focus)]:write_csv(args.out/name,records)
        figure(args.out/'focus_margins.png',b['cases'],rows,p['focus_keys'])
        summary=dict(status='COMPLETE',utc=datetime.now(timezone.utc).isoformat(),source_sha256=sha(__file__),protocol_sha256=sha(args.protocol),bundle_sha256=sha(args.bundle),
                     versions=dict(python=platform.python_version(),machine=platform.machine(),numpy=np.__version__,cv2=cv2.__version__,scipy=scipy.__version__),
                     cases=len(b['cases']),unique_images=len({c['image'] for c in b['cases']}),arm_records=len(rows),effect_records=len(ef),component_records=len(parts),
                     model_forwards=0,training_updates=0,elapsed_seconds=time.monotonic()-start,endpoint_checks=endpoint_checks,
                     focus_counts={str(j):dict(Counter(r['taxonomy'] for r in focus if r['threshold_origin']==j)) for j in (4,8)},
                     all_counts={t:{str(j):dict(Counter(r['taxonomy'] for r in ef if r['transition']==t and r['threshold_origin']==j)) for j in (4,8)} for t in sorted({c['transition'] for c in b['cases']})},
                     focus_keys=p['focus_keys'],normal_cost_cells=len(costs),normal_cost_unknown_cells=sum(r['cost_status']=='UNKNOWN_NO_CONTROLS' for r in costs),
                     geometry_limit='Sampling footprint weights only; not RGB intensity attribution, semantic correspondence, or DINO receptive-field independence.',
                     scope=p['scope'],output_sha256={x.name:sha(x) for x in args.out.iterdir() if x.is_file()})
        require(sum(x.stat().st_size for x in args.out.iterdir())<p['budget']['max_output_bytes'],'Output byte cap')
        require(time.monotonic()-start<p['budget']['max_cpu_seconds'],'CPU time cap exceeded')
        save(args.out/'summary.json',summary)
        print(json.dumps({k:summary[k] for k in ('status','cases','arm_records','effect_records','elapsed_seconds','focus_counts')}))
    except Exception as error:
        save(args.out/'failure.json',dict(status='FAILED',source_sha256=sha(__file__),exception=repr(error),traceback=traceback.format_exc(),completed_arm_rows=len(rows),elapsed_seconds=time.monotonic()-start))
        raise


def self_test():
    ds=np.ones((8,1024),np.float32);ds[4]=.2;ds[5]=.3
    keep=np.ones((32,32),bool);keep[0,0]=False
    a=score_map(ds,keep,list(range(4)));b=score_map(ds,keep,list(range(4))+[4]);c=score_map(ds,keep,[0,1,2,3,5,6,7])
    assert a[1][0,0]==b[1][0,0]==0 and abs(a[4]-1)<1e-12 and abs(b[4]-.2)<1e-7 and abs(c[4]-.3)<1e-7
    assert classify(True,True,True)=='SINGLE_SUFFICIENT_AND_DELETION_RESTORES'
    assert classify(True,False,True)=='SINGLE_SUFFICIENT_BUT_OTHER_SUPPORT_MAINTAINS'
    assert classify(False,True,True)=='JOINT_EFFECT_WITH_DELETION_RESTORATION'
    assert classify(False,False,False)=='NOT_ELIGIBLE'
    assert np.all(b[5]<=a[5]) and not (np.array([.5])>.5).any()
    print('PASS: member identity, masking, score, map monotonicity, strict thresholds, four-state semantics')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path);parser.add_argument('--protocol',type=Path);parser.add_argument('--out',type=Path)
    parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:self_test()
    elif args.bundle and args.protocol and args.out:run(args)
    else:parser.error('Use --self-test or --bundle PATH --protocol PATH --out NEW_DIR')
