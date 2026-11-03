"""Evaluate sealed GT-free scores; never select thresholds using test labels.

Usage: python evaluate_ibadas_reference_probe.py --source SOURCE --data DATA
       --run RUN --out RESULT.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import average_precision_score, roc_auc_score


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(a):
    p = json.loads((a.source / 'protocol.json').read_text())
    m = json.loads((a.source / 'manifest.json').read_text())
    receipt = json.loads((a.run / 'score_complete.json').read_text())
    assert receipt['status'] == 'SCORES_COMPLETE_GT_NOT_READ'
    assert receipt['protocol_sha256'] == sha(a.source / 'protocol.json')
    assert receipt['manifest_sha256'] == p['manifest_sha256'] == sha(a.source / 'manifest.json')
    queries = {q['image']: q for q in m['queries']}
    rows, summaries = [], []
    for g in receipt['score_groups']:
        assert sha(a.run / g['path']) == g['sha256']
        ds = np.load(a.run / g['path'])
        assert ds.shape == (len(g['images']), 1024) and np.isfinite(ds).all()
        scores = np.sort(ds, axis=1)[:, -10:].mean(axis=1)
        maps = [gaussian_filter(cv2.resize(d.reshape(32, 32), (448, 448),
                 interpolation=cv2.INTER_LINEAR), sigma=4).astype(np.float32) for d in ds]
        n = g['calibration_n']
        it = float(scores[:n].max())
        pt = float(max(np.quantile(x, .999, method='linear') for x in maps[:n]))
        labels, eval_scores, masks, eval_maps = [], [], [], []
        for i in range(n, len(g['images'])):
            q = queries[g['images'][i]]
            regions = {}
            for kind in ['residual', 'nuisance']:
                path = q[kind + '_mask']
                regions[kind] = (np.asarray(Image.open(a.data / path).convert('L').resize(
                    (448, 448), Image.Resampling.NEAREST)) > 0) if path else np.zeros((448,448), bool)
                if path:
                    assert regions[kind].any(), ('empty resized region', path)
            y = q['group'] in ['residual_only', 'cooccurring']
            row = dict(scene=g['scene'], seed=g['seed'], arm=g['arm'], image=q['image'],
                       group=q['group'], label=int(y), score=float(scores[i]),
                       alert=bool(scores[i] > it), image_threshold=it, pixel_threshold=pt,
                       residual_hit=bool(((maps[i] > pt) & regions['residual']).any()))
            for kind, region in regions.items():
                row[kind + '_mean'] = float(maps[i][region].mean()) if region.any() else None
            rows.append(row)
            labels.append(y); eval_scores.append(float(scores[i]))
            masks.append(regions['residual'].ravel()); eval_maps.append(maps[i].ravel())
        part = rows[-len(labels):]
        summaries.append(dict(scene=g['scene'], seed=g['seed'], arm=g['arm'],
            image_threshold=it, pixel_threshold=pt,
            normal_fp=sum(r['alert'] and not r['label'] for r in part),
            residual_tp=sum(r['alert'] and r['label'] for r in part),
            residual_localized=sum(r['residual_hit'] for r in part),
            normal_n=sum(not y for y in labels), residual_n=sum(labels),
            image_auroc=float(roc_auc_score(labels, eval_scores)),
            pixel_ap=float(average_precision_score(np.concatenate(masks), np.concatenate(eval_maps)))))
    indexed = {(r['scene'],r['seed'],r['arm'],r['image']):r for r in rows}
    scene_effects, inconclusive = [], []
    for scene in m['scenes']:
        sid = scene['scene']; effects = {}
        qs = [q for q in m['queries'] if q['scene']==sid and q['group']=='cooccurring']
        for control in ['A','B']:
            for region in ['nuisance','residual']:
                per_seed = []
                for seed in p['seeds']:
                    ratios = []
                    for q in qs:
                        base = indexed[sid,seed,control,q['image']][region+'_mean']
                        dirty = indexed[sid,seed,'D',q['image']][region+'_mean']
                        if base is None or base <= 1e-6:
                            inconclusive.append([sid,seed,control,q['image'],region])
                        else:
                            ratios.append(dirty/base)
                    per_seed.append(float(np.mean(ratios)) if len(ratios)==len(qs) else None)
                effects[region+'_ratio_vs_'+control] = float(np.mean(per_seed)) if all(x is not None for x in per_seed) else None
        scene_effects.append(dict(scene=sid, **effects))
    totals = {arm:{k:sum(r[k] for r in summaries if r['arm']==arm)
                   for k in ['normal_fp','residual_tp','residual_localized','normal_n','residual_n']}
              for arm in ['A','B','D']}
    macro = {k:float(np.mean([r[k] for r in scene_effects]))
             for k in scene_effects[0] if k!='scene'} if not inconclusive else None
    positive_scenes = sum(all(r['nuisance_ratio_vs_'+c] is not None and
                             r['nuisance_ratio_vs_'+c]<1 for c in ['A','B']) for r in scene_effects)
    primary = (all(macro['nuisance_ratio_vs_'+c]<=.9 and macro['residual_ratio_vs_'+c]>=.95
                   for c in ['A','B']) and positive_scenes>=4) if macro else False
    secondary = all(totals['D']['normal_fp']<=totals[c]['normal_fp'] and
                    totals['D']['residual_tp']>=totals[c]['residual_tp'] for c in ['A','B'])
    result = dict(status='INCONCLUSIVE' if inconclusive else ('SIMPLE_CONTROL_PASS' if primary and secondary else 'NO_GO'),
        primary_pass=primary, secondary_pass=secondary, positive_scenes=positive_scenes,
        macro_ratios=macro, scene_effects=scene_effects, totals=totals,
        inconclusive=inconclusive, groups=summaries, rows=rows,
        score_receipt_sha256=sha(a.run/'score_complete.json'), evaluator_sha256=sha(Path(__file__)),
        aggregation='Per-query D/control ratios, equal query then seed then scene means; no selection.',
        boundary='Development diagnostic of a known control; not novel method, causal isolation or CVPR GO.')
    with a.out.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['rows','groups','scene_effects']},indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    for flag in ['source','data','run','out']:
        parser.add_argument('--'+flag,type=Path,required=True)
    main(parser.parse_args())
