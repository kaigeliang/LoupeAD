"""Independent arithmetic audit of saved query rotation development screen."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from common import OUT, save_json, sha256
from audit_depth_screen import ap_binary, auc_binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    selection = json.loads((OUT / 'selection_manifest.json').read_text())
    labels = {r['image']: r['label'] == 'anomaly' for r in selection['samples']}
    rows = json.loads((run / 'scores.json').read_text())
    metrics = json.loads((run / 'analysis/metrics.json').read_text())
    patches = json.loads((run / 'analysis/patch_metrics.json').read_text())
    if len(rows) != 2688 or len(metrics) != 48 or len(patches) != 144:
        raise ValueError('COUNT_MISMATCH')
    def key(r): return r['image'],r['class_name'],r['role'],r['seed'],r['k']
    aligned={key(r):r['score'] for r in rows if r['arm']=='aligned_mean'}
    separate={key(r):r['score'] for r in rows if r['arm']=='score_mean'}
    if len(aligned)!=672 or aligned.keys()!=separate.keys() or any(aligned[k]>separate[k]+1e-6 for k in aligned):
        raise ValueError('TOPK_MEAN_CONVEXITY_FAIL')
    image_errors, patch_errors = [], []
    for m in metrics:
        group = [r for r in rows if r['class_name'] == m['class'] and r['seed'] == m['seed'] and r['k'] == m['k'] and r['arm'] == m['arm']]
        dev = [r for r in group if r['role'] == 'development_query']
        cal = sorted(r['score'] for r in group if r['role'] == 'calibration')
        if len(dev) != 24 or len(cal) != 32:
            raise ValueError('GROUP_MISMATCH')
        y = np.array([labels[r['image']] for r in dev], dtype=bool)
        s = np.array([r['score'] for r in dev])
        threshold = cal[31]
        image_errors.extend([abs(auc_binary(y, s) - m['auroc']), abs(ap_binary(y, s) - m['ap']),
                             abs(float(np.mean(s[~y] > threshold)) - m['fpr']),
                             abs(float(np.mean(s[y] <= threshold)) - m['fnr'])])
    for p in patches:
        if p['status'] != 'OK':
            raise ValueError('UNIDENTIFIABLE_PATCH_GROUP')
        token = hashlib.sha256(p['image'].encode()).hexdigest()[:16]
        gt = np.load(run / f'gt_{token}.npz')['occupancy'].ravel() > 0
        maps = np.load(run / p['class'] / f"seed{p['seed']}" / f"k{p['k']}" / f'{token}.npz')
        for arm in ('global_1nn', 'score_mean', 'aligned_mean', 'misaligned_mean'):
            patch_errors.append(abs(ap_binary(gt, maps[arm]) - p[f'{arm}_ap']))
    summary=json.loads((run/'analysis/summary.json').read_text())
    classes={m['class'] for m in metrics}
    if len(classes)!=4: raise ValueError('CLASS_COUNT_MISMATCH')
    computed={}
    for cls in classes:
        computed[cls]={}
        for other,name in [('misaligned_mean','misaligned'),('global_1nn','global'),('score_mean','score')]:
            am={m['seed']:m['auroc'] for m in metrics if m['class']==cls and m['arm']=='aligned_mean'}
            bm={m['seed']:m['auroc'] for m in metrics if m['class']==cls and m['arm']==other}
            if set(am)!=set(bm) or len(am)!=3: raise ValueError('SEED_MISMATCH')
            computed[cls]['auroc_aligned_minus_'+name]=sum(am[k]-bm[k] for k in am)/3
            pg=[p for p in patches if p['class']==cls]
            if len(pg)!=36: raise ValueError('PATCH_COUNT_MISMATCH')
            computed[cls]['patch_ap_aligned_minus_'+name]=sum(p['aligned_mean_ap']-p[other+'_ap'] for p in pg)/36
        for k,v in computed[cls].items():
            image_errors.append(abs(v-summary['class_deltas'][cls][k]))
    c=list(computed.values())
    qualifies=(sum(v['auroc_aligned_minus_misaligned']>=.02 for v in c)>=3
               and min(v['auroc_aligned_minus_misaligned'] for v in c)>=-.02
               and min(v['auroc_aligned_minus_global'] for v in c)>=-.02
               and sum(v['patch_ap_aligned_minus_misaligned'] for v in c)/4>=.01
               and min(v['patch_ap_aligned_minus_misaligned'] for v in c)>=-.02
               and sum(v['patch_ap_aligned_minus_global'] for v in c)/4>=0
               and sum(v['auroc_aligned_minus_score']>=.01 for v in c)>=2
               and min(v['auroc_aligned_minus_score'] for v in c)>=-.02)
    if summary['status']!=('SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if qualifies else 'SCREEN_CRITERIA_NOT_MET'):
        raise ValueError('SCREEN_GATE_MISMATCH')
    max_image, max_patch = max(image_errors), max(patch_errors)
    if max_image > 1e-12 or max_patch > 1e-12:
        raise ValueError('INDEPENDENT_ARITHMETIC_MISMATCH')
    result = {'status': 'PASS', 'score_rows': len(rows), 'metric_groups': len(metrics),
              'patch_groups': len(patches),
              'max_image_metric_abs_error': max_image, 'max_patch_ap_abs_error': max_patch,
              'scope': 'Independent arithmetic over saved scores/maps and saved GT-grid occupancy. Does not independently reconstruct the view alignment, per-view scores, preprocessing, GT occupancy, or encoder outputs.',
              'auditor_sha256': sha256(__file__), 'arithmetic_functions_sha256': sha256(Path(__file__).with_name('audit_depth_screen.py'))}
    save_json(run / 'analysis/independent_audit.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
