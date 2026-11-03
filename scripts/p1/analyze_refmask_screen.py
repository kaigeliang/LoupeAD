"""Analyze a sealed fixed reference-mask screen with a size-matched control."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from common import ROOT, OUT, save_json, sha256
from analyze_diagnostic import normal_threshold


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--baseline-scores', required=True, type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    protocol_path = ROOT / 'research/outputs/refmask_screen_v1/protocol.json'
    protocol = json.loads(protocol_path.read_text())
    if sha256(__file__) != protocol['analyzer_sha256'] or sha256(args.baseline_scores) != protocol['previous_baseline_scores_sha256']:
        raise SystemExit('ANALYZER_OR_BASELINE_HASH_MISMATCH')
    completion = json.loads((run / 'completion.json').read_text())
    seal = json.loads((run / 'scoring_seal.json').read_text())
    cfg = json.loads((run / 'run_config.json').read_text())
    if (completion['forward_images'] != 600 or completion['score_rows'] != 4032 or completion['reference_views'] != 376 or
        seal['scores_sha256'] != sha256(run / 'scores.json') or seal['gt_masks_read_before_seal'] or
        cfg['protocol_sha256'] != sha256(protocol_path)):
        raise SystemExit('INCOMPLETE_OR_UNSEALED_RUN')
    records = json.loads((run / 'scores.json').read_text())
    old = json.loads(args.baseline_scores.read_text())
    def key(r):
        return r['image'], r['class_name'], r['role'], r['seed'], r['k']
    old_scores = {key(r): r['score'] for r in old if r['arm'] == 'A0_rotation'}
    new_scores = {key(r): r['score'] for r in records if r['arm'] == 'full'}
    if len(old_scores) != 1344 or len(new_scores) != 1344 or old_scores.keys() != new_scores.keys():
        raise SystemExit('BASELINE_SCORE_IDENTITIES_MISMATCH')
    error = max(abs(old_scores[k] - v) for k, v in new_scores.items())
    if error > protocol['baseline_score_abs_tolerance']:
        raise SystemExit(f'BASELINE_SCORE_PARITY_FAIL:{error}')
    selection = json.loads((OUT / 'selection_manifest.json').read_text())
    labels = {r['image']: int(r['label'] == 'anomaly') for r in selection['samples']}
    grouped = collections.defaultdict(list)
    for r in records:
        grouped[(r['class_name'], r['seed'], r['k'], r['arm'])].append(r)
    metrics = []
    for (cls, seed, k, arm), rows in sorted(grouped.items()):
        cal = [r['score'] for r in rows if r['role'] == 'calibration']
        dev = [r for r in rows if r['role'] == 'development_query']
        if len(cal) != 32 or len(dev) != 24:
            raise ValueError('GROUP_SIZE_MISMATCH')
        y = np.array([labels[r['image']] for r in dev]); s = np.array([r['score'] for r in dev])
        tau = normal_threshold(cal)
        metrics.append({'class': cls, 'seed': seed, 'k': k, 'arm': arm,
                        'auroc': float(roc_auc_score(y, s)), 'ap': float(average_precision_score(y, s)),
                        'fpr': float((s[y == 0] > tau).mean()), 'fnr': float((s[y == 1] <= tau).mean())})
    patches = []
    for row in selection['samples']:
        if row['role'] != 'development_query' or row['label'] != 'anomaly':
            continue
        token = hashlib.sha256(row['image'].encode()).hexdigest()[:16]
        gt = np.load(run / f'gt_{token}.npz')['occupancy'].ravel() > 0
        for seed in cfg['config']['reference_seeds']:
            for k in cfg['config']['shots']:
                maps = np.load(run / row['class_name'] / f'seed{seed}' / f'k{k}' / f'{token}.npz')
                if len(gt) != len(maps['full']) or not gt.any() or gt.all():
                    patches.append({'image': row['image'], 'class': row['class_name'], 'seed': seed,
                                    'k': k, 'status': 'UNIDENTIFIABLE_GT_GRID'})
                    continue
                record = {'image': row['image'], 'class': row['class_name'], 'seed': seed, 'k': k,
                          'status': 'OK', 'positive_cells': int(gt.sum())}
                for arm in ('full', 'pca_mask', 'random_matched'):
                    record[f'{arm}_ap'] = float(average_precision_score(gt, maps[arm]))
                patches.append(record)
    by_class = {}
    for cls in cfg['config']['classes']:
        group = [m for m in metrics if m['class'] == cls]
        delta = lambda a,b: float(np.mean([m['auroc'] for m in group if m['arm'] == a]) - np.mean([m['auroc'] for m in group if m['arm'] == b]))
        pm = [p for p in patches if p['class'] == cls and p['status'] == 'OK']
        pd = lambda a,b: float(np.mean([p[f'{a}_ap'] - p[f'{b}_ap'] for p in pm])) if pm else None
        by_class[cls] = {'auroc_pca_minus_random': delta('pca_mask','random_matched'),
                         'auroc_pca_minus_full': delta('pca_mask','full'),
                         'patch_ap_pca_minus_random': pd('pca_mask','random_matched'),
                         'patch_ap_pca_minus_full': pd('pca_mask','full'), 'valid_patch_groups': len(pm)}
    identifiable = len(patches) == 288 and all(p['status'] == 'OK' for p in patches)
    ar = [v['auroc_pca_minus_random'] for v in by_class.values()]
    af = [v['auroc_pca_minus_full'] for v in by_class.values()]
    pr = [v['patch_ap_pca_minus_random'] for v in by_class.values()]
    pf = [v['patch_ap_pca_minus_full'] for v in by_class.values()]
    qualifies = (identifiable and sum(x >= .02 for x in ar) >= 3 and min(ar) >= -.02 and min(af) >= -.02
                 and np.mean(pr) >= .01 and min(pr) >= -.02 and np.mean(pf) >= 0)
    status = 'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if qualifies else ('SCREEN_CRITERIA_NOT_MET' if identifiable else 'INCONCLUSIVE_GT_GRID')
    ret = json.loads((run / 'reference_retention.json').read_text())
    out = run / 'analysis'
    if out.exists():
        raise SystemExit('ANALYSIS_ALREADY_EXISTS')
    save_json(out / 'metrics.json', metrics)
    save_json(out / 'patch_metrics.json', patches)
    save_json(out / 'summary.json', {'status': status, 'baseline_score_parity_rows': len(new_scores),
              'baseline_score_max_abs': error, 'class_deltas': by_class,
              'mean_retained_fraction': float(np.mean([r['kept']/r['total'] for r in ret])),
              'min_retained_fraction': float(min(r['kept']/r['total'] for r in ret)),
              'max_retained_fraction': float(max(r['kept']/r['total'] for r in ret)),
              'scope': 'Development screen only; repeated reference configurations per image are not independent. Patch AP is grid-cell AP, not pixel AP or AUPRO. PCA mask is a heuristic, not verified semantic foreground. No generalization or method GO.'})
    print(json.dumps(json.loads((out / 'summary.json').read_text()), indent=2))


if __name__ == '__main__':
    main()
