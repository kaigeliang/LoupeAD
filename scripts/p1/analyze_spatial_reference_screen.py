"""Analyze a sealed fixed spatial reference screen with equal-count random control."""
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
    protocol_path = ROOT / 'research/outputs/spatial_reference_screen_v1/protocol.json'
    protocol = json.loads(protocol_path.read_text())
    if sha256(__file__) != protocol['analyzer_sha256'] or sha256(args.baseline_scores) != protocol['previous_baseline_scores_sha256']:
        raise SystemExit('ANALYZER_OR_BASELINE_HASH_MISMATCH')
    completion = json.loads((run / 'completion.json').read_text())
    seal = json.loads((run / 'scoring_seal.json').read_text())
    cfg = json.loads((run / 'run_config.json').read_text())
    if (completion['forward_images'] != 600 or completion['score_rows'] != 2688 or completion['candidate_groups'] != 672 or
        seal['scores_sha256'] != sha256(run / 'scores.json') or seal['gt_masks_read_before_seal'] or
        cfg['protocol_sha256'] != sha256(protocol_path)):
        raise SystemExit('INCOMPLETE_OR_UNSEALED_RUN')
    records = json.loads((run / 'scores.json').read_text())
    old = json.loads(args.baseline_scores.read_text())
    def key(r):
        return r['image'], r['class_name'], r['role'], r['seed'], r['k']
    names = {'A0_rotation':'rotation_full', 'A1_no_rotation':'identity_full'}
    old_scores = {(key(r), names[r['arm']]): r['score'] for r in old if r['arm'] in names and r['k'] == 4}
    new_scores = {(key(r), r['arm']): r['score'] for r in records if r['arm'] in names.values()}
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
            for k in (4,):
                maps = np.load(run / row['class_name'] / f'seed{seed}' / f'k{k}' / f'{token}.npz')
                if len(gt) != len(maps['identity_full']) or not gt.any() or gt.all():
                    patches.append({'image': row['image'], 'class': row['class_name'], 'seed': seed,
                                    'k': k, 'status': 'UNIDENTIFIABLE_GT_GRID'})
                    continue
                record = {'image': row['image'], 'class': row['class_name'], 'seed': seed, 'k': k,
                          'status': 'OK', 'positive_cells': int(gt.sum())}
                for arm in ('rotation_full', 'identity_full', 'spatial', 'random_matched'):
                    record[f'{arm}_ap'] = float(average_precision_score(gt, maps[arm]))
                patches.append(record)
    by_class = {}
    for cls in cfg['config']['classes']:
        group = [m for m in metrics if m['class'] == cls]
        delta = lambda a,b: float(np.mean([m['auroc'] for m in group if m['arm'] == a]) - np.mean([m['auroc'] for m in group if m['arm'] == b]))
        pm = [p for p in patches if p['class'] == cls and p['status'] == 'OK']
        pd = lambda a,b: float(np.mean([p[f'{a}_ap'] - p[f'{b}_ap'] for p in pm])) if pm else None
        by_class[cls] = {'auroc_spatial_minus_random': delta('spatial','random_matched'),
                         'auroc_spatial_minus_identity': delta('spatial','identity_full'),
                         'auroc_spatial_minus_rotation': delta('spatial','rotation_full'),
                         'patch_ap_spatial_minus_random': pd('spatial','random_matched'),
                         'patch_ap_spatial_minus_identity': pd('spatial','identity_full'),
                         'patch_ap_spatial_minus_rotation': pd('spatial','rotation_full'), 'valid_patch_groups': len(pm)}
    identifiable = len(patches) == 144 and all(p['status'] == 'OK' for p in patches)
    ar = [v['auroc_spatial_minus_random'] for v in by_class.values()]
    af = [v['auroc_spatial_minus_identity'] for v in by_class.values()]
    pr = [v['patch_ap_spatial_minus_random'] for v in by_class.values()]
    pf = [v['patch_ap_spatial_minus_rotation'] for v in by_class.values()]
    rotation = [v['auroc_spatial_minus_rotation'] for v in by_class.values()]
    qualifies = (identifiable and sum(x >= .02 for x in ar) >= 3 and min(ar) >= -.02
                 and min(af) >= -.02 and sum(x >= .01 for x in af) >= 2 and min(rotation) >= -.02
                 and np.mean(pr) >= .01 and min(pr) >= -.02 and np.mean(pf) >= 0)
    status = 'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if qualifies else ('SCREEN_CRITERIA_NOT_MET' if identifiable else 'INCONCLUSIVE_GT_GRID')
    candidates=json.loads((run / 'candidates.json').read_text())
    if len(candidates)!=672: raise ValueError('CANDIDATE_COUNT_MISMATCH')
    out = run / 'analysis'
    if out.exists():
        raise SystemExit('ANALYSIS_ALREADY_EXISTS')
    save_json(out / 'metrics.json', metrics)
    save_json(out / 'patch_metrics.json', patches)
    save_json(out / 'summary.json', {'status': status, 'baseline_score_parity_rows': len(new_scores),
              'baseline_score_max_abs': error, 'class_deltas': by_class,
              'min_candidates':min(x['min_candidates'] for x in candidates),
              'mean_candidate_fraction':float(np.mean([x['mean_candidates']/x['bank_cells'] for x in candidates])),
              'scope': 'Development screen only; repeated reference configurations per image are not independent. Patch AP is grid-cell AP, not pixel AP or AUPRO. Normalized image coordinates are not certified registration or semantic correspondence. No generalization or method GO.'})
    print(json.dumps(json.loads((out / 'summary.json').read_text()), indent=2))


if __name__ == '__main__':
    main()
