"""Future CPU image-metric/trace analysis of a completed authorized P1 run. No fitting."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

from common import OUT, save_json, sha256


def normal_threshold(scores, alpha=.05):
    ordered = sorted(scores)
    rank = math.ceil((len(ordered) + 1) * (1 - alpha))
    return ordered[rank-1] if rank <= len(ordered) else math.inf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    run = args.run_dir
    if not (run / 'completion.json').exists() or (run / 'failure.json').exists():
        raise SystemExit('A complete, non-failed run is required; partial results must be audited separately')
    import numpy as np
    from sklearn.metrics import roc_auc_score, average_precision_score
    cfg = json.loads((run / 'run_config.json').read_text())
    if cfg['selection_sha256'] != sha256(OUT / 'selection_manifest.json'):
        raise ValueError('Run selection does not match frozen development set')
    selection = json.loads((OUT / 'selection_manifest.json').read_text())
    labels = {r['image']: int(r['label'] == 'anomaly') for r in selection['samples']}
    grouped = collections.defaultdict(list)
    for row in json.loads((run / 'scores.json').read_text()):
        grouped[(row['class_name'], row['seed'], row['k'], row['arm'])].append(row)
    metrics = []
    for (cls, seed, k, arm), rows in sorted(grouped.items()):
        cal = [r['score'] for r in rows if r['role'] == 'calibration']
        dev = [r for r in rows if r['role'] == 'development_query']
        expected = selection['classes'][cls]
        assert len(cal) == len(expected['calibration']) == 32
        assert len(dev) == sum(map(len, expected['queries'].values()))
        tau = normal_threshold(cal)
        y = np.array([labels[r['image']] for r in dev])
        s = np.array([r['score'] for r in dev])
        positive = s > tau
        metrics.append(dict(class_name=cls, seed=seed, k=k, arm=arm,
                            image_auroc=float(roc_auc_score(y, s)), image_ap=float(average_precision_score(y, s)),
                            threshold=tau if math.isfinite(tau) else None,
                            threshold_infinite=not math.isfinite(tau),
                            calibration_count=len(cal), development_normal_count=int((y == 0).sum()),
                            development_anomaly_count=int((y == 1).sum()),
                            fpr=float(positive[y == 0].mean()), fnr=float((~positive[y == 1]).mean())))
    traces = []
    for row in selection['samples']:
        if row['role'] != 'development_query' or row['label'] != 'anomaly':
            continue
        cls, path = row['class_name'], row['image']
        token = hashlib.sha256(path.encode()).hexdigest()[:16]
        gt = np.load(run / f'gt_analysis_{token}.npz')['gt_cell_occupancy'].ravel()
        for seed in cfg['config']['reference_seeds']:
            for k in cfg['config']['shots']:
                folder = run / cls / f'seed{seed}' / f'k{k}'
                pair = np.load(folder / 'paired' / f'{token}.npz')
                augmented = np.load(folder / 'A0_rotation' / f'{token}.npz')
                cells = gt > 0
                if not cells.any():
                    traces.append(dict(image=path, seed=seed, k=k, status='GT_OUTSIDE_RETAINED_GEOMETRY'))
                    continue
                strict = pair['strict_distance_reduction']
                rotated = augmented['source_angle_degrees'] != 0
                kept = augmented['query_keep_mask']
                traces.append(dict(image=path, seed=seed, k=k,
                            annotated_cells=int(cells.sum()), masked_out_annotated_cells=int((cells & ~kept).sum()),
                            rotated_match_cells=int((cells & rotated).sum()),
                            strictly_reduced_annotated_cells=int((cells & strict).sum()),
                            reduced_and_rotated_and_kept=int((cells & strict & rotated & kept).sum()),
                            delta_mean_on_annotated_cells=float(pair['delta_no_rotation_minus_augmented'][cells].mean()),
                            note='Diagnostic association only; includes no causal claim or automatic selector'))
    destination = run / 'analysis'
    if destination.exists():
        raise ValueError('Analysis exists; do not overwrite an earlier interpretation')
    save_json(destination / 'image_metrics.json', metrics)
    save_json(destination / 'patch_trace_summary.json', traces)
    save_json(destination / 'interpretation_boundary.json', dict(
              status='DEVELOPMENT_METRICS_ONLY_REQUIRES_REVIEW',
              pixel_metrics='Not implemented in this first image/trace analysis; native and post maps remain available',
              innovation_claim=False, full_confirmation=False,
              stopping_rule='If no-rotation explains benefits, retain the simple baseline; do not auto-implement a method'))


if __name__ == '__main__':
    main()
