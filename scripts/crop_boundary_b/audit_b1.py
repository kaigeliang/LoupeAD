#!/usr/bin/env python3
"""Independent CPU checks of B1 compact outputs: sklearn ranks + raw legacy CSV counts."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rows(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))


def run(output):
    start = time.time()
    receipt = json.loads((output / 'receipt.json').read_text())
    checks = 0
    for name, expected in receipt['outputs'].items():
        assert digest(output / name) == expected, name
        checks += 1
    detail = receipt['external_artifacts']['predictions']
    p = Path(detail['path'])
    if not p.is_absolute():
        p = ROOT / p
    assert digest(p) == detail['sha256']
    predictions = rows(p)
    image_metrics = rows(output / 'image_metrics.csv')
    original = rows(ROOT / 'research/outputs/p3_crop_boundary_v1/evidence/crop6_boundary_foreground_v1/map_results/capsules_predictions.csv')
    actual = {tuple(r[k] for k in ('seed', 'condition', 'image', 'arm')): r for r in original}
    assert len(predictions) == 9600 and len(image_metrics) == 60
    worst = 0.
    for cell in image_metrics:
        rr = [r for r in predictions if all(r[k] == cell[k] for k in ('seed', 'condition', 'arm'))]
        y = np.array([int(r['label']) for r in rr])
        score = np.array([float(r['score']) for r in rr])
        binary = score > float(cell['threshold'])
        independent = dict(auroc=roc_auc_score(y, score), ap=average_precision_score(y, score),
                           TP=int(binary[y == 1].sum()), FP=int(binary[y == 0].sum()),
                           FN=int((~binary[y == 1]).sum()), TN=int((~binary[y == 0]).sum()),
                           recall=float(binary[y == 1].mean()), fpr=float(binary[y == 0].mean()))
        for key, value in independent.items():
            error = abs(float(cell[key]) - value)
            assert error < 1e-12, (cell, key, error)
            worst = max(error, worst)
            checks += 1
    for cell in rows(output / 'localization_counts.csv'):
        if cell['arm'] == 'LoFusion':
            assert cell['verification'] == 'BLOCKED'
            checks += 1
            continue
        rr = [r for r in predictions if all(r[k] == cell[k] for k in ('seed', 'condition', 'arm'))]
        map_arm = 'HiFusion' if cell['arm'] == 'BoundaryDetect_HiMap' else cell['arm']
        gt = tp = agt = atp = edge_n = hit_n = 0
        for r in rr:
            src = actual[r['seed'], r['condition'], r['image'], map_arm]
            emitted = cell['view'] == 'independent' or float(r['score']) > float(r['threshold'])
            gt += int(src['edge_GT_pixels'])
            agt += int(src['all_GT_pixels'])
            edge_n += int(int(src['edge_GT_pixels']) > 0)
            if emitted:
                tp += int(src['edge_TP_pixels'])
                atp += int(src['all_TP_pixels'])
                hit_n += int(int(src['edge_TP_pixels']) > 0)
        independent = dict(edge_images=edge_n, edge_GT_pixels=gt, edge_TP_pixels=tp, all_GT_pixels=agt,
                           all_TP_pixels=atp, edge_pixel_recall=tp / gt, edge_any_hit=hit_n / edge_n,
                           all_pixel_recall=atp / agt)
        for key, value in independent.items():
            error = abs(float(cell[key]) - value)
            assert error < 1e-12, (cell, key, error)
            worst = max(error, worst)
            checks += 1
    assert receipt['full_pixel_verification'] == 'BLOCKED'
    assert not (output / 'pixel_metrics.csv').exists()
    checks += 2
    return dict(evidence_id='CBB-B1-AUDIT-001', type='OUR_EXPERIMENT', verification='VERIFIED', status='PASS',
                checks=checks, max_abs_error=worst, seconds=time.time() - start,
                scope='60 image cells: sklearn exact rank/decision metrics; 96 localization-count cells recomputed directly from legacy CSV;24 Lo cells correctly blocked. No full pixel audit.',
                receipt_sha256=digest(output / 'receipt.json'), source_sha256=digest(__file__),
                source_inputs_sha256={str(p): digest(p), 'legacy_capsules_predictions.csv': digest(ROOT / 'research/outputs/p3_crop_boundary_v1/evidence/crop6_boundary_foreground_v1/map_results/capsules_predictions.csv')})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    assert not args.out.exists(), 'Audit destination exists'
    result = run(args.results)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))
