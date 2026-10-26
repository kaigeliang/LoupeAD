"""CPU-only saved-artifact audit; no model load, GT read, or inference.

Usage: python scripts/research/verify_backbone_artifacts.py --run PATH --model dinov2
The verifier uses sorted means instead of the runner's partition-based readout.
It does not constitute an independent-person scientific review.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(run, model):
    started = time.monotonic()
    base = run / model
    result = base / 'artifact_audit.json'
    assert not result.exists(), 'Do not overwrite an audit'
    receipt = read(base / 'receipt.json')
    manifest = read(run / 'manifest.json')
    assert receipt['status'] == 'INFERENCE_COMPLETE'
    assert receipt['manifest_sha256'] == sha(run / 'manifest.json')
    assert receipt['protocol_sha256'] == manifest['protocol_sha256']
    for rel, expected in receipt['files'].items():
        assert sha(base / rel) == expected, rel
    scores = read(base / 'scores.json')
    by_id = {(r['image'], r['seed'], r['head']): r for r in scores}
    assert len(by_id) == len(scores) == 4860
    max_score_error, max_map_error = 0., 0.
    grid_count, score_count, grouped = 0, 0, {}
    cv2.setNumThreads(1)
    for s in manifest['samples']:
        if s['role'] == 'reference':
            continue
        stem = hashlib.sha256(s['image'].encode()).hexdigest()[:20]
        with np.load(base / s['class_name'] / (stem + '.npz')) as z:
            keep = z['keep']
            grid = 32 if model == 'dinov2' else 28
            assert keep.shape == (grid, grid) and keep.dtype == bool
            for seed in (17, 29, 43):
                raw = z[f'raw_{seed}']
                ref = z[f'reference_{seed}']
                patch = z[f'patch_{seed}']
                assert raw.shape == keep.shape and np.isfinite(raw).all()
                assert raw.min() >= 0 and raw.max() <= 2
                assert ref.shape == patch.shape == keep.shape
                assert ref.min() >= 0 and ref.max() < 4
                assert patch.min() >= 0 and patch.max() < 8 * grid * grid
                for head in ('pca10', 'raw'):
                    r = by_id[(s['image'], seed, head)]
                    assert r['role'] == s['role'] and r['class_name'] == s['class_name']
                    native = raw.astype(np.float64).copy()
                    if head == 'pca10':
                        native[~keep] = 0
                    ordered = np.sort(native.ravel())
                    score = float(ordered[-max(1, int(len(ordered) * .01)):].mean())
                    amap = gaussian_filter(cv2.resize(native, (448, 448), interpolation=cv2.INTER_LINEAR), 4).astype(np.float32)
                    max_score_error = max(max_score_error, abs(score - r['score']))
                    max_map_error = max(max_map_error, abs(float(amap.max()) - r['map_max']))
                    assert abs(float(keep.mean()) - r['kept_fraction']) < 1e-12
                    if s['role'] == 'calibration':
                        grouped.setdefault((s['class_name'], seed, head), []).append((score, float(amap.max())))
                    score_count += 1
        grid_count += 1
    assert grid_count == 810 and score_count == 4860 and len(grouped) == 18
    assert max_score_error < 1e-12 and max_map_error == 0
    thresholds = []
    for (cls, seed, head), values in grouped.items():
        a = np.asarray(values)
        assert a.shape == (100, 2)
        t = np.sort(a, axis=0)[95]
        exceed = (a > t).sum(0)
        assert (exceed <= 4).all()
        thresholds.append(dict(class_name=cls, seed=seed, head=head, image_threshold=float(t[0]),
                               mapmax_threshold=float(t[1]), calibration_exceedances=exceed.tolist()))
    audit = dict(status='PASS_SAME_AGENT_CPU_ARTIFACT_AUDIT', model=model, prediction_files=len(receipt['files']),
                 grid_files=grid_count, score_map_pairs=score_count, normal_threshold_groups=len(grouped),
                 max_score_abs_error=max_score_error, max_map_max_abs_error=max_map_error,
                 receipt_sha256=sha(base / 'receipt.json'), verifier_sha256=sha(Path(__file__)),
                 wall_seconds=time.monotonic() - started, thresholds=thresholds, new_gpu_forwards=0,
                 gt_masks_read=0, independent_person_review=False)
    result.write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in audit.items() if k != 'thresholds'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--model', choices=('dinov2', 'dinov3'), required=True)
    args = parser.parse_args()
    verify(args.run, args.model)
