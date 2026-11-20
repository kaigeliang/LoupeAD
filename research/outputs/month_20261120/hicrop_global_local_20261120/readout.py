"""Combine independent normal-reference measurements on a shared image canvas."""
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "p3_native_crop6_v1_20261023"))
import pilot_core as core


def project(grids, boxes):
    field = np.zeros((448, 448), dtype=np.float32)
    coverage = np.zeros_like(field)
    for grid, (x0, y0, x1, y1) in zip(grids, boxes, strict=True):
        field[y0:y1, x0:x1] += cv2.resize(grid, (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
        coverage[y0:y1, x0:x1] += 1
    assert coverage.min() >= 1
    return field / coverage


def combine(early, late, wh, keep, global_map, global_score):
    if early.shape != (4, 32, 32) or late.shape != early.shape or global_map.shape != (448, 448):
        raise ValueError("Unexpected branch geometry")
    roi = cv2.resize(keep.astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
    assert np.all((roi == 0) | (roi == 1))
    boxes = core.canvas_boxes(*wh)
    earlier = project(early, boxes)
    local = gaussian_filter(project((early + late) * .5, boxes), 4)
    local_score = core.top(gaussian_filter(earlier * (.5 + .5 * roi.astype(np.float32)), 4))
    old_score = core.top(gaussian_filter(earlier * roi, 4))
    if not (global_score >= 0 and np.isfinite(global_score) and
            np.isfinite(global_map).all() and global_map.min() >= 0):
        raise ValueError("Invalid whole-image evidence")
    heat = np.cbrt((local * local) * global_map)
    scores = (float(np.sqrt(local_score * global_score)), local_score, old_score,
              float(global_score), core.top(heat))
    assert np.isfinite(heat).all() and np.isfinite(scores).all()
    return heat, scores
