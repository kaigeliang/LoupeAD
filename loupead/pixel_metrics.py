"""Streaming pixel metrics for the published benchmark histograms."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label


class PixelHistogram:
    """Accumulate pixel and 8-connected region counts in a common score range."""

    def __init__(self, bins: int, upper: float):
        self.bins = bins
        self.upper = upper
        self.counts = np.zeros((3, bins), dtype=np.float64)
        self.regions = 0

    def add(self, heat: np.ndarray, gt: np.ndarray, weights: np.ndarray, regions: int) -> None:
        if heat.shape != gt.shape or not np.isfinite(heat).all():
            raise ValueError("Expected a finite anomaly map matching the ground truth")
        indices = np.clip((heat.astype(np.float64) * ((self.bins - 1) / self.upper)).astype(np.int32),
                          0, self.bins - 1)
        positive = indices[gt]
        self.counts[0] += np.bincount(positive, minlength=self.bins)
        self.counts[1] += np.bincount(indices[~gt], minlength=self.bins)
        self.counts[2] += np.bincount(positive, weights=weights, minlength=self.bins)
        self.regions += regions

    def metrics(self) -> dict[str, float]:
        if not self.regions or not self.counts[1].any():
            raise ValueError("Pixel evaluation requires normal pixels and anomaly regions")
        return summarize_pixel_histogram(self.counts, self.regions)


def summarize_pixel_histogram(histogram: np.ndarray, total_regions: int) -> dict[str, float]:
    """Integrate the category ROC, precision-recall and region-overlap curves."""
    positive, negative, mass = histogram[:, np.any(histogram[:2], axis=0)][:, ::-1]
    tp, fp = np.cumsum(positive), np.cumsum(negative)
    fpr = np.r_[0.0, fp / fp[-1]]
    tpr = np.r_[0.0, tp / tp[-1]]
    pixel_auroc = float(50 * np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1])))
    pixel_ap = float(100 * np.sum((positive / tp[-1]) * tp / (tp + fp)))
    pro = np.r_[0.0, np.cumsum(mass) / total_regions]
    dx = np.diff(fpr)
    keep = (dx > 0) & (fpr[:-1] < .30)
    width = np.minimum(fpr[1:][keep], .30) - fpr[:-1][keep]
    start = pro[:-1][keep]
    end = start + np.diff(pro)[keep] * width / dx[keep]
    aupro_030 = float(50 * np.sum(width * (start + end)) / .30)
    return {"pixel_auroc": pixel_auroc, "pixel_ap": pixel_ap, "aupro_030": aupro_030}


def mask_regions(mask_path: Path | np.ndarray | None) -> tuple[np.ndarray, np.ndarray, int]:
    """Assign equal weight to each 8-connected defect region in a path or resized mask."""
    if mask_path is None:
        gt = np.zeros((448, 448), dtype=bool)
    elif isinstance(mask_path, np.ndarray):
        gt = np.asarray(mask_path, dtype=bool)
    else:
        with Image.open(mask_path) as im:
            gt = np.asarray(im.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
    regions, n_regions = label(gt, structure=np.ones((3, 3), dtype=np.uint8))
    region_ids = regions[gt]
    area = np.bincount(region_ids, minlength=n_regions + 1)
    return gt, 1.0 / area[region_ids], n_regions
