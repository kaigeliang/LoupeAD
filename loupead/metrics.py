"""Exact image ranking, calibrated alarm rates, and pixel AUROC and AP."""
from __future__ import annotations

import numpy as np


def compute_image_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    cal_normal_scores: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact tie-aware image-level anomaly detection metrics.

    - `image_auroc`: Exact Mann-Whitney U AUROC (%)
    - `matched_recall`: Recall (%) at FP <= floor(N_neg / 20) (~5% FPR budget)
    - `image_ap`: Average precision (%) using each distinct score as a threshold,
      equivalent to 100 times scikit-learn's `average_precision_score`.
    - `image_f1_max`: Maximum F1 score (%)
    - `q95_fpr`, `q95_recall`: Optional alarm FPR & Recall (%) at 95th percentile
      of `cal_normal_scores` (20 reserved normal images).
    """
    y = np.asarray(y_true, dtype=bool).ravel()
    sc = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != sc.shape:
        raise ValueError(f"Shape mismatch: y_true {y.shape} vs scores {sc.shape}")
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("y_true must contain both normal (False) and anomalous (True) samples")

    sc_pos = sc[y]
    sc_neg = sc[~y]
    diff = sc_pos[:, None] - sc_neg[None, :]
    auroc = float(((diff > 0) + 0.5 * (diff == 0)).mean())

    order = np.argsort(-sc, kind="mergesort")
    y_ord = y[order]
    sc_ord = sc[order]
    # Include all tied scores together before taking each precision-recall step.
    distinct = np.r_[np.where(np.diff(sc_ord) != 0)[0], len(sc_ord) - 1]
    tps = np.cumsum(y_ord)[distinct].astype(np.float64)
    fps = np.cumsum(~y_ord)[distinct].astype(np.float64)

    fp_budget = n_neg // 20
    if fp_budget == 0:
        matched_rec = float((sc_pos > np.max(sc_neg)).mean())
    else:
        valid = np.where(fps <= fp_budget)[0]
        matched_rec = float(tps[valid[-1]] / n_pos) if len(valid) > 0 else 0.0

    prec = tps / np.maximum(tps + fps, 1.0)
    rec = tps / n_pos
    drec = np.diff(np.r_[0.0, rec])
    ap = float(np.sum(prec * drec))
    f1 = np.divide(2.0 * prec * rec, prec + rec, out=np.zeros_like(rec), where=(prec + rec) > 0)
    f1_max = float(np.max(f1))

    result = {
        "image_auroc": auroc * 100.0,
        "matched_recall": matched_rec * 100.0,
        "image_ap": ap * 100.0,
        "image_f1_max": f1_max * 100.0,
    }
    if cal_normal_scores is not None:
        thr = float(np.quantile(np.asarray(cal_normal_scores, dtype=np.float64), 0.95))
        result["q95_fpr"] = float((sc_neg > thr).mean()) * 100.0
        result["q95_recall"] = float((sc_pos > thr).mean()) * 100.0
    return result


def compute_pixel_ap(masks_true: np.ndarray, maps_pred: np.ndarray) -> float:
    """Compute exact global Pixel Average Precision (%) across flattened pixel maps."""
    return compute_pixel_metrics(masks_true, maps_pred)["pixel_ap"]


def compute_pixel_metrics(masks_true: np.ndarray, maps_pred: np.ndarray) -> dict[str, float]:
    """Compute tie-aware Pixel AP and Pixel AUROC within one category."""
    y = np.asarray(masks_true, dtype=bool).ravel()
    scores = np.asarray(maps_pred).ravel()
    if y.shape != scores.shape:
        raise ValueError(f"Shape mismatch: masks_true {y.shape} vs maps_pred {scores.shape}")
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0:
        raise ValueError("masks_true must contain at least one anomalous pixel")
    if not np.isfinite(scores).all():
        raise ValueError("maps_pred must contain only finite scores")

    # Only positive score levels increase recall. Locate those thresholds in
    # the sorted population and assign ties their average contribution to AUROC.
    sorted_scores = np.sort(scores)
    levels, counts = np.unique(scores[y], return_counts=True)
    left = np.searchsorted(sorted_scores, levels, side="left")
    right = np.searchsorted(sorted_scores, levels, side="right")
    tp = np.cumsum(counts[::-1])[::-1]
    ap = float(np.dot(tp / (len(y) - left), counts) / n_pos)
    n_less = left - (n_pos - tp)
    n_equal = right - left - counts
    auroc = float(np.dot(n_less + 0.5 * n_equal, counts) / (n_pos * n_neg)) if n_neg else 1.0
    return {"pixel_ap": ap * 100.0, "pixel_auroc": auroc * 100.0}


def bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 20261121,
) -> tuple[float, float, float]:
    """Return (mean, ci_low_95, ci_high_95) via category-level bootstrap."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)
