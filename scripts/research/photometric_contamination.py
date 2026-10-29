"""CPU affine photometric correction with explicit fit/apply separation.

The fitted *forward* model is ``query = gain * reference + offset``.
Correction inverts that model: ``(query - offset) / gain``.  Pixel values
are never clipped, and every numerical operation uses float64.  This module
does not load images, train a model, use defect masks, or run an experiment.

``fit_affine`` accepts arrays of shape (..., C), treating all leading axes as
observations.  ``correct`` requires (H, W, C) images.  Its ``block_ols`` mode
fits outside each fixed grid tile and applies that fit only inside that tile.
The grid uses ``np.linspace(0, size, grid + 1, dtype=int)`` boundaries, including
for dimensions not divisible by ``grid``.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


GAIN_MIN = 0.5
GAIN_MAX = 2.0
VARIANCE_FLOOR = 1e-10
MAD_NORMALIZER = 0.67449
HUBER_SCALE_FLOOR = 0.005
HUBER_MULTIPLIER = 1.345
GLOBAL_METHODS = frozenset({"identity", "ols", "huber", "trimmed10"})


class AffineParameters(NamedTuple):
    """Forward parameters; shape (C,), or (grid, grid, C) for block_ols."""

    gain: np.ndarray
    offset: np.ndarray


def _validate_pair(reference: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.iscomplexobj(reference) or np.iscomplexobj(query):
        raise ValueError("reference and query must be real-valued")
    reference = np.asarray(reference, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    if reference.shape != query.shape:
        raise ValueError("reference and query must have identical shapes")
    if reference.ndim < 2 or reference.size == 0:
        raise ValueError("expected nonempty arrays of shape (..., C)")
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(query)):
        raise ValueError("reference and query must contain only finite values")
    return reference, query


def _weighted_ols(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Constrained weighted affine fit for one channel.

    After clipping the slope, recompute the intercept to minimize the current
    weighted squared error at that slope.  Degenerate fits use gain=1 and the
    weighted mean of (query-reference), including during robust iterations.
    """
    weights = weights / np.sum(weights)
    mean_x = float(np.dot(weights, x))
    mean_y = float(np.dot(weights, y))
    centered_x = x - mean_x
    variance = float(np.dot(weights, centered_x * centered_x))
    if variance < VARIANCE_FLOOR:
        return 1.0, float(np.dot(weights, y - x))
    covariance = float(np.dot(weights, centered_x * (y - mean_y)))
    gain = float(np.clip(covariance / variance, GAIN_MIN, GAIN_MAX))
    return gain, mean_y - gain * mean_x


def fit_affine(
    reference: np.ndarray,
    query: np.ndarray,
    method: str = "ols",
    *,
    max_iter: int = 50,
    tol: float = 1e-9,
) -> AffineParameters:
    """Fit independent per-channel forward affine parameters.

    Supported methods are identity, ols, huber and trimmed10.  All pixels
    enter the global fit; robust methods assign per-channel weights/subsets.
    Huber starts at OLS and uses IRLS with cutoff
    ``1.345 * max(median(abs(residual-median(residual)))/0.67449, 0.005)``.
    Trimmed fitting also starts at OLS and retains max(1, floor(0.9*N))
    smallest absolute residuals per channel, with stable tie-breaking by the
    original flattened pixel index.  Robust methods stop when the largest
    absolute gain/intercept change is <= tol or max_iter updates are reached.
    No convergence claim is made merely because the iteration limit is hit.

    Low (weighted) reference variance < 1e-10 yields gain=1 and mean residual
    offset.  Every non-identity slope is clipped to [0.5, 2.0].  Use ``correct``
    for block_ols: the fit function deliberately has no mask argument.
    """
    if method not in GLOBAL_METHODS:
        raise ValueError(f"fit_affine method must be one of {sorted(GLOBAL_METHODS)}")
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not np.isscalar(tol) or not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be a finite nonnegative scalar")
    reference, query = _validate_pair(reference, query)
    channels = reference.shape[-1]
    x = reference.reshape(-1, channels)
    y = query.reshape(-1, channels)
    gain = np.ones(channels, dtype=np.float64)
    offset = np.zeros(channels, dtype=np.float64)
    if method == "identity":
        return AffineParameters(gain, offset)

    n = x.shape[0]
    uniform = np.ones(n, dtype=np.float64)
    retained = max(1, int(np.floor(0.9 * n)))
    for channel in range(channels):
        xc, yc = x[:, channel], y[:, channel]
        gc, oc = _weighted_ols(xc, yc, uniform)
        if method != "ols":
            for _ in range(max_iter):
                residual = yc - (gc * xc + oc)
                if method == "huber":
                    mad = float(np.median(np.abs(residual - np.median(residual))))
                    cutoff = HUBER_MULTIPLIER * max(mad / MAD_NORMALIZER, HUBER_SCALE_FLOOR)
                    weights = np.ones(n, dtype=np.float64)
                    outside = np.abs(residual) > cutoff
                    weights[outside] = cutoff / np.abs(residual[outside])
                else:
                    selected = np.argsort(np.abs(residual), kind="stable")[:retained]
                    weights = np.zeros(n, dtype=np.float64)
                    weights[selected] = 1.0
                new_gain, new_offset = _weighted_ols(xc, yc, weights)
                change = max(abs(new_gain - gc), abs(new_offset - oc))
                gc, oc = new_gain, new_offset
                if change <= tol:
                    break
        gain[channel], offset[channel] = gc, oc
    return AffineParameters(gain, offset)


def correct(
    reference: np.ndarray,
    query: np.ndarray,
    method: str = "ols",
    grid: int = 4,
) -> tuple[np.ndarray, AffineParameters]:
    """Return (corrected_image, forward_parameters), without clipping pixels.

    Global methods return parameter arrays of shape (C,).  block_ols returns
    arrays of shape (grid, grid, C): entry [row, col] was fit using *only* the
    other tiles and was applied only to that held-out tile.  This separation
    concerns fitting raw photometric pixels, not neural feature receptive
    fields or a guarantee of anomaly-detection performance.
    """
    reference, query = _validate_pair(reference, query)
    if reference.ndim != 3:
        raise ValueError("correct requires images of shape (H, W, C)")
    if method != "block_ols":
        parameters = fit_affine(reference, query, method)
        corrected = (query - parameters.offset) / parameters.gain
        return corrected, parameters

    height, width, channels = reference.shape
    if (
        isinstance(grid, (bool, np.bool_))
        or not isinstance(grid, (int, np.integer))
        or grid < 2
        or grid > min(height, width)
    ):
        raise ValueError("block_ols grid must be an integer in [2, min(H, W)]")
    rows = np.linspace(0, height, grid + 1, dtype=int)
    columns = np.linspace(0, width, grid + 1, dtype=int)
    gain = np.empty((grid, grid, channels), dtype=np.float64)
    offset = np.empty_like(gain)
    corrected = np.empty_like(query, dtype=np.float64)
    for row in range(grid):
        for column in range(grid):
            region = np.s_[rows[row]:rows[row + 1], columns[column]:columns[column + 1]]
            fit_pixels = np.ones((height, width), dtype=bool)
            fit_pixels[region] = False
            fitted = fit_affine(reference[fit_pixels], query[fit_pixels], "ols")
            gain[row, column], offset[row, column] = fitted
            corrected[region] = (query[region] - fitted.offset) / fitted.gain
    return corrected, AffineParameters(gain, offset)
