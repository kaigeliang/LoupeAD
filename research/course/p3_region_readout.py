"""CPU-only region-readout feasibility candidate, with no encoder or labels.

All windows are stride-one, valid square windows on the supplied native patch
grid. Normal fit maps and calibration scores must come from separate images;
callers must audit those identities. These operators do not establish a real
performance improvement or localization guarantee. Split-conformal control is
marginal and requires a fixed scoring rule and exchangeable normal images.
"""

import math
import operator
from fractions import Fraction

import numpy as np


def _finite_array(values, ndim, name):
    raw = np.asarray(values)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    array = np.asarray(raw, dtype=np.float64)
    if array.ndim != ndim or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite nonempty {ndim}D array")
    return array


def _window_sizes(sizes, shape):
    result = []
    for size in sizes:
        if isinstance(size, (bool, np.bool_)):
            raise ValueError("Window sizes must be positive integers")
        try:
            size = operator.index(size)
        except TypeError as error:
            raise ValueError("Window sizes must be positive integers") from error
        if size < 1 or size > min(shape) or size in result:
            raise ValueError("Unique positive window sizes must fit the entire grid")
        result.append(size)
    if not result:
        raise ValueError("At least one fixed window size is required")
    return tuple(result)


def window_means(amap, size):
    """Return valid window means using a float64 integral image, without padding."""
    array = _finite_array(amap, 2, "Map")
    size, = _window_sizes((size,), array.shape)
    integral = np.pad(array, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    means = (
        integral[size:, size:] - integral[:-size, size:]
        - integral[size:, :-size] + integral[:-size, :-size]
    ) / (size * size)
    if not np.isfinite(means).all():
        raise ValueError("Window accumulation exceeded finite float64 arithmetic")
    return means


def _top_mean(array, count):
    flat = array.reshape(-1)
    return float(np.partition(flat, flat.size - count)[-count:].mean())


def _fit_summary(values, epsilon):
    values = _finite_array(values, 1, "Fit statistics")
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if not math.isfinite(median) or not math.isfinite(mad):
        raise ValueError("Fit summary exceeded finite float64 arithmetic")
    return {
        "median": median,
        "mad": mad,
        "denominator": max(mad, epsilon),
        "floor_triggered": mad < epsilon,
        "count": int(values.size),
    }


def fit_region_readout(normal_maps, sizes=(1, 2, 4), epsilon=1e-6):
    """Fit pooled-window median/MAD and separate unconnected-top-k controls.

Region statistics pool all window means at each size over the normal fit maps.
The unconnected control fits one top-(size**2) mean per normal fit image, using
the same image identities. MAD is unscaled; no Gaussian model is assumed.
The JSON-serializable result freezes grid shape, sizes, and normalization.
"""
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    shape = None
    count = 0
    region_values = {}
    unconnected_values = {}
    for amap in normal_maps:
        array = _finite_array(amap, 2, "Normal fit map")
        if shape is None:
            shape = array.shape
            sizes = _window_sizes(sizes, shape)
            region_values = {size: [] for size in sizes}
            unconnected_values = {size: [] for size in sizes}
        if array.shape != shape:
            raise ValueError("Every normal fit map must have the same grid shape")
        count += 1
        for size in sizes:
            region_values[size].append(window_means(array, size).reshape(-1))
            unconnected_values[size].append(_top_mean(array, size * size))
    if shape is None:
        raise ValueError("At least one independent normal fit map is required")
    return {
        "version": "region_readout_v1",
        "shape": list(shape),
        "sizes": list(sizes),
        "epsilon": epsilon,
        "normal_fit_count": count,
        "region": {
            str(size): _fit_summary(np.concatenate(region_values[size]), epsilon)
            for size in sizes
        },
        "unconnected": {
            str(size): _fit_summary(unconnected_values[size], epsilon)
            for size in sizes
        },
    }


def _query_map(amap, fit):
    array = _finite_array(amap, 2, "Query map")
    if tuple(fit["shape"]) != array.shape:
        raise ValueError("Query grid must match the frozen normal fit grid")
    sizes = _window_sizes(fit["sizes"], array.shape)
    return array, sizes


def _standardize(values, summary):
    median = float(summary["median"])
    denominator = float(summary["denominator"])
    if not math.isfinite(median) or not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("Frozen normalization must have finite center and positive scale")
    result = (values - median) / denominator
    if not np.isfinite(result).all():
        raise ValueError("Standardization exceeded finite float64 arithmetic")
    return result


def region_readout(amap, fit):
    """Return S=max(window Z), L(u)=max(covering window Z), and scale maxima.

For any scalar threshold, S > threshold iff at least one L(u) > threshold.
This is decision consistency, not proof that the region matches a defect.
Negative scores are retained. The input map and fitted state are not modified.
"""
    array, sizes = _query_map(amap, fit)
    localization = np.full(array.shape, -np.inf, dtype=np.float64)
    maxima = {}
    for size in sizes:
        z = _standardize(window_means(array, size), fit["region"][str(size)])
        maxima[str(size)] = float(z.max())
        rows, columns = z.shape
        for row_offset in range(size):
            for column_offset in range(size):
                covered = localization[
                    row_offset:row_offset + rows,
                    column_offset:column_offset + columns,
                ]
                np.maximum(covered, z, out=covered)
    return {
        "score": max(maxima.values()),
        "localization": localization,
        "window_maxima": maxima,
    }


def control_readouts(amap, fit):
    """Raw max, native floor-top-1%, and standardized unconnected top-k.

The top-1% count is max(1, floor(0.01*N)), matching p3_af.top; it is 10
on a 32x32 grid. At each fixed region size s, the unconnected control uses
    the s*s highest map entries regardless of adjacency. The primary control
    shares the region median/MAD to isolate spatial adjacency. A separately
    normalized self-fit control is returned explicitly as an additional arm.
"""
    array, sizes = _query_map(amap, fit)
    unconnected = {
        str(size): float(_standardize(
            _top_mean(array, size * size), fit["region"][str(size)]
        ))
        for size in sizes
    }
    self_fit = {
        str(size): float(_standardize(
            _top_mean(array, size * size), fit["unconnected"][str(size)]
        ))
        for size in sizes
    }
    return {
        "raw_max": float(array.max()),
        "top1_mean": _top_mean(array, max(1, math.floor(0.01 * array.size))),
        "unconnected": max(unconnected.values()),
        "unconnected_by_size": unconnected,
        "unconnected_self_fit": max(self_fit.values()),
        "unconnected_self_fit_by_size": self_fit,
    }


def conformal_threshold(calibration_scores, alpha=0.05):
    """Rank ceil((n+1)*(1-alpha)); strict >, or +inf if rank exceeds n.

The decimal representation of alpha is used for exact rank arithmetic to
avoid floating-point off-by-one errors at integer ranks. Calibration is on
the full per-image maximum, not individual windows. Ties are conservative.
"""
    values = _finite_array(calibration_scores, 1, "Calibration scores")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be finite and strictly between zero and one")
    rank = math.ceil((values.size + 1) * (1 - Fraction(str(alpha))))
    if rank > values.size:
        return math.inf
    return float(np.partition(values, rank - 1)[rank - 1])


def conformal_pvalue(score, calibration_scores):
    """Conservative upper-tail rank p=(1 + number(calibration >= score))/(n+1)."""
    values = _finite_array(calibration_scores, 1, "Calibration scores")
    query = _finite_array(score, 0, "Query score")
    return (1 + int(np.count_nonzero(values >= query))) / (values.size + 1)
