"""Fixed normal-hotspot correction from D036; NumPy only, no query adaptation.

The caller supplies exactly the fifty preassigned normal fit maps. Threshold
calibration remains separate. All arithmetic and returned maps use float64;
neither input maps nor fitted parameter maps are changed in place.
"""

import numpy as np


def fit_hotspot(maps):
    """Fit spatial median/IQR and the shared denominator floor on 50 normals."""
    a = np.asarray(maps, dtype=np.float64)
    if a.ndim != 3 or a.shape[0] != 50 or not a.shape[1] or not a.shape[2]:
        raise ValueError('Exactly 50 nonempty two-dimensional fit maps required')
    if not np.isfinite(a).all():
        raise ValueError('Finite normal fit maps required')

    q25, b, q75 = np.quantile(a, [.25, .5, .75], axis=0, method='linear')
    v = q75 - q25
    shared_floor = float(np.median(v))
    epsilon = 1e-6 * max(1., float(np.abs(a).max()))
    d = np.maximum(v, max(shared_floor, epsilon))
    if not all(np.isfinite(p).all() for p in (b, v, d)) or (d <= 0).any():
        raise ValueError('Spatial fit produced invalid parameters')
    return dict(b=b, v=v, d=d, epsilon=epsilon, shared_floor=shared_floor)


def transform_map(amap, fit):
    """Return the background-only C and standardized H maps without clipping."""
    a = np.asarray(amap, dtype=np.float64)
    try:
        b = np.asarray(fit['b'], dtype=np.float64)
        d = np.asarray(fit['d'], dtype=np.float64)
    except (KeyError, TypeError) as exc:
        raise ValueError('Fitted b and d parameter maps required') from exc
    if a.ndim != 2 or not a.size or a.shape != b.shape or a.shape != d.shape:
        raise ValueError('Query and fitted parameter maps must share a nonempty 2D shape')
    if not all(np.isfinite(p).all() for p in (a, b, d)) or (d <= 0).any():
        raise ValueError('Finite query/parameters and a strictly positive denominator required')

    corrected = a - b
    standardized = corrected / d
    if not np.isfinite(corrected).all() or not np.isfinite(standardized).all():
        raise ValueError('Spatial correction produced nonfinite values')
    return dict(C=corrected, H=standardized)


def local_maxima(amap, fit):
    """Extract max-pixel evidence; scalar standardization is done by the caller."""
    return {arm: float(value.max()) for arm, value in transform_map(amap, fit).items()}
