"""Fixed offline controls, not an adaptive plugin or PR-Net reproduction."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, laplace

ARMS = ('official', 'no_smoothing', 'gaussian_sigma2', 'fixed_half_mix',
        'local_max3', 'bilateral', 'laplacian_fixed')


@dataclass(frozen=True)
class NormalScale:
    model: str
    class_name: str
    scale: float
    sample_ids: tuple


def fit_normal_scale(records):
    """Equal image weighting: median of per-image MAD, no GT/query fitting."""
    records = list(records)
    if not records or any(r.role != 'calibration_fit' for r in records):
        raise ValueError('Only calibration_fit records may fit normal statistics')
    keys = {(r.model, r.class_name) for r in records}
    ids = [r.sample_id for r in records]
    if len(keys) != 1 or len(set(ids)) != len(ids):
        raise ValueError('Normal fitting requires unique IDs and one model/class')
    scales = []
    for r in records:
        r.validate()
        u = r.maps['prepost'].astype(float)
        scales.append(float(np.median(np.abs(u-np.median(u)))))
    model, class_name = next(iter(keys))
    return NormalScale(model, class_name, max(float(np.median(scales)), 1e-8), tuple(sorted(ids)))


def apply_baselines(record, normal_scale):
    record.validate()
    if (record.model, record.class_name) != (normal_scale.model, normal_scale.class_name):
        raise ValueError('Normal statistics model/class mismatch')
    if record.role != 'calibration_fit' and record.sample_id in normal_scale.sample_ids:
        raise ValueError('Fit/query or fit/threshold overlap')
    u = record.maps['prepost'].astype(np.float64)
    v = record.maps['post'].astype(np.float64)
    # Bilateral range unit is one normal MAD; spatial sigma=2 output pixels,
    # finite 9x9 window. No per-query minmax scaling or label-selected parameters.
    center = float(np.median(u))
    normalized = ((u-center)/normal_scale.scale).astype(np.float32)
    bilateral = cv2.bilateralFilter(normalized, 9, 1., 2., borderType=cv2.BORDER_REFLECT_101)
    maps = dict(official=v.copy(), no_smoothing=u.copy(),
                gaussian_sigma2=gaussian_filter(u, 2., mode='reflect', truncate=4.),
                fixed_half_mix=.5*u+.5*v,
                local_max3=maximum_filter(u, size=3, mode='reflect'),
                bilateral=bilateral.astype(float)*normal_scale.scale+center,
                # Classical unsharp/Laplacian control. Coefficient .25 is fixed;
                # no clipping/normalization, and NOT an exact PR-Net EAR replica.
                laplacian_fixed=u-.25*laplace(u, mode='reflect'))
    if not all(np.isfinite(a).all() for a in maps.values()):
        raise ValueError('Nonfinite baseline output')
    return dict(maps=maps, official_image_score=float(record.official_image_score),
                auxiliary_image_scores={k: dict(map_max=float(a.max()),
                    map_top1_percent=float(np.sort(a.ravel())[-max(1, int(a.size*.01)):].mean()))
                    for k,a in maps.items()},
                parameters=dict(gaussian_sigma2=2., half_mix=.5, local_max_size=3,
                    bilateral_window=9, bilateral_sigma_space=2., bilateral_sigma_color_normal_mad=1.,
                    laplacian_gain=.25, gaussian_boundary='reflect', bilateral_boundary='REFLECT_101'),
                normal_fit_ids=list(normal_scale.sample_ids), normal_scale=normal_scale.scale)
