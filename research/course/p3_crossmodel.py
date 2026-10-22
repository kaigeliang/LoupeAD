"""Frozen D039 scalar fusion; no labels, maps, model calls or parameter search."""
import numpy as np

from research.course.p3_readout import fit_scale, scores as original_scores

AC = 'ac_common448'
CONFIGS = tuple(f'ad_common448_k4_s{seed}' for seed in (17, 29, 43))
SPLITS = ('primary', *(f'{i:02d}' for i in range(16)))
EXPERT_ARMS = ('B1', 'B2', 'B3', 'B4', 'P')
FUSION_ARMS = ('E_mean', 'E_max', 'E_soft')
ARMS = tuple(f'{expert}_{arm}' for expert in ('AC', 'AD') for arm in EXPERT_ARMS) + FUSION_ARMS


class DegenerateNormalScale(ValueError):
    """D039 stops instead of replacing an uninformative IQR with epsilon."""

    def __init__(self, details):
        self.details = details
        super().__init__('DEGENERATE_NORMAL_SCALE: ' + repr(details))


def fit_alignment(values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (50,) or not np.isfinite(values).all():
        raise ValueError('Exactly 50 finite normal-fit P scores required')
    q25, median, q75 = np.quantile(values, [.25, .5, .75], method='linear')
    iqr = float(q75 - q25)
    floor = 1e-6 * max(1., float(np.abs(values).max()))
    result = dict(median=float(median), iqr=iqr, scale=iqr, floor=floor,
                  floor_triggered=bool(iqr <= floor))
    if not np.isfinite(iqr) or iqr <= floor:
        raise DegenerateNormalScale(result)
    return result


def align(values, fit):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all() or not np.isfinite(fit['scale']) or fit['scale'] <= fit['floor']:
        raise ValueError('Finite inputs and a nondegenerate fitted scalar IQR required')
    return (values - fit['median']) / fit['scale']


def fuse(u_ac, u_ad):
    u_ac, u_ad = [np.asarray(value, dtype=np.float64) for value in (u_ac, u_ad)]
    if u_ac.shape != u_ad.shape or not np.isfinite(u_ac).all() or not np.isfinite(u_ad).all():
        raise ValueError('Matching finite expert arrays required')
    result = dict(E_mean=(u_ac + u_ad) / 2., E_max=np.maximum(u_ac, u_ad),
                  E_soft=np.logaddexp(u_ac, u_ad) - np.log(2.))
    if not all(np.isfinite(value).all() for value in result.values()):
        raise ValueError('Nonfinite fusion output')
    return result


def score_expert(global_score, local_max, top1, fit_indices):
    """Fit on exactly the supplied 50 normal-fit indices, then score all rows."""
    values = [np.asarray(value, dtype=np.float64) for value in (global_score, local_max, top1)]
    if any(value.ndim != 1 for value in values) or not (values[0].shape == values[1].shape == values[2].shape):
        raise ValueError('Matching one-dimensional expert features required')
    if not all(np.isfinite(value).all() for value in values):
        raise ValueError('Finite expert features required')
    indices = np.asarray(fit_indices)
    if (indices.shape != (50,) or not np.issubdtype(indices.dtype, np.integer)
            or len(set(indices.tolist())) != 50 or (indices < 0).any()
            or (indices >= len(values[0])).any()):
        raise ValueError('Exactly 50 distinct valid normal-fit indices required')
    fit = {'global': fit_scale(values[0][indices]), 'local': fit_scale(values[1][indices])}
    original, _, _ = original_scores(*values, fit)
    base = {arm: original[arm] for arm in EXPERT_ARMS}
    alignment = fit_alignment(base['P'][indices])
    return base, {'fit': fit, 'alignment': alignment}, align(base['P'], alignment)
