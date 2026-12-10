"""Spatial concentration and image scoring for LoupeAD.

Given a coarse four-window early-layer distance grid C (56x56), define the
parameter-free multi-scale spatial concentration index:

    g(C) = 1 - TopMean_125(C) / TopMean_4(C)  in [0, 1].

Full LoupeAD uses the paper's nested geometric mean (Eq. 3):

    s = sqrt(b_10 * (f_fine^g * sqrt(b_10 * b_12)^(1 - g)))

For the legacy scale-semantic routing ablations, the generalized form is:

    s_route = b_early * (f_fine / b_early)^(gamma_f * h(g(C); tau))
                      * (b_late / b_early)^(gamma_l * (1 - g(C)))

where:
  - b_early = TopMean_31(C_early)  (third-to-last layer, 4 coarse windows)
  - b_late  = TopMean_31(C_late)   (final layer, 4 coarse windows; 0 extra pass)
  - f_fine  = TopMean_10(F_early)  (40% fine crop centered on coarse peak)
  - h(g; tau) = clip((g - tau) / (1 - tau), 0, 1)  (continuous hinge gate)

At gamma_f=0.50, gamma_l=0.25 and tau=0.0 the exponents of b_early,
f_fine and b_late are (3 - g)/4, g/2 and (1 - g)/4 in both forms.
"""
from __future__ import annotations

import numpy as np

_MIN_SCORE = 1e-12

# Paper operating points and legacy ablations.
OPERATING_MODES: dict[str, dict[str, float | bool]] = {
    "direct": {"gamma_f": 0.0, "gamma_l": 0.0, "tau": 0.0, "fixed_fine": False},
    "fixed_0.25": {"gamma_f": 0.25, "gamma_l": 0.0, "tau": 0.0, "fixed_fine": True},
    "conc_zoom": {"gamma_f": 0.50, "gamma_l": 0.0, "tau": 0.0, "fixed_fine": False},
    "hicrop_route": {"gamma_f": 0.50, "gamma_l": 0.25, "tau": 0.0, "fixed_fine": False},
    "hicrop_route_l015": {"gamma_f": 0.50, "gamma_l": 0.15, "tau": 0.0, "fixed_fine": False},
    "hicrop_route_hinge": {"gamma_f": 0.50, "gamma_l": 0.25, "tau": 0.30, "fixed_fine": False},
}
OPERATING_MODES["foveated"] = OPERATING_MODES["hicrop_route"].copy()
OPERATING_MODES["fast"] = OPERATING_MODES["direct"].copy()


def top_mean(grid: np.ndarray, k: int) -> float:
    """Mean of the k largest entries of grid."""
    flat = np.asarray(grid, dtype=np.float64).ravel()
    if k <= 0 or k > flat.size:
        raise ValueError(f"k={k} out of range for grid of size {flat.size}")
    return float(np.partition(flat, -k)[-k:].mean(dtype=np.float64))


def concentration_index(
    coarse_grid: np.ndarray,
    k_peak: int = 4,
    k_wide: int = 125,
) -> float:
    """Compute g(C) = 1 - TopMean_wide(C) / TopMean_peak(C) in [0, 1]."""
    peak = top_mean(coarse_grid, k_peak)
    wide = top_mean(coarse_grid, k_wide)
    if peak <= 1e-12:
        return 0.0
    return float(np.clip(1.0 - wide / peak, 0.0, 1.0))


def adaptive_zoom_weight(
    g: float | np.ndarray,
    gamma_max: float = 0.50,
    tau: float = 0.0,
) -> float | np.ndarray:
    """Compute continuous (optionally hinged) fine-crop exponent gamma_fine(C)."""
    if not (0.0 <= tau < 1.0):
        raise ValueError(f"tau must be in [0, 1), got {tau}")
    g_arr = np.asarray(g, dtype=np.float64)
    if tau > 0.0:
        eff = np.clip((g_arr - tau) / (1.0 - tau), 0.0, 1.0)
    else:
        eff = np.clip(g_arr, 0.0, 1.0)
    out = gamma_max * eff
    return float(out) if np.ndim(g) == 0 else out


def should_zoom(coarse_grid: np.ndarray, tau: float = 0.30) -> tuple[bool, float]:
    """Pre-zoom decision: returns (trigger_fine_crop, concentration_g)."""
    g = concentration_index(coarse_grid)
    return (g > tau), g


def foveated_nested_score(
    b_10: float | np.ndarray,
    f_fine: float | np.ndarray,
    b_12: float | np.ndarray,
    g: float | np.ndarray,
) -> float | np.ndarray:
    """Compute Eq. (3), using the same numerical score floor as legacy routing."""
    early = np.maximum(np.asarray(b_10, dtype=np.float64), _MIN_SCORE)
    fine = np.maximum(np.asarray(f_fine, dtype=np.float64), _MIN_SCORE)
    late = np.maximum(np.asarray(b_12, dtype=np.float64), _MIN_SCORE)
    weight = np.clip(np.asarray(g, dtype=np.float64), 0.0, 1.0)
    b_bar = np.sqrt(early * late)
    score = np.sqrt(early * (fine**weight * b_bar**(1.0 - weight)))
    return float(score) if np.ndim(score) == 0 else score


def fuse_scores(
    coarse_score: float | np.ndarray,
    fine_score: float | np.ndarray,
    gamma: float | np.ndarray,
) -> float | np.ndarray:
    """Scale-adaptive geometric fusion s = b^(1 - gamma) * f^gamma."""
    b = np.maximum(np.asarray(coarse_score, dtype=np.float64), _MIN_SCORE)
    f = np.maximum(np.asarray(fine_score, dtype=np.float64), _MIN_SCORE)
    gam = np.asarray(gamma, dtype=np.float64)
    out = b * np.exp(gam * np.log(f / b))
    if np.ndim(coarse_score) == 0 and np.ndim(fine_score) == 0 and np.ndim(gamma) == 0:
        return float(out)
    return out


def route_scale_semantic(
    b_early: float | np.ndarray,
    f_fine: float | np.ndarray,
    b_late: float | np.ndarray,
    g: float | np.ndarray,
    gamma_f: float = 0.50,
    gamma_l: float = 0.25,
    tau: float = 0.0,
) -> float | np.ndarray:
    """Symmetric training-free Scale-Semantic Routing.

    Routes concentrated local peaks (high g) to the fine-scale crop and
    diffuse/global responses (low g) to the same-backbone final layer.
    When tau > 0 and g <= tau, gamma_f * h(g; tau) == 0 so f_fine is unused.
    """
    be = np.maximum(np.asarray(b_early, dtype=np.float64), _MIN_SCORE)
    ff = np.maximum(np.asarray(f_fine, dtype=np.float64), _MIN_SCORE)
    bl = np.maximum(np.asarray(b_late, dtype=np.float64), _MIN_SCORE)
    g_arr = np.clip(np.asarray(g, dtype=np.float64), 0.0, 1.0)
    gf = np.asarray(adaptive_zoom_weight(g_arr, gamma_max=gamma_f, tau=tau), dtype=np.float64)
    gl = gamma_l * (1.0 - g_arr)
    out = be * np.exp(gf * np.log(ff / be) + gl * np.log(bl / be))
    if all(np.ndim(v) == 0 for v in (b_early, f_fine, b_late, g)):
        return float(out)
    return out
