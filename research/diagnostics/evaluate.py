"""CPU diagnostic statistics; GT joins here after score export, never in a scorer."""
import numpy as np


def component_signal(score, component_occupancy, normal_background):
    """Inputs must already share the SAME stage geometry.

    Occupancy must be computed per component (fractional for native cells) using
    the recorded model transform, not by stretching a DINO crop onto square CLIP.
    A component with no surviving cells is reported explicitly, never dropped.
    """
    score = np.asarray(score)
    occ = np.asarray(component_occupancy)
    bg = np.asarray(normal_background, dtype=bool)
    if score.ndim != 2 or score.shape != occ.shape or score.shape != bg.shape:
        raise ValueError('Stage geometry mismatch')
    if not np.isfinite(score).all() or not np.isfinite(occ).all() or (occ < 0).any() or (occ > 1).any():
        raise ValueError('Invalid component inputs')
    cells = occ > 0
    if not cells.any():
        return dict(status='NO_COMPONENT_CELL_AFTER_GEOMETRY', occupied_cells=0)
    normal = score[bg & ~cells]
    maximum = float(score[cells].max())
    return dict(status='MEASURED', occupied_cells=int(cells.sum()),
                occupancy_mass=float(occ.sum()), maximum=maximum,
                normal_cells=int(normal.size),
                background_percentile=float((normal <= maximum).mean()) if normal.size else None,
                margin_over_normal_p95=maximum - float(np.quantile(normal, .95)) if normal.size else None)


def normal_only_threshold(normal_scores, alpha=.05):
    scores = np.asarray(normal_scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or not 0 < alpha < 1:
        raise ValueError('Invalid normal calibration')
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    if k > len(scores):
        return float('inf')  # Finite normal set cannot support this nominal level.
    return float(np.sort(scores)[k - 1])
