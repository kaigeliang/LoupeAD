"""Keep local defect geometry and transfer the image score to its high-score tail."""
import numpy as np

from readout import core


def shape_readout(early, late, wh, keep, global_map, global_score, verdict):
    grid = (early + late)*.5
    full = core.stitch(grid,wh,np.ones_like(keep))
    hard = core.stitch(grid,wh,keep)
    half = (full+hard)*.5
    confidence = np.clip(global_map/global_score,0,1) if global_score > 0 else np.zeros_like(full)
    restored = half + (full-half)*confidence
    strength = core.top(restored)
    scale = verdict/strength if strength > 0 else 0.
    return restored, float(scale)
