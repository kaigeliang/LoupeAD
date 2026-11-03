"""Fixed local-context features; no labels or learned parameters."""
import numpy as np
from trace_core import normalize_features


def describe(features, grid_hw):
    h, w = map(int, grid_hw)
    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2 or len(x) != h*w or h < 3 or w < 3:
        raise ValueError('INVALID_FEATURE_GRID')
    center = normalize_features(x)
    grid = center.reshape(h,w,-1)
    pad = np.pad(grid, ((1,1),(1,1),(0,0)), mode='edge')
    neighbor = sum(pad[1+dy:1+dy+h,1+dx:1+dx+w]
                   for dy in (-1,0,1) for dx in (-1,0,1) if (dy,dx)!=(0,0))/8
    neighbor = normalize_features(neighbor.reshape(h*w,-1))
    shifted = np.roll(neighbor.reshape(h,w,-1), shift=(h//2,w//2), axis=(0,1)).reshape(h*w,-1)
    return {
        'global_1nn': center,
        'neighbor_mean': normalize_features(center + neighbor),
        'paired': np.ascontiguousarray(np.concatenate([center,neighbor],axis=1)/np.sqrt(2),dtype=np.float32),
        'shifted_pair': np.ascontiguousarray(np.concatenate([center,shifted],axis=1)/np.sqrt(2),dtype=np.float32),
    }
