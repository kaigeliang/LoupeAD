"""D043 fixed A--F operations. No test labels, fitting searches or model loading."""
import hashlib
import math
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

SEEDS = (17, 29, 43)
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')
RAW_ARMS = ('AD', 'A672', 'Ainterp', 'Bmask', 'Bdilate', 'E50', 'E25', 'Erandom',
            'Hcutpaste', 'Hscar', 'Hshuffle')
ARMS = RAW_ARMS + ('Amulti', 'Ccutpaste', 'Cscar', 'Cshuffle', 'AD_P', 'AC',
                  'AC_P', 'E_mean', 'E_max', 'E_soft')

def seed_for(*parts):
    return int(hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()[:8], 16)

def stress(rgb, condition):
    rgb = np.asarray(rgb)
    if rgb.shape != (448, 448, 3) or rgb.dtype != np.uint8:
        raise ValueError('448square uint8 RGB required')
    if condition == 'clean': return rgb.copy()
    if condition in ('dim_070', 'bright_130'):
        a = .7 if condition == 'dim_070' else 1.3
        return np.clip(np.rint(rgb.astype(np.float64)*a), 0, 255).astype(np.uint8)
    if condition == 'shift_12_m8':
        return cv2.warpAffine(rgb, np.float32([[1, 0, 12], [0, 1, -8]]),
                              (448, 448), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    raise ValueError(condition)

def shift_gt(gt, condition):
    gt = np.asarray(gt, dtype=np.uint8)
    if condition != 'shift_12_m8': return gt.astype(bool)
    h, w = gt.shape
    return cv2.warpAffine(gt, np.float32([[1, 0, 12*w/448], [0, 1, -8*h/448]]),
                          (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT).astype(bool)

def top(grid):
    x = np.asarray(grid, dtype=np.float64).ravel()
    n = max(1, math.floor(.01*len(x)))
    return float(np.partition(x, len(x)-n)[-n:].mean())

def render(grid):
    """All maps in448 coordinates, sigma4; same physical bandwidth as sigma6@672."""
    return gaussian_filter(cv2.resize(np.asarray(grid, dtype=np.float32), (448, 448),
                                      interpolation=cv2.INTER_LINEAR), 4).astype(np.float32)

def scale50(values):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != (50,) or not np.isfinite(a).all(): raise ValueError('50 fit normals required')
    q1, med, q3 = np.quantile(a, [.25, .5, .75])
    s = float(q3-q1)
    if s <= 1e-6*max(1., float(np.abs(a).max())):
        raise ValueError('DEGENERATE_FIT_IQR')
    return dict(median=float(med), scale=s)

def norm(a, fit):
    return (np.asarray(a, dtype=np.float64)-fit['median'])/fit['scale']

def combine_grids(a, b, fit_a, fit_b, size):
    aa = cv2.resize(np.asarray(a, dtype=np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    bb = cv2.resize(np.asarray(b, dtype=np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    return ((norm(aa, fit_a)+norm(bb, fit_b))/2).astype(np.float32)

def selective(values, tau, scale, delta):
    if not np.isfinite(scale) or scale <= 0: raise ValueError('DEGENERATE_SELECTIVE_IQR')
    s = np.asarray(values, dtype=np.float64)
    # 0=OK, 1=NG, 2=UNCERTAIN. At delta0 exactly original strict > decision.
    return np.where(s > tau+delta*scale, 1, np.where(s <= tau-delta*scale, 0, 2))

def synthetic(rgb, foreground, family, index, image):
    """Fixed same-image copy + contrast; accept only visible synthetic changes."""
    rng = np.random.default_rng(seed_for('af-synthetic-v1', image, family, index))
    fg = cv2.resize(np.asarray(foreground, dtype=np.uint8), (448, 448),
                    interpolation=cv2.INTER_NEAREST).astype(bool)
    for attempt in range(32):
        h = int(rng.integers(28, 85)) if family == 'cutpaste' else int(rng.integers(42, 113))
        w = int(rng.integers(28, 85)) if family == 'cutpaste' else int(rng.integers(3, 9))
        if family == 'scar' and rng.random() < .5: h, w = w, h
        y, x = int(rng.integers(0, 449-h)), int(rng.integers(0, 449-w))
        if fg[y:y+h, x:x+w].mean() < .8: continue
        sy, sx = int(rng.integers(0, 449-h)), int(rng.integers(0, 449-w))
        patch = rgb[sy:sy+h, sx:sx+w].astype(np.float64)
        # Fixed contrast/offset makes the copy visible on uniform products.
        offset = 32 if index % 2 == 0 else -32
        patch = np.clip(np.rint(patch*1.1+offset), 0, 255).astype(np.uint8)
        if np.abs(patch.astype(float)-rgb[y:y+h, x:x+w]).mean() < 8: continue
        out = rgb.copy(); out[y:y+h, x:x+w] = patch
        mask = np.zeros((448, 448), np.uint8); mask[y:y+h, x:x+w] = 1
        # A patch is positive if >=10% of its pixels are synthetic. Negatives have zero overlap.
        occ = mask.reshape(32, 14, 32, 14).mean((1, 3))
        if not (occ >= .10).any(): continue
        return out, occ.astype(np.float32), dict(attempt=attempt, xywh=[x,y,w,h],
                                               source_xy=[sx,sy], visible_mean_abs=float(np.abs(patch.astype(float)-rgb[y:y+h,x:x+w]).mean()))
    raise RuntimeError(f'SYNTHETIC_GENERATION_FAILED {image}/{family}/{index}')
