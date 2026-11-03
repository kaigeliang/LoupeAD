"""Local transfer measurement; geometry derived from probe-detectability commit 97d99d5."""
import hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion


def canonical(rgb):
    return np.asarray(Image.fromarray(rgb).resize((448, 448), Image.Resampling.BILINEAR)).copy()


def anchors(keep):
    eligible = binary_erosion(keep, structure=np.ones((3, 3), bool))
    out = []
    for i, (r0, c0) in enumerate(((0, 0), (0, 16), (16, 0), (16, 16))):
        rr, cc = np.where(eligible[r0:r0+16, c0:c0+16])
        pts = [(int(r+r0), int(c+c0)) for r, c in zip(rr, cc)
               if 1 <= r+r0 <= 30 and 1 <= c+c0 <= 30]
        pts.sort(key=lambda q: ((q[0]-r0-7.5)**2+(q[1]-c0-7.5)**2, q))
        if pts:
            r, c = pts[0]
            # Pixel-center convention: each patch spans [14*c,14*(c+1)).
            x, y = (c+.5)*14, (r+.5)*14
            box = [int(x-14), int(y-14), int(x+14), int(y+14)]
            out.append(dict(anchor=i, valid=True, row=r, col=c, box=box))
        else:
            out.append(dict(anchor=i, valid=False, row=None, col=None, box=None))
    return out


def edited(rgb, anchor, family, amplitude, image):
    """Edit native pixels, then caller performs the same canonical preprocessing."""
    if not anchor['valid'] or family == 'sham':
        return rgb.copy(), dict(clipped_fraction=0., native_box=None)
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = anchor['box']
    bx = [int(round(x0*w/448)), int(round(y0*h/448)),
          int(round(x1*w/448)), int(round(y1*h/448))]
    l, t, r, b = bx
    patch = rgb[t:b, l:r].astype(np.float64)
    xx = (np.arange(l, r)+.5)*448/w - (x0+x1)/2
    yy = (np.arange(t, b)+.5)*448/h - (y0+y1)/2
    X, Y = np.meshgrid(xx, yy)
    i = anchor['anchor']
    sign = 1 if hashlib.sha256(f'{image}|{i}'.encode()).digest()[0] % 2 else -1
    if family == 'line':
        a, z = (X, Y) if i % 2 == 0 else (Y, X)
        signal = ((np.abs(a) < 7) & (np.abs(z) < 1)).astype(float)
        proposal = patch + sign*amplitude*signal[..., None]
    elif family == 'chroma':
        rad2 = X**2+Y**2
        signal = np.exp(-rad2/(2*3.5**2))*(rad2 < 7**2)
        direction = np.roll(np.array([1., -.5, -.5]), i % 3)
        proposal = patch + sign*amplitude*signal[..., None]*direction
    elif family in ('shift', 'flip'):
        axis = 1 if i % 2 == 0 else 0
        shift = max(1, round(patch.shape[axis]/4))
        donor = np.roll(patch, shift, axis=axis) if family == 'shift' else np.flip(patch, axis=axis)
        wy = np.sin(np.pi*(np.arange(b-t)+.5)/(b-t))**2
        wx = np.sin(np.pi*(np.arange(r-l)+.5)/(r-l))**2
        proposal = patch + amplitude*(wy[:, None]*wx[None, :])[..., None]*(donor-patch)
    else:
        raise ValueError(family)
    clipping = float(np.mean((proposal < 0) | (proposal > 255)))
    result = rgb.copy()
    result[t:b, l:r] = np.rint(np.clip(proposal, 0, 255)).astype(np.uint8)
    return result, dict(clipped_fraction=clipping, native_box=bx)



def map_from_grid(grid, keep):
    import cv2
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(cv2.resize(np.where(keep, grid, 0).astype(np.float64), (448, 448)), sigma=4).astype(np.float32)


def describe(base, changed, base_map, edit_map, anchor, clipping):
    if not anchor['valid']:
        return None
    l, t, r, b = anchor['box']
    d = (changed[t:b, l:r].astype(float)-base[t:b, l:r])/255
    return dict(delta=float((edit_map-base_map)[t:b, l:r].mean()),
                energy=float(np.sqrt(np.mean(d*d))), changed_fraction=float(np.any(d != 0, axis=2).mean()),
                clipped_fraction=clipping)


def clean_controls(rgb, amap, anchor, score, image_tau, pixel_tau, keep):
    if not anchor['valid']:
        return None
    l, t, r, b = anchor['box']
    pixels = rgb[t:b, l:r].astype(float)/255
    gray = pixels.mean(axis=2)
    local = amap[t:b, l:r]
    return [float(local.mean()), float(local.max()), float(local.std()), float(image_tau-score),
            float(pixel_tau-local.max()), float(score), float(gray.mean()), float(gray.std()),
            float(np.abs(np.diff(gray, axis=0)).mean()), float(np.abs(np.diff(gray, axis=1)).mean()),
            *pixels.mean(axis=(0, 1)).tolist(), *pixels.std(axis=(0, 1)).tolist(),
            float(anchor['row']/31), float(anchor['col']/31), float(keep.mean())]


CLEAN_COLUMNS = ['clean_roi_mean', 'clean_roi_max', 'clean_roi_std', 'image_margin', 'local_margin',
                 'clean_image_score', 'gray_mean', 'gray_std', 'gradient_y', 'gradient_x',
                 'red_mean', 'green_mean', 'blue_mean', 'red_std', 'green_std', 'blue_std',
                 'row', 'col', 'keep_fraction']
CONTROL_COLUMNS = CLEAN_COLUMNS + [f'probe_{i}_energy' for i in range(4)] + [
    'challenge_strength', 'challenge_energy', 'challenge_changed_fraction', 'challenge_clipped_fraction']


def ridge_predict(x, y, z, penalty):
    """mean squared loss + lambda ||beta||²; unpenalized intercept; fit-only scaling."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std = np.where(std < 1e-12, 1., std)
    a, b = (x-mean)/std, (z-mean)/std
    coef = np.linalg.solve(a.T @ a + len(x)*penalty*np.eye(a.shape[1]), a.T @ (y-y.mean()))
    return b @ coef + y.mean()


def cluster_interval(per_class, seed, replicates):
    """Each item is one source image; paired operators/strengths/anchors already averaged."""
    rng = np.random.default_rng(seed)
    draws = []
    for values in per_class:
        v = np.asarray(values, float)
        draws.append(v[rng.integers(0, len(v), size=(replicates, len(v)))].mean(axis=1))
    lo, hi = np.quantile(np.mean(draws, axis=0), [.025, .975])
    return [float(lo), float(hi)]


def verdict(interval):
    lo, hi = interval
    return 'PREDICTIVE_INCREMENT_SUPPORTED' if lo > 0 else ('NOT_SUPPORTED_CURRENT_DESIGN' if hi <= 0 else 'INCONCLUSIVE')
