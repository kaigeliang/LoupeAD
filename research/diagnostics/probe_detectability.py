"""Frozen local-probe measurement primitives. No model, label access or fitting."""
import hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.stats import rankdata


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
    elif family == 'challenge':
        axis = 1 if i % 2 == 0 else 0
        shift = max(1, round(patch.shape[axis]/4))
        donor = np.roll(patch, shift, axis=axis)
        wy = np.sin(np.pi*(np.arange(b-t)+.5)/(b-t))**2
        wx = np.sin(np.pi*(np.arange(r-l)+.5)/(r-l))**2
        proposal = patch + amplitude*(wy[:, None]*wx[None, :])[..., None]*(donor-patch)
    else:
        raise ValueError(family)
    clipping = float(np.mean((proposal < 0) | (proposal > 255)))
    result = rgb.copy()
    result[t:b, l:r] = np.rint(np.clip(proposal, 0, 255)).astype(np.uint8)
    return result, dict(clipped_fraction=clipping, native_box=bx)


def local_measure(base_rgb, edit_rgb, base_map, edit_map, raw_base, raw_edit,
                  base_score, edit_score, anchor, image_tau, pixel_tau):
    if not anchor['valid']:
        return dict(informative=False)
    l, t, r, b = anchor['box']
    d = (edit_rgb.astype(np.float64)-base_rgb.astype(np.float64))/255
    energy = float(np.sqrt(np.mean(d[t:b, l:r]**2)))
    support = np.any(d[t:b, l:r] != 0, axis=2)
    delta = float((edit_map-base_map)[t:b, l:r].mean())
    raw_delta = float((raw_edit-raw_base)[t:b, l:r].mean())
    gray = base_rgb[t:b, l:r].astype(float).mean(axis=2)/255
    gradient = float((np.abs(np.diff(gray, axis=0)).mean()+np.abs(np.diff(gray, axis=1)).mean())/2)
    before = float(np.mean(base_map[t:b, l:r][support] > pixel_tau)) if support.any() else 0.
    after = float(np.mean(edit_map[t:b, l:r][support] > pixel_tau)) if support.any() else 0.
    local_abs = np.abs(edit_map-base_map)
    outside = local_abs.copy(); outside[t:b, l:r] = 0
    return dict(informative=bool(energy > 1e-6), energy=energy,
                response=delta/energy if energy > 1e-6 else None,
                raw_response=raw_delta/energy if energy > 1e-6 else None,
                delta=delta, raw_delta=raw_delta, changed_pixels=int(support.sum()),
                full_changed_pixels=int(np.any(d != 0, axis=2).sum()),
                outside_abs_mass_fraction=float(outside.sum()/max(local_abs.sum(), 1e-20)),
                base_hit=bool(base_score > image_tau and before >= .1),
                target_hit=bool(edit_score > image_tau and after >= .1),
                base_local_coverage=before, edit_local_coverage=after,
                image_margin=float(image_tau-base_score),
                local_margin=float(pixel_tau-base_map[t:b, l:r].max()),
                low_contrast=-float(gray.std()), low_gradient=-gradient)


def ecdf_midrank(values, x):
    values = np.asarray(values, float)
    if len(values) == 0:
        raise ValueError('No fit observations')
    return float((np.sum(values < x)+.5*np.sum(values == x))/len(values))


def spearman(x, y):
    x, y = rankdata(x), rankdata(y)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def auc(labels, scores):
    y, s = np.asarray(labels, bool), np.asarray(scores, float)
    n, m = int(y.sum()), int((~y).sum())
    if not n or not m:
        return None
    return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*m))
