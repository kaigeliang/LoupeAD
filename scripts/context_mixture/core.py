"""Pure geometry and fixed comparison operators. No test labels or model loading."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
NEW_ARMS = ('ContextMixture', 'UniformMixture', 'HardContext', 'DetailMin',
            'PrototypeMean', 'LeakyPrior', 'LoDetail', 'ResidualOnly')


@dataclass(frozen=True)
class Geometry:
    original_hw: tuple
    pretrim_hw: tuple
    whole_hw: tuple

    @property
    def fine_hw(self):
        return tuple(2 * n for n in self.whole_hw)

    @property
    def grid(self):
        return tuple(n // 14 for n in self.whole_hw)

    @property
    def field_hw(self):
        return tuple(n // 4 for n in self.fine_hw)


def geometry(rgb, resize):
    im = resize(Image.fromarray(rgb))
    ph, pw = im.height, im.width
    return Geometry(tuple(rgb.shape[:2]), (ph, pw), (ph - ph % 14, pw - pw % 14))


def regions(field_hw):
    h, w = field_hw
    for iy in range(4):
        for ix in range(4):
            yield (iy * h // 4, ix * w // 4, (iy + 1) * h // 4, (ix + 1) * w // 4)


def mask_boxes(g, box):
    """Fine-cell union -> whole hole -> conservative original pre-mask box."""
    y0, x0, y1, x1 = box
    h, w = g.whole_hw
    hole = (max(0, 2*y0-14), max(0, 2*x0-14), min(h, 2*y1+14), min(w, 2*x1+14))
    oh, ow = g.original_hw
    ph, pw = g.pretrim_hw
    a, b, c, d = hole
    original = (max(0, math.floor(a*oh/ph)-2), max(0, math.floor(b*ow/pw)-2),
                min(oh, math.ceil(c*oh/ph)+2), min(ow, math.ceil(d*ow/pw)+2))
    return hole, original


def masked_input(rgb, resize, g, box):
    hole, original = mask_boxes(g, box)
    masked = rgb.copy()
    y0, x0, y1, x1 = original
    masked[y0:y1, x0:x1] = np.rint(np.array(MEAN)*255).astype(np.uint8)
    im = np.asarray(resize(Image.fromarray(masked))).copy()
    h, w = g.whole_hw
    im = im[:h, :w].astype(np.float32) / 255
    y0, x0, y1, x1 = hole
    im[y0:y1, x0:x1] = np.array(MEAN, np.float32)
    t = torch.from_numpy(im.transpose(2, 0, 1).copy())
    t = (t - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    return t, dict(fine_box=list(box), whole_hole=list(hole), original_premask=list(original))


def fine_rgb(rgb, g, low=False, resize=None):
    if low:
        if resize is None:
            raise ValueError('LoDetail requires the unchanged whole resize transform')
        base = resize(Image.fromarray(rgb))
    else:
        base = Image.fromarray(rgb)
    ph, pw = g.pretrim_hw
    a = np.asarray(base.resize((2*pw, 2*ph), Image.Resampling.BICUBIC)).copy()
    fh, fw = g.fine_hw
    return a[:fh, :fw].astype(np.float32) / 255


@torch.inference_mode()
def detail(rgb, g, weight, bias, low=False, resize=None, device='cpu'):
    """Retain raw cells and reuse the pinned patch projection with a finer stride."""
    a = fine_rgb(rgb, g, low, resize)
    h, w = a.shape[:2]
    raw = a.reshape(h//4, 4, w//4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(h//4, w//4, 48).copy()
    x = torch.from_numpy(a.transpose(2, 0, 1).copy()).to(device)
    x = (x - torch.tensor(MEAN, device=device)[:, None, None]) / torch.tensor(STD, device=device)[:, None, None]
    stem = F.conv2d(F.pad(x[None], (5, 5, 5, 5), mode='reflect'),
                    weight.to(device), None if bias is None else bias.to(device), stride=4)
    stem = stem[0].permute(1, 2, 0).contiguous()
    assert tuple(stem.shape[:2]) == g.field_hw and stem.shape[-1] == 384
    return torch.from_numpy(raw).to(device), stem


def normalize_cls(c):
    c = np.asarray(c, np.float64)
    n = np.linalg.norm(c, axis=-1, keepdims=True)
    if not np.isfinite(c).all() or (n <= 0).any():
        raise ValueError('Nonfinite or zero-norm context')
    return c/n


def log_prior(query, reference):
    """Shapes [16,C] and [modes,16,C]. No fine features enter this operation."""
    d = 1 - np.einsum('bc,jbc->bj', normalize_cls(query), normalize_cls(reference))
    z = -d / .05
    z -= np.max(z, axis=1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return lp, d


def source_mask(source_ids, held_out):
    return np.array([s != held_out for s in source_ids], bool)


@torch.inference_mode()
def fit_variances(queries, reference, contexts, reference_context, keep, source_ids, g):
    """Four unrotated source queries; strictly exclude their entire source families."""
    records = []
    values = [[], []]
    for i, source in enumerate(sorted(set(source_ids))):
        selected = np.flatnonzero(source_mask(source_ids, source))
        assert len(selected) == 24 and source_ids[8*i] == source
        lp, ds = log_prior(contexts[i], reference_context[selected])
        del lp
        kh, kw = g.field_hw
        fk = F.interpolate(torch.as_tensor(keep[i], dtype=torch.float64)[None, None],
                           (kh, kw), mode='nearest')[0, 0].numpy().astype(bool)
        for b, (y0, x0, y1, x1) in enumerate(regions(g.field_hw)):
            j = int(selected[np.argmin(ds[b])])
            assert source_ids[j] != source
            mask = fk[y0:y1, x0:x1]
            r = dict(query_source=source, region=b, selected_mode=j,
                     selected_source=source_ids[j], kept_cells=int(mask.sum()))
            if mask.any():
                for gi, name in enumerate(('raw', 'stem')):
                    a = queries[i][gi][y0:y1, x0:x1].double()
                    v = reference[gi][j, y0:y1, x0:x1].double()
                    mse = (a-v).square().mean(-1).cpu().numpy()
                    value = float(mse[mask].mean())
                    values[gi].append(value)
                    r[name+'_mse'] = value
            records.append(r)
    if any(not v or not np.isfinite(v).all() for v in values):
        raise ValueError('No valid source-excluded scale fit')
    variances = [max(float(np.median(v)), f*f) for v, f in zip(values, (1/255, 1e-6))]
    return variances, records


@torch.inference_mode()
def energies(query, reference, variances, chunk=4):
    result = []
    for start in range(0, len(reference[0]), chunk):
        e = 0
        for gi in range(2):
            q = query[gi].double()
            r = reference[gi][start:start+chunk].double()
            e = e + .5*(r-q[None]).square().mean(-1)/variances[gi]
        result.append(e.cpu().numpy())
    e = np.concatenate(result)
    if not np.isfinite(e).all() or (e < 0).any():
        raise ValueError('Invalid residual energy')
    return e


def gibbs(e, lp, field_hw):
    rfield = np.empty(field_hw, np.float64)
    cfield = np.empty(field_hw, np.float64)
    rows = []
    for b, (y0, x0, y1, x1) in enumerate(regions(field_hw)):
        local = e[:, y0:y1, x0:x1]
        energy = local.mean(axis=(1, 2))
        emin = energy.min()
        z = lp[b]-(energy-emin)
        zm = z.max()
        lse = zm + np.log(np.exp(z-zm).sum())
        lw = z-lse
        w = np.exp(lw)
        kl = float(np.sum(w*(lw-lp[b])))
        if kl < -1e-10 or not np.isfinite(kl):
            raise ValueError('Invalid KL')
        kl = max(0., kl)
        r = np.einsum('j,jhw->hw', w, local)
        f = float(emin-lse)
        err = abs(float(r.mean())+kl-f)
        assert err <= 1e-8*(1+abs(f)), (b, err, f)
        assert abs(w.sum()-1) <= 1e-10
        rfield[y0:y1, x0:x1] = r
        cfield[y0:y1, x0:x1] = kl
        rows.append(dict(region=b, log_prior=lp[b].tolist(), log_posterior=lw.tolist(),
                         E=energy.tolist(), F=f, KL=kl, identity_error=err,
                         prior_entropy=float(-np.sum(np.exp(lp[b])*lp[b])),
                         posterior_entropy=float(-np.sum(w*lw))))
    return rfield, cfield, rows


@torch.inference_mode()
def compare(query, ref, variances, lp, leaky_lp, g, lo_query, lo_ref, lo_variances):
    e = energies(query, ref, variances)
    le = energies(lo_query, lo_ref, lo_variances)
    r, c, rows = gibbs(e, lp, g.field_hw)
    ur, uc, _ = gibbs(e, np.full_like(lp, -np.log(len(e))), g.field_hw)
    lr, lc, _ = gibbs(e, leaky_lp, g.field_hw)
    dr, dc, _ = gibbs(le, lp, g.field_hw)
    maps = dict(ContextMixture=r+c, UniformMixture=ur+uc, LeakyPrior=lr+lc,
                LoDetail=dr+dc, ResidualOnly=r.copy(), R=r, C=c)
    for name in ('HardContext', 'DetailMin', 'PrototypeMean'):
        maps[name] = np.empty(g.field_hw, np.float64)
    for b, (y0, x0, y1, x1) in enumerate(regions(g.field_hw)):
        local = e[:, y0:y1, x0:x1]
        maps['HardContext'][y0:y1, x0:x1] = local[np.argmax(lp[b])]
        maps['DetailMin'][y0:y1, x0:x1] = local[np.argmin(local.mean(axis=(1, 2)))]
        weights = torch.as_tensor(np.exp(lp[b]), dtype=torch.float64, device=query[0].device)
        out = 0
        for gi in range(2):
            refs = ref[gi][:, y0:y1, x0:x1].double()
            prototype = torch.einsum('j,jhwc->hwc', weights, refs)
            out = out + .5*(query[gi][y0:y1, x0:x1].double()-prototype).square().mean(-1)/variances[gi]
        maps['PrototypeMean'][y0:y1, x0:x1] = out.cpu().numpy()
    return maps, rows


def postprocess(field, keep_grid, original_hw):
    resized = F.interpolate(torch.as_tensor(np.ascontiguousarray(field), dtype=torch.float64)[None, None],
                            size=tuple(original_hw), mode='bilinear', align_corners=False)[0, 0].numpy()
    keep = cv2.resize(np.asarray(keep_grid, np.uint8), (original_hw[1], original_hw[0]), interpolation=cv2.INTER_NEAREST)
    return gaussian_filter(resized*keep, 4)


def top1(a):
    a = np.asarray(a).ravel()
    n = max(1, int(.01*len(a)))
    return float(np.partition(a, len(a)-n)[-n:].mean())
