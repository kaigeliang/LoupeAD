"""CPU-only frozen scalar readouts; no model, labels, or cohort adaptation."""
import math
import numpy as np

CONFIGS = ('ac_common448', 'ad_common448_k4_s17', 'ad_common448_k4_s29', 'ad_common448_k4_s43')
ARMS = ('B0', 'B1', 'B2', 'B3', 'B4', 'P')
METRICS = ('image_auroc', 'image_ap', 'fpr', 'recall')


def local_readouts(amap):
    a = np.asarray(amap, dtype=np.float64).reshape(-1)
    if not a.size or not np.isfinite(a).all():
        raise ValueError('Finite nonempty map required')
    k = max(1, math.floor(.01 * a.size))
    return float(a.max()), float(np.partition(a, a.size-k)[-k:].mean())


def fit_scale(values):
    v = np.asarray(values, dtype=np.float64)
    if v.shape != (50,) or not np.isfinite(v).all():
        raise ValueError('Exactly 50 finite independent fit scores required')
    q25, median, q75 = np.quantile(v, [.25, .5, .75], method='linear')
    floor = 1e-6 * max(1., float(np.abs(v).max()))
    return dict(median=float(median), scale=float(max(q75-q25, floor)),
                iqr=float(q75-q25), floor=floor, floor_triggered=bool(q75-q25 < floor))


def scores(g, local_max, top1, fit):
    g, local_max, top1 = [np.asarray(a, dtype=np.float64) for a in (g, local_max, top1)]
    if not (g.shape == local_max.shape == top1.shape) or not all(np.isfinite(a).all() for a in (g,local_max,top1)):
        raise ValueError('Matching finite scalar inputs required')
    zg = (g-fit['global']['median']) / fit['global']['scale']
    zl = (local_max-fit['local']['median']) / fit['local']['scale']
    return dict(B0=g, B1=g, B2=local_max, B3=top1, B4=(zg+zl)/2, P=np.maximum(zg,zl)), zg, zl


def normal_threshold(values, alpha=.05):
    v = np.asarray(values, dtype=np.float64)
    if not v.size or not np.isfinite(v).all():
        raise ValueError('Finite normal threshold scores required')
    rank = math.ceil((v.size+1)*(1-alpha))
    if rank > v.size:
        raise ValueError('Insufficient independent normals')
    return float(np.sort(v)[rank-1])


def weighted_metrics(labels, values, threshold, weights):
    """Exact tied-score AUROC/AP and rates, vectorized over bootstrap weights."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(values, dtype=np.float64)
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    if s.shape != y.shape or w.shape[1] != len(y) or not np.isfinite(s).all() or (w < 0).any():
        raise ValueError('Invalid paired metric inputs')
    order = np.argsort(-s, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(s[order]))+1]
    positive = np.add.reduceat(w[:,order]*y[order], starts, axis=1)
    negative = np.add.reduceat(w[:,order]*(~y[order]), starts, axis=1)
    tp, fp = np.cumsum(positive,axis=1), np.cumsum(negative,axis=1)
    np_, nn = tp[:,-1], fp[:,-1]
    if (np_ <= 0).any() or (nn <= 0).any():
        raise ValueError('Both labels required')
    precision = np.divide(tp, tp+fp, out=np.zeros_like(tp), where=tp+fp>0)
    auc = (positive*(nn[:,None]-fp+.5*negative)).sum(axis=1)/(np_*nn)
    ap = (positive*precision).sum(axis=1)/np_
    pred = s > threshold
    return np.column_stack((auc, ap, (w*(pred & ~y)).sum(axis=1)/nn, (w*(pred & y)).sum(axis=1)/np_))


def paired_weights(labels, repetitions, rng):
    y = np.asarray(labels, dtype=bool)
    w = np.zeros((repetitions,len(y)),dtype=np.int32)
    for label in (False,True):
        idx = np.flatnonzero(y == label)
        w[:,idx] = rng.multinomial(len(idx), np.full(len(idx),1/len(idx)),size=repetitions)
    return w
