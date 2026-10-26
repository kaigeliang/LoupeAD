"""Normal-calibrated regional readouts; NumPy only, no encoder or GT access.

Spatial units are pixels of the existing smoothed 448 map, not independent
tokens or newly recovered image detail. A witness rectangle is not a defect mask.
"""
import numpy as np

WIDTHS = (1, 7, 14, 28, 56)
ARMS = ('HF', 'MAX', 'TOP2007', 'BOX7', 'BOX14', 'BOX28', 'BOX56',
        'MULTITOP', 'REGION', 'SHUFFLED_REGION')
PERMUTATION_SEED = 20261026


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite_map(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.ndim == 2 and min(a.shape) > 0 and np.isfinite(a).all(), 'finite 2D map required')
    return a


def box_means(values, width):
    """All valid, stride-one squares; no padding or border exclusion."""
    a = finite_map(values)
    require(type(width) is int and 1 <= width <= min(a.shape), 'invalid square width')
    if width == 1:
        return a.copy()
    # Float64 summed-area table; finite-precision parity is checked against FFT
    # and direct windows, rather than assuming bitwise equality of reductions.
    summed = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (summed[width:, width:] - summed[:-width, width:]
            - summed[width:, :-width] + summed[:-width, :-width]) / (width * width)


def scan(values, widths=WIDTHS):
    a = finite_map(values)
    require(len(widths) > 0 and len(set(widths)) == len(widths), 'unique nonempty widths required')
    maxima, boxes = [], []
    for width in widths:
        means = box_means(a, width)
        y, x = np.unravel_index(int(np.argmax(means)), means.shape)
        maxima.append(float(means[y, x]))
        boxes.append([int(y), int(x), int(y + width), int(x + width)])
    return np.asarray(maxima), boxes


def top_means(values, counts):
    a = finite_map(values).ravel()
    require(len(counts) > 0 and all(type(k) is int and 1 <= k <= a.size for k in counts), 'invalid top counts')
    # One sorted copy serves all counts and makes multiset invariance explicit.
    descending = np.sort(a)[::-1]
    prefix = np.cumsum(descending, dtype=np.float64)
    return np.asarray([prefix[k - 1] / k for k in counts])


def permutation(shape=(448, 448)):
    require(len(shape) == 2 and min(shape) > 0, 'invalid permutation shape')
    return np.random.Generator(np.random.PCG64(PERMUTATION_SEED)).permutation(int(np.prod(shape)))


def describe(values, perm):
    a = finite_map(values)
    require(a.shape == (448, 448), 'frozen map geometry is 448 by 448')
    require(np.asarray(perm).shape == (a.size,) and np.array_equal(np.sort(perm), np.arange(a.size)),
            'permutation must be a bijection')
    regional, boxes = scan(a)
    shuffled, shuffled_boxes = scan(a.ravel()[perm].reshape(a.shape))
    tops = top_means(a, [w*w for w in WIDTHS] + [2007])
    return dict(region=regional.tolist(), boxes=boxes, shuffled=shuffled.tolist(),
                shuffled_boxes=shuffled_boxes, multitop=tops[:-1].tolist(), top2007=float(tops[-1]))


def robust_fit(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.ndim in (1, 2) and a.shape[0] == 50 and np.isfinite(a).all(), '50 finite fit observations required')
    q1, med, q3 = np.quantile(a, [.25, .5, .75], axis=0, method='linear')
    scale = q3 - q1
    require(np.all(scale > 1e-6 * np.maximum(1., np.max(np.abs(a), axis=0))), 'degenerate IQR: stop, do not drop scale')
    return dict(median=np.asarray(med).tolist(), iqr=np.asarray(scale).tolist())


def standardize(values, parameters):
    a, med, scale = (np.asarray(v, dtype=np.float64) for v in
                     (values, parameters['median'], parameters['iqr']))
    require(a.shape == med.shape == scale.shape and np.isfinite(a).all()
            and np.isfinite(med).all() and np.isfinite(scale).all() and np.all(scale > 0), 'invalid standardization')
    return (a-med)/scale


def fit_readouts(rows):
    require(len(rows) == 50, 'fit partition only: exactly 50 rows')
    return {name: robust_fit([r[name] for r in rows])
            for name in ('region', 'shuffled', 'multitop', 'top2007')}


def score_readouts(row, parameters, hf_score):
    region = standardize(row['region'], parameters['region'])
    shuffled = standardize(row['shuffled'], parameters['shuffled'])
    multi = standardize(row['multitop'], parameters['multitop'])
    require(np.isfinite(hf_score), 'finite baseline score required')
    result = dict(HF=float(hf_score), MAX=float(region[0]),
                  TOP2007=float(standardize(row['top2007'], parameters['top2007'])),
                  MULTITOP=float(multi.max()), REGION=float(region.max()),
                  SHUFFLED_REGION=float(shuffled.max()))
    result.update({f'BOX{w}': float(region[j]) for j, w in enumerate(WIDTHS) if w != 1})
    j = int(np.argmax(region))  # First scale, then row-major coordinate resolves exact ties.
    witness = dict(width=WIDTHS[j], box=row['boxes'][j], score=float(region[j]))
    return {arm: result[arm] for arm in ARMS}, witness


def rank49(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.shape == (50,) and np.isfinite(a).all(), '50 finite calibration scores required')
    return float(np.sort(a)[48])


def conformal_p(score, calibration):
    a = np.asarray(calibration, dtype=np.float64)
    require(a.shape == (50,) and np.isfinite(a).all() and np.isfinite(score), 'invalid conformal input')
    return float((1 + np.count_nonzero(a >= score)) / 51)


def hf_map_and_score(raw, parameters):
    """Replay run_context_normal.py:260; float32 fusion before float64 readout."""
    require(raw.shape == (3, 448, 448) and raw.dtype == np.float32 and np.isfinite(raw).all(), 'invalid raw map')
    scales = parameters['scales']
    require(scales['W']['iqr'] > 0 and scales['H']['iqr'] > 0, 'invalid frozen map scales')
    hf = (np.float32(.5) * raw[0] / scales['W']['iqr']
          + np.float32(.5) * raw[1] / scales['H']['iqr']).astype(np.float32)
    flat = hf.astype(np.float64).ravel()
    top = float(np.partition(flat, flat.size-2007)[-2007:].mean())
    peak = float(flat.max())
    p = parameters['arms']['HiFusion']
    score = max(float(standardize(top, p['top'])), float(standardize(peak, p['max'])))
    return hf, score
