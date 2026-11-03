"""Independent CPU replay of frozen local-view pooling artifacts; no encoder calls.

Covariances use explicit centered products, simplex weights use SLSQP, image
AUROC uses pair comparisons and AP uses tied score groups.  Pixel bootstrap is
recomputed from saved per-source histograms.  Optional GT checks are fixed,
post-seal numerical audits, never parameter fitting or candidate selection.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '2'
import numpy as np
from scipy.optimize import minimize

ARMS = ['single', 'score_mean', 'map_mean', 'median', 'max', 'zmean',
        'global_cov', 'global_image_cov', 'local_diag', 'local_cov',
        'support_shuffle', 'view_shuffle']
SIMPLE = ['score_mean', 'map_mean', 'median', 'max', 'zmean', 'global_cov',
          'global_image_cov', 'local_diag']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rng(key):
    return np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))


def independent_weights(x, diagonal=False):
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(axis=0)
    cov = centered.T @ centered / (len(x) - 1)
    diag = np.diag(np.diag(cov))
    ridge = max(np.trace(cov) / 4 * 1e-8, 1e-12)
    mat = (diag if diagonal else (cov + diag) / 2) + ridge * np.eye(4)
    scaled = mat / (np.trace(mat) / 4)
    if diagonal:
        u = 1 / np.diag(mat)
        u /= u.sum()
    else:
        result = minimize(lambda u: u @ scaled @ u, np.ones(4) / 4,
                          jac=lambda u: 2 * scaled @ u, method='SLSQP',
                          bounds=[(0, 1)] * 4,
                          constraints=[{'type': 'eq', 'fun': lambda u: u.sum() - 1,
                                        'jac': lambda u: np.ones(4)}],
                          options={'ftol': 1e-13, 'maxiter': 500})
        if not result.success:
            raise ValueError('INDEPENDENT_QP_FAILED: ' + result.message)
        u = result.x
    active = u > 1e-7
    objective = u @ scaled @ u
    grad = scaled @ u
    residual = max(float(np.max(np.abs(grad[active] - objective))),
                   float(max(0, np.max(objective - grad[~active]))) if (~active).any() else 0.)
    if residual > 3e-6:
        raise ValueError(('INDEPENDENT_KKT', residual))
    return .125 + .5 * u, residual


def image_score(grid, keep):
    values = np.zeros(keep.size, np.float64)
    values[keep.ravel()] = np.asarray(grid).ravel()[keep.ravel()]
    n = max(1, int(keep.size * .01))
    return float(np.partition(values, len(values) - n)[-n:].mean())


def rank_metrics(y, s):
    y = np.asarray(y, bool)
    s = np.asarray(s, float)
    pair = s[y, None] - s[~y][None, :]
    auc = float(np.mean((pair > 0) + .5 * (pair == 0)))
    total = y.sum()
    ap = 0.
    for value in np.unique(s):
        new = y[s == value].sum()
        if new:
            ap += new / total * y[s >= value].mean()
    return auc, float(ap)


def histogram_ap(pos, neg):
    pos = np.asarray(pos, np.float64)[..., ::-1]
    neg = np.asarray(neg, np.float64)[..., ::-1]
    tp = pos.cumsum(axis=-1)
    seen = (pos + neg).cumsum(axis=-1)
    precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
    return np.sum(precision * pos, axis=-1) / pos.sum(axis=-1)


def float_count_inputs(multiplicities, histogram):
    """Use BLAS only after proving all nonnegative integer sums fit float64.

    The total pixel count of any resample bounds every product, partial sum and
    final bin count.  Four fixed resamples also compare the BLAS outputs directly
    against the previous int64 multiplication, separately for each histogram.
    """
    mi = np.asarray(multiplicities, dtype=np.int64)
    hi = np.asarray(histogram, dtype=np.int64)
    assert np.array_equal(mi, multiplicities) and np.array_equal(hi, histogram)
    assert mi.ndim == hi.ndim == 2 and mi.shape[1] == hi.shape[0]
    assert (mi >= 0).all() and (hi >= 0).all()
    maximum_draws = max(sum(map(int, row)) for row in mi)
    maximum_source_pixels = max(sum(map(int, row)) for row in hi)
    exact_integer_upper_bound = maximum_draws * maximum_source_pixels
    assert exact_integer_upper_bound < 2 ** 53, ('FLOAT64_INTEGER_RANGE', exact_integer_upper_bound)
    mf, hf = mi.astype(np.float64), hi.astype(np.float64)
    fixed = [0, 501, 999, 1999]
    assert len(mi) == 2000
    reference = mi[fixed] @ hi
    replay = mf[fixed] @ hf
    assert np.array_equal(reference, replay), 'FLOAT64_INT64_COUNT_PARITY'
    return mf, hf, exact_integer_upper_bound


def render_independent(grid, hw):
    """Float64 separable half-pixel bilinear, independent of torch/OpenCV."""
    from scipy.ndimage import gaussian_filter
    source = np.asarray(grid, dtype=np.float64)
    ih, iw = source.shape
    oh, ow = map(int, hw)
    assert min(ih, iw, oh, ow) > 0 and np.isfinite(source).all()
    y = np.clip((np.arange(oh, dtype=np.float64) + .5) * (ih / oh) - .5, 0, ih - 1)
    x = np.clip((np.arange(ow, dtype=np.float64) + .5) * (iw / ow) - .5, 0, iw - 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, ih - 1), np.minimum(x0 + 1, iw - 1)
    wy, wx = y - y0, x - x0
    horizontal = source[:, x0] * (1 - wx) + source[:, x1] * wx
    interpolated = horizontal[y0] * (1 - wy[:, None]) + horizontal[y1] * wy[:, None]
    return gaussian_filter(interpolated, sigma=4)


def interpolation_roundoff_bound(grid):
    """Input-derived float32-versus-float64 rendering sensitivity bound.

    Assume IEEE round-to-nearest, finite input/no overflow, CPU half-pixel
    bilinear and the shared positive, normalized scipy Gaussian kernel.  Five
    float32 rounding operations cover scale/source-coordinate construction;
    the global neighbor differences give the bilinear coordinate Lipschitz
    constants.  Sixteen operations conservatively cover bilinear value work,
    float32 output and the two Gaussian axis-output roundings.  Gaussian
    smoothing is an L-infinity contraction.  A quantile is also 1-Lipschitz in
    L-infinity, so this pixel bound applies to the saved .999 quantile.  The
    subnormal allowance covers underflow.  This is a numerical implementation
    check, not a tolerance on scientific effect sizes or on calibrated labels.
    """
    source = np.asarray(grid, np.float64)
    assert source.ndim == 2 and np.isfinite(source).all()
    ih, iw = source.shape
    unit = np.finfo(np.float32).eps / 2
    gamma = lambda n: n * unit / (1 - n * unit)
    gy = float(np.max(np.abs(np.diff(source, axis=0)))) if ih > 1 else 0.
    gx = float(np.max(np.abs(np.diff(source, axis=1)))) if iw > 1 else 0.
    magnitude = float(np.max(np.abs(source)))
    coordinate = gamma(5) * ((ih + 1) * gy + (iw + 1) * gx)
    arithmetic = gamma(16) * magnitude
    underflow = 16 * float(np.nextafter(np.float32(0), np.float32(1)))
    return {'bound': coordinate + arithmetic + underflow,
            'coordinate_roundoff': coordinate, 'arithmetic_roundoff': arithmetic,
            'underflow_allowance': underflow, 'gradient_y': gy,
            'gradient_x': gx, 'scale': magnitude}


def render_producer_float32(grid, hw):
    """Exact producer-path replay only; separate from independent interpolation."""
    import torch
    from scipy.ndimage import gaussian_filter
    value = torch.from_numpy(np.asarray(grid, np.float32).copy())[None, None]
    return gaussian_filter(torch.nn.functional.interpolate(
        value, size=tuple(map(int, hw)), mode='bilinear', align_corners=False)[0, 0].numpy(), sigma=4)


def interpolation_self_test():
    """Synthetic-only cross-library boundary check; torch is an optional dep."""
    import torch
    from scipy.ndimage import gaussian_filter
    torch.set_num_threads(2)
    random = np.random.default_rng(326)
    results = []
    for source_shape, output_shape in [((2, 3), (31, 47)), ((32, 47), (1500, 1000)),
                                       ((1, 5), (7, 41)), ((53, 32), (640, 1000)),
                                       ((4, 4), (4, 4)), ((7, 9), (3, 5))]:
        for scale in [.001, 1., 100.]:
            grid = (random.random(source_shape) * scale).astype(np.float32)
            reference = render_independent(grid, output_shape)
            rendered = render_producer_float32(grid, output_shape)
            bound = interpolation_roundoff_bound(grid)
            error = float(np.max(np.abs(reference - rendered.astype(float))))
            quantile_error = abs(float(np.quantile(reference, .999)) - float(np.quantile(rendered, .999)))
            assert error <= bound['bound'] and quantile_error <= error + 8 * np.finfo(np.float64).eps * max(1, float(np.max(np.abs(reference))))
            results.append({'source_shape': source_shape, 'output_shape': output_shape,
                            'scale': scale, 'pixel_linf': error, 'quantile_error': quantile_error,
                            'bound': bound['bound'], 'error_bound_ratio': error / bound['bound']})
    print(json.dumps({'status': 'INTERPOLATION_SYNTHETIC_PASS', 'cases': results,
                      'new_encoder_forwards': 0, 'gt_decodes': 0}))


def self_test():
    w, residual = independent_weights(np.array([[1, 0, 0, 0], [-1, 0, 0, 0],
                                               [0, 2, 0, 0], [0, -2, 0, 0],
                                               [0, 0, 3, 0], [0, 0, -3, 0],
                                               [0, 0, 0, 4], [0, 0, 0, -4]]), True)
    assert np.isclose(w.sum(), 1) and w.min() >= .125
    auc, ap = rank_metrics([0, 1, 0, 1], [0, 1, 1, 2])
    assert auc == .875 and np.isclose(ap, 5 / 6)
    assert np.isclose(histogram_ap([0, 1, 1], [1, 1, 0]), ap)
    random = np.random.default_rng(613)
    multiplicities = np.array([np.bincount(np.r_[random.choice(12, 12), 12 + random.choice(12, 12)], minlength=24) for _ in range(2000)])
    positive = random.integers(0, 10000, size=(24, 129), dtype=np.int64)
    negative = random.integers(0, 100000, size=(24, 129), dtype=np.int64)
    mf, pf, pbound = float_count_inputs(multiplicities, positive)
    _, nf, nbound = float_count_inputs(multiplicities, negative)
    assert np.array_equal(multiplicities @ positive, mf @ pf)
    assert np.array_equal(multiplicities @ negative, mf @ nf)
    integer_ap = histogram_ap(multiplicities @ positive, multiplicities @ negative)
    floating_ap = histogram_ap(mf @ pf, mf @ nf)
    assert np.array_equal(integer_ap, floating_ap)
    assert np.array_equal(np.quantile(integer_ap, [.025, .975]), np.quantile(floating_ap, [.025, .975]))
    constant = np.full((3, 5), .25, dtype=np.float32)
    assert np.allclose(render_independent(constant, (11, 17)), .25, atol=1e-15, rtol=0)
    assert interpolation_roundoff_bound(constant)['coordinate_roundoff'] == 0
    print(json.dumps({'status': 'SELF_TEST_PASS', 'analytic_weights': w.tolist(),
                      'kkt': residual, 'tied_rank_auc': auc, 'tied_rank_ap': ap,
                      'blas_integer_parity_resamples': 2000,
                      'blas_integer_parity_bin_products': 2000 * 129 * 2,
                      'blas_pixel_count_bounds': [pbound, nbound],
                      'blas_AP_and_CI_exact_parity': True}))


def run(args):
    from sklearn.cluster import KMeans
    import torch
    torch.set_num_threads(2)
    started = time.monotonic()
    p = read(args.protocol)
    assert p['status'] == 'FROZEN'
    ph = sha(args.protocol)
    for folder, stage in [(args.cache, 'rebuild'), (args.scored, 'score'), (args.evaluation, 'evaluate')]:
        e = read(folder / 'execution.json')
        assert e['stage'] == stage and e['protocol_sha256'] == ph
        assert e['script_sha256'] == p['runner_sha256']
    cache_receipt = read(args.cache / 'receipt.json')
    assert cache_receipt['status'] == 'CACHE_REBUILT' and cache_receipt['forwards'] == 1272
    assert sha(args.cache / 'manifest.json') == cache_receipt['manifest_sha256']
    manifest = read(args.cache / 'manifest.json')
    assert len(manifest) == 224 and len({r['image'] for r in manifest}) == 224
    source_root = Path(p['source_root'])
    selection = read(source_root / 'research/outputs/p1_cpu_prep/selection_manifest.json')
    wanted = {}
    for c in p['classes']:
        spec = selection['classes'][c]
        ordered = sorted(spec['calibration'], key=lambda x: hashlib.sha256(x.encode()).hexdigest())
        for role, paths in [('fit', ordered[:16]), ('cal', ordered[16:]),
                            ('query', spec['queries']['normal'] + spec['queries']['anomaly'])]:
            for path in paths:
                wanted[path] = c, role
    assert {r['image']: (r['class_name'], r['role']) for r in manifest} == wanted
    old_scores = {(r['image'], r['seed'], r['rotation_k']): r['score']
                  for r in read(source_root / p['old_scores']) if r['gamma'] == 1.}
    seal = read(args.scored / 'seal.json')
    assert seal['status'] == 'SCORES_SEALED_BEFORE_GT'
    for name in ['parameters', 'scores', 'artifacts']:
        assert sha(args.scored / (name + '.json')) == seal[name + '_sha256']
    for r in manifest:
        assert sha(args.cache / r['file']) == r['sha256']
    for r in read(args.scored / 'artifacts.json'):
        assert sha(args.scored / r['file']) == r['sha256']
    er = read(args.evaluation / 'receipt.json')
    assert er['status'] == 'EVALUATED' and er['score_seal_sha256'] == sha(args.scored / 'seal.json')
    for name, digest in er['artifacts'].items():
        assert sha(args.evaluation / name) == digest
    scores = read(args.scored / 'scores.json')
    score_index = {(r['image'], r['seed'], r['arm']): r for r in scores}
    assert len(score_index) == len(scores) == 8064
    params = read(args.scored / 'parameters.json')
    max_errors = {'weights': 0., 'map': 0., 'score': 0., 'pixel_cal_q': 0., 'centroid': 0., 'kkt': 0., 'upstream_view_score': 0.}
    counts = {'fitted_weight_vectors': 0, 'maps': 0, 'scores': 0,
              'pixel_cal_quantiles': 0, 'support_permutations': 0,
              'image_metric_groups': 0, 'bootstrap_groups': 0, 'kmeans_replays': 0,
              'upstream_view_scores': 0, 'blas_int64_parity_resample_rows': 0}
    max_float_count_bound = 0
    max_quantile_bound_ratio = 0.
    max_quantile_bound = 0.
    max_pixel_interpolation_linf = 0.
    max_producer_quantile_error = 0.
    quantile_diagnostics = []
    fit_id_set = set()
    for c in p['classes']:
        crows = [r for r in manifest if r['class_name'] == c]
        fit = [r for r in crows if r['role'] == 'fit']
        assert len(fit) == 16 and params[c]['fit_sources'] == [r['image'] for r in fit]
        fit_id_set.update(r['image'] for r in fit)
        X, values, owners, image_values = [], [], [], []
        for j, r in enumerate(fit):
            with np.load(args.cache / r['file']) as z:
                select = rng('sample|' + r['image']).choice(np.flatnonzero(z['keep']), 64, replace=False)
                X.extend(z['features'][select].astype(float))
                # Independent explicit token-major gathering avoids production transpose.
                values.extend([z['views'].reshape(3, 4, -1)[:, :, ix] for ix in select])
                owners.extend([j] * 64)
                image_values.append([[image_score(v, z['keep']) for v in views] for views in z['views']])
        X, values, owners = np.asarray(X), np.asarray(values), np.asarray(owners)
        centers = np.asarray(params[c]['centers'])
        replay_kmeans = KMeans(n_clusters=8, n_init=1, random_state=0,
                              max_iter=100, algorithm='lloyd').fit(X)
        assert np.allclose(centers, replay_kmeans.cluster_centers_, atol=1e-12, rtol=0)
        counts['kmeans_replays'] += 1
        distances = np.sum(X * X, axis=1)[:, None] + np.sum(centers * centers, axis=1)[None] - 2 * X @ centers.T
        labels = np.argmin(distances, axis=1)
        for k in range(8):
            members = labels == k
            expected = {'tokens': int(members.sum()), 'sources': int(len(np.unique(owners[members])))}
            assert expected == params[c]['clusters'][k]
            if members.any():
                err = float(np.max(np.abs(X[members].mean(axis=0) - centers[k])))
                max_errors['centroid'] = max(max_errors['centroid'], err)
                # sklearn may stop by tolerance before an exact Lloyd fixed point.
                # Record that residual rather than falsely rejecting its frozen output.
        for si, seed in enumerate(p['seeds']):
            par = params[c]['per_seed'][si]
            generated = {}
            generated['global_cov'], kkt = independent_weights(values[:, si])
            max_errors['kkt'] = max(max_errors['kkt'], kkt)
            generated['global_image_cov'], kkt = independent_weights(np.asarray(image_values)[:, si])
            max_errors['kkt'] = max(max_errors['kkt'], kkt)
            generated['local_cov'], generated['local_diag'] = [], []
            for k in range(8):
                info = params[c]['clusters'][k]
                fallback = info['tokens'] < 32 or info['sources'] < 4
                assert fallback == par['fallback'][k]
                data = values[:, si] if fallback else values[labels == k, si]
                for key, diagonal in [('local_cov', False), ('local_diag', True)]:
                    w, kkt = independent_weights(data, diagonal)
                    generated[key].append(w)
                    max_errors['kkt'] = max(max_errors['kkt'], kkt)
            for key in generated:
                err = float(np.max(np.abs(np.asarray(generated[key]) - np.asarray(par[key]))))
                max_errors['weights'] = max(max_errors['weights'], err)
                assert err < 5e-6, (c, seed, key, err)
                counts['fitted_weight_vectors'] += len(generated[key]) if key.startswith('local') else 1
            assert np.allclose(par['median'], np.median(values[:, si], axis=0), atol=1e-12, rtol=0)
            iqr = np.maximum(np.percentile(values[:, si], 75, axis=0) - np.percentile(values[:, si], 25, axis=0), 1e-8)
            assert np.allclose(par['iqr'], iqr, atol=1e-12, rtol=0)
        for r in crows:
            with np.load(args.cache / r['file']) as z, np.load(args.scored / r['file']) as dest:
                keep = z['keep'].astype(bool)
                feat = z['features'].astype(float)
                d = np.sum(feat * feat, axis=1)[:, None] + np.sum(centers * centers, axis=1)[None] - 2 * feat @ centers.T
                cl = d.argmin(axis=1)
                assert np.array_equal(cl, dest['cluster']) and np.array_equal(keep, dest['keep'])
                ids = np.flatnonzero(keep)
                perm = rng('shuffle|' + r['image']).permutation(len(ids))
                for si, seed in enumerate(p['seeds']):
                    par = params[c]['per_seed'][si]
                    raw = z['views'][si].astype(float)
                    for vi, grid in enumerate(raw):
                        error = abs(image_score(grid, keep) - old_scores[r['image'], seed, vi])
                        max_errors['upstream_view_score'] = max(max_errors['upstream_view_score'], error)
                        assert error <= 2e-5
                        counts['upstream_view_scores'] += 1
                    w = np.asarray(par['local_cov'])[cl].T.reshape(raw.shape)
                    wd = np.asarray(par['local_diag'])[cl].T.reshape(raw.shape)
                    assert np.allclose(dest['weights'][si], w, atol=3e-8, rtol=0)
                    shuffled = w.reshape(4, -1).copy()
                    for position, source in zip(ids, ids[perm]):
                        shuffled[:, position] = w.reshape(4, -1)[:, source]
                    shuffled = shuffled.reshape(w.shape)
                    counts['support_permutations'] += 1
                    maps = {'single': raw[0], 'score_mean': raw[0], 'map_mean': sum(raw) / 4,
                            'median': np.median(raw, axis=0), 'max': np.max(raw, axis=0),
                            'zmean': np.maximum((raw - np.asarray(par['median'])[:, None, None]) / np.asarray(par['iqr'])[:, None, None], 0).mean(axis=0),
                            'global_cov': sum(raw[v] * par['global_cov'][v] for v in range(4)),
                            'global_image_cov': sum(raw[v] * par['global_image_cov'][v] for v in range(4)),
                            'local_cov': sum(raw[v] * w[v] for v in range(4)),
                            'local_diag': sum(raw[v] * wd[v] for v in range(4)),
                            'support_shuffle': sum(raw[v] * shuffled[v] for v in range(4)),
                            'view_shuffle': sum(raw[v] * w[(v - 1) % 4] for v in range(4))}
                    for ai, arm in enumerate(ARMS):
                        masked = np.where(keep, maps[arm], 0).astype(np.float32)
                        error = float(np.max(np.abs(masked - dest['maps'][si, ai])))
                        max_errors['map'] = max(max_errors['map'], error)
                        assert error < 2e-7, ('MAP_REPLAY', r['image'], seed, arm, error)
                        expected = np.mean([image_score(v, keep) for v in raw]) if arm == 'score_mean' else image_score(maps[arm], keep)
                        actual = score_index[r['image'], seed, arm]
                        error = abs(expected - actual['score'])
                        max_errors['score'] = max(max_errors['score'], error)
                        assert error < 1e-12
                        if r['role'] == 'cal':
                            audit_grid = dest['maps'][si, ai]
                            independent = render_independent(audit_grid, z['original_hw'])
                            producer_replay = render_producer_float32(audit_grid, z['original_hw'])
                            q = float(np.quantile(independent, .999))
                            producer_q = float(np.quantile(producer_replay, .999))
                            producer_error = abs(producer_q - actual['pixel_cal_q999'])
                            assert producer_error == 0, ('PRODUCER_CAL_QUANTILE_REPLAY', r['image'], seed, arm, producer_error)
                            max_producer_quantile_error = max(max_producer_quantile_error, producer_error)
                            error = abs(q - actual['pixel_cal_q999'])
                            max_errors['pixel_cal_q'] = max(max_errors['pixel_cal_q'], error)
                            bound = interpolation_roundoff_bound(audit_grid)
                            pixel_linf = float(np.max(np.abs(independent - producer_replay.astype(float))))
                            assert pixel_linf <= bound['bound'], ('PIXEL_INTERPOLATION_ROUNDOFF_BOUND', r['image'], seed, arm, pixel_linf, bound)
                            quantile_float64_allowance = 8 * np.finfo(np.float64).eps * max(1, bound['scale'])
                            assert error <= pixel_linf + quantile_float64_allowance, ('QUANTILE_LIPSCHITZ', error, pixel_linf)
                            max_pixel_interpolation_linf = max(max_pixel_interpolation_linf, pixel_linf)
                            assert error <= bound['bound'], ('PIXEL_QUANTILE_ROUNDOFF_BOUND', r['image'], seed, arm, error, bound)
                            ratio = error / bound['bound']
                            max_quantile_bound_ratio = max(max_quantile_bound_ratio, ratio)
                            max_quantile_bound = max(max_quantile_bound, bound['bound'])
                            quantile_diagnostics.append({'image': r['image'], 'seed': seed, 'arm': arm,
                                                         'difference': error, 'pixel_linf': pixel_linf,
                                                         'producer_quantile_replay_error': producer_error,
                                                         'error_bound_ratio': ratio, **bound})
                            counts['pixel_cal_quantiles'] += 1
                        counts['maps'] += 1
                        counts['scores'] += 1
        print('AUDIT_MAPS', c, round(time.monotonic() - started, 1), flush=True)
    # No query/calibration source was used to fit clustering or covariance.
    assert not fit_id_set.intersection(r['image'] for r in manifest if r['role'] != 'fit')
    metrics = read(args.evaluation / 'metrics.json')
    summary = read(args.evaluation / 'summary.json')
    decision_rows = read(args.evaluation / 'decisions.json')
    di = {(r['image'], r['seed'], r['arm']): r for r in decision_rows}
    boot = {}
    max_metric_error = 0.
    for c in p['classes']:
        query = [r for r in manifest if r['class_name'] == c and r['role'] == 'query']
        assert len(query) == 24
        rrng = rng('bootstrap|' + c)
        multiplicities = np.array([np.bincount(np.r_[rrng.choice(12, 12), 12 + rrng.choice(12, 12)], minlength=24) for _ in range(2000)], dtype=np.int64)
        for seed in p['seeds']:
            for arm in ARMS:
                key = c, seed, arm
                m = next(r for r in metrics if (r['class_name'], r['seed'], r['arm']) == key)
                rows = [di[r['image'], seed, arm] for r in query]
                y = np.asarray([r['label'] for r in rows], bool)
                assert not y[:12].any() and y[12:].all()
                s = np.asarray([score_index[r['image'], seed, arm]['score'] for r in query])
                cal = [r for r in scores if r['class_name'] == c and r['seed'] == seed and r['arm'] == arm and r['role'] == 'cal']
                threshold = max(r['score'] for r in cal)
                pred = s > threshold
                auc, ap = rank_metrics(y, s)
                recomputed = {'image_auroc': auc, 'image_ap': ap, 'fpr': pred[~y].mean(), 'recall': pred[y].mean()}
                for k, value in recomputed.items():
                    error = abs(float(value) - m[k])
                    max_metric_error = max(max_metric_error, error)
                    assert error < 1e-12, (key, k, error)
                assert all(r['decision'] == bool(v) and r['threshold'] == threshold for r, v in zip(rows, pred))
                assert m['fp'] == int(pred[~y].sum()) and m['fn'] == int((~pred[y]).sum())
                assert m['small_components'] == sum(r['small_components'] for r in rows)
                assert m['small_hits'] == sum(r['small_hits'] for r in rows)
                assert m['small_joint_hits'] == sum(r['small_joint_hits'] for r in rows)
                assert all(r['small_joint_hits'] == r['small_hits'] * int(r['decision']) for r in rows)
                counts['image_metric_groups'] += 1
                with np.load(args.evaluation / f'hist_{c}_{seed}_{arm}.npz') as h:
                    float_multiplicities, positive, positive_bound = float_count_inputs(multiplicities, h['positive'])
                    _, negative, negative_bound = float_count_inputs(multiplicities, h['negative'])
                    assert positive_bound + negative_bound < 2 ** 53
                    max_float_count_bound = max(max_float_count_bound, positive_bound + negative_bound)
                    counts['blas_int64_parity_resample_rows'] += 4 * 2
                    values = np.empty(2000)
                    for offset in range(0, 2000, 50):
                        values[offset:offset + 50] = histogram_ap(float_multiplicities[offset:offset + 50] @ positive,
                                                                 float_multiplicities[offset:offset + 50] @ negative)
                    assert abs(float(histogram_ap(positive.sum(0), negative.sum(0))) - m['pixel_ap']) <= .001
                    boot[key] = values
                counts['bootstrap_groups'] += 1
        print('AUDIT_METRICS', c, round(time.monotonic() - started, 1), flush=True)
    for arm in ARMS:
        for key, actual in summary['macro'][arm].items():
            values = [r for r in metrics if r['arm'] == arm]
            if key == 'small_joint_rate':
                den = sum(r['small_components'] for r in values)
                expected = sum(r['small_joint_hits'] for r in values) / den if den else None
            else:
                expected = np.mean([r[key] for r in values])
            assert actual is None and expected is None or abs(actual - expected) < 1e-12
    bm = {a: np.mean([boot[c, s, a] for c in p['classes'] for s in p['seeds']], axis=0) for a in ARMS}
    for arm, actual in summary['contrasts'].items():
        delta = bm['local_cov'] - bm[arm]
        assert np.allclose(np.quantile(delta, [.025, .975]), actual['ci95'], atol=1e-12, rtol=0)
        if arm in SIMPLE:
            assert np.allclose(np.quantile(delta, [.05 / 16, 1 - .05 / 16]), actual['simultaneous_ci95'], atol=1e-12, rtol=0)
        assert abs(summary['macro']['local_cov']['pixel_ap'] - summary['macro'][arm]['pixel_ap'] - actual['delta']) < 1e-12
    numeric = read(args.evaluation / 'numeric.json')
    numerical_band = {a: float(np.mean([max(r['pixel_ap_histogram_delta'], r['pixel_ap_exact_subset_delta']) + r['bootstrap_ap_delta']
                                       for r in numeric if r['arm'] == a])) for a in ARMS}
    def classify(interval, band):
        if interval[0] > band:
            return 'SUPPORTED_CONDITIONAL_DEVELOPMENT'
        if interval[1] < -band:
            return 'NO_POSITIVE_EFFECT_SUPPORTED'
        if interval[0] > 0 or interval[1] < 0:
            return 'NUMERICALLY_UNCERTAIN'
        return 'UNCERTAIN'
    con = summary['contrasts']
    dec = summary['decision']
    for a, row in con.items():
        band = numerical_band['local_cov'] + numerical_band[a]
        assert abs(row['empirical_numerical_band'] - band) < 1e-12
        if a in SIMPLE:
            assert dec['strong_control_gain'][a] == classify(row['simultaneous_ci95'], band)
    for field, arm in [('primary_gain', 'map_mean'), ('mechanism_global', 'global_cov'),
                       ('mechanism_shuffle', 'support_shuffle')]:
        assert dec[field] == classify(con[arm]['ci95'], con[arm]['empirical_numerical_band'])
    expected_stop = con['map_mean']['delta'] < -con['map_mean']['empirical_numerical_band'] and (
        con['global_cov']['delta'] < -con['global_cov']['empirical_numerical_band'] or
        con['support_shuffle']['delta'] < -con['support_shuffle']['empirical_numerical_band'])
    assert dec['fixed_version_stop'] == expected_stop
    assert dec['baseline_replacement'] == 'NOT_ESTABLISHED_EXPOSED_FOUR_CLASS_PILOT'
    best = max(SIMPLE, key=lambda a: summary['macro'][a]['pixel_ap'])
    assert dec['strongest_simple_pixel_ap_arm'] == best
    assert dec['priority_flag'] == (con[best]['delta'] >= .01 and sum(v > 0 for v in con[best]['seed_deltas']) >= 2)
    for a in SIMPLE:
        trade = dec['tradeoffs'][a]
        for k in ['aupro_005', 'recall', 'fpr', 'small_joint_rate']:
            expected = None if summary['macro'][a][k] is None else summary['macro']['local_cov'][k] - summary['macro'][a][k]
            assert expected is None and trade[k] is None or abs(expected - trade[k]) < 1e-12
        protection = (trade['aupro_005'] >= -.005 and trade['recall'] >= -1 / 48
                      and trade['fpr'] <= 1 / 48 and (trade['small_joint_rate'] is None or trade['small_joint_rate'] >= -.02))
        assert trade['practical_protection'] == protection
    assert dec['replacement_candidate_screen'] == all(con[a]['delta'] > 0 and dec['tradeoffs'][a]['practical_protection'] for a in SIMPLE)
    result = {'status': 'INDEPENDENT_CPU_AUDIT_PASS', 'protocol_sha256': ph,
              'audit_script_sha256': sha(__file__), 'scoring_seal_sha256': sha(args.scored / 'seal.json'),
              'evaluation_receipt_sha256': sha(args.evaluation / 'receipt.json'),
              'counts': counts, 'max_errors': max_errors, 'max_image_metric_error': max_metric_error,
              'elapsed_seconds': time.monotonic() - started, 'new_encoder_forwards': 0,
              'gt_decodes': 0,
              'pixel_calibration_audit': {
                  'implementation': 'independent float64 separable half-pixel bilinear + shared scipy Gaussian',
                  'criterion': 'quantile difference <= gamma5*((H+1)*max_neighbor_y+(W+1)*max_neighbor_x)+gamma16*maxabs+16*float32_min_subnormal; gamma_n=n*u/(1-n*u),u=eps32/2',
                  'maximum_input_derived_bound': max_quantile_bound,
                  'maximum_error_bound_ratio': max_quantile_bound_ratio,
                  'maximum_pixel_interpolation_linf': max_pixel_interpolation_linf,
                  'maximum_producer_quantile_replay_error': max_producer_quantile_error,
                  'additional_checks': 'Every saved calibration q replays exactly via producer float32 path; independent pixel L-infinity error <= analytic bound; quantile error <= actual pixel L-infinity error plus8eps64*max(1,inputscale).',
                  'largest_ratio_cases': sorted(quantile_diagnostics, key=lambda x: x['error_bound_ratio'], reverse=True)[:12],
                  'previous_failed_audit_sha256': '3d8a79c0be03b57d2e3cf43de85efc8a4532ecc7473be0e6edd92166c8a61514',
                  'previous_failure': 'audit01: capsules Normal/184.JPG seed43 zmean, OpenCV-vs-torch .999 quantile difference 3.4527778627335692e-6 exceeded fixed3e-6. Failed output preserved.',
                  'change_reason': 'Fixed absolute cross-library tolerance ignored score scale and coordinate-gradient roundoff. Replace with independently derived per-input sensitivity bound, validated on18 synthetic shape/scale cases. No production map, fit, threshold, scientific gate or result changed.'},
              'bootstrap_matmul': {'implementation': 'float64 BLAS, nonnegative integer exact-range proof',
                                   'max_total_pixel_count_bound': max_float_count_bound,
                                   'required_strict_bound': 2 ** 53,
                                   'fixed_int64_parity_resamples_per_group': [0, 501, 999, 1999],
                                   'previous_audit_script_sha256': '2c563d737659153160f1f3cf4d3e2c18193978711a3daafdc77c6d7ce731febe',
                                   'change_reason': 'Explicit exact-range guard and fixed int64 parity for fast BLAS count products; no formula, draws, AP or CI changes.'},
              'limitations': ['No encoder or raw GT replay; pixel histograms retain producer provenance.',
                              'KMeans replay uses same sklearn implementation; assignments and centroid residuals independently inspected.',
                              'Native pixel calibration uses independent float64 half-pixel bilinear vs producer PyTorch float32; Gaussian library shared and finite-rounding assumptions explicitly bounded.',
                              'Conditional bootstrap formula independently replayed; does not establish independent confirmation.']}
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
    print(json.dumps(result, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--interpolation-self-test', action='store_true')
    for name in ['protocol', 'cache', 'scored', 'evaluation', 'output']:
        parser.add_argument('--' + name, type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.interpolation_self_test:
        interpolation_self_test()
        return
    if not all(getattr(args, name) for name in ['protocol', 'cache', 'scored', 'evaluation', 'output']):
        parser.error('All five path arguments are required for artifact audit')
    try:
        run(args)
    except Exception as exc:
        if not args.output.exists():
            with args.output.open('x') as f:
                json.dump({'status': 'AUDIT_FAILED', 'error': f'{type(exc).__name__}: {exc}',
                           'new_encoder_forwards': 0, 'audit_script_sha256': sha(__file__)}, f, indent=2)
        raise


if __name__ == '__main__':
    main()
