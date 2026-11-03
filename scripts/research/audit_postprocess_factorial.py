"""Independent CPU audit of the frozen mask x sigma factorial.

Usage: python audit_postprocess_factorial.py --protocol PATH --run RUNROOT
       --producer FROZEN_RUNNER --output NEW_JSON
No producer imports, encoder, GPU, parameter selection, or repeated exact sorting.
Rendering intentionally shares torch bilinear and scipy Gaussian implementations;
component identities use OpenCV SAUF, image ranks pairwise comparisons, histogram
metrics independent descending integration. --selftest needs no experiment data.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import cv2
import numpy as np
import torch
from PIL import Image
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter

torch.set_num_threads(2)
cv2.setNumThreads(2)
ARMS = ['mask_s4', 'mask_s0', 'raw_s4', 'raw_s0']
PIXEL = ['pixel_ap', 'pixel_auroc', 'aupro_005', 'aupro_030']
COUNTS = ['small_components', 'small_hits', 'small_joint_hits', 'full_joint_hits']
MACRO = PIXEL + ['normal_fp_area', 'small_hit_rate', 'small_joint_rate', 'full_joint_rate', 'image_auroc', 'image_ap', 'full_recall', 'full_fpr']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


class Checker:
    def __init__(self):
        self.fields = 0
        self.max_error = 0.

    def compare(self, expected, actual, name='', tolerance=1e-12):
        self.fields += 1
        if isinstance(expected, dict):
            assert set(expected) == set(actual), (name, 'KEYS', set(expected) ^ set(actual))
            for key in expected:
                self.compare(expected[key], actual[key], name + '/' + str(key), tolerance)
        elif isinstance(expected, (list, tuple)):
            assert len(expected) == len(actual), (name, 'LENGTH')
            for i, (a, b) in enumerate(zip(expected, actual)):
                self.compare(a, b, name + '/' + str(i), tolerance)
        elif isinstance(expected, (float, np.floating)):
            delta = abs(float(expected) - float(actual))
            assert math.isfinite(delta) and delta <= tolerance, (name, expected, actual, delta, tolerance)
            self.max_error = max(self.max_error, delta)
        else:
            assert expected == actual, (name, expected, actual)


def index(rows, keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    assert len(result) == len(rows), ('DUPLICATE', keys)
    return result


def render(grid, shape, sigma):
    tensor = torch.as_tensor(np.array(grid, dtype=np.float32, copy=True)).reshape(1, 1, *grid.shape)
    output = torch.nn.functional.interpolate(tensor, tuple(map(int, shape)), mode='bilinear', align_corners=False).numpy()[0, 0]
    return gaussian_filter(output, sigma, mode='reflect', truncate=4.) if sigma else output


def mean_grid(views, keep, masked):
    grid = np.add.reduce(views.astype(np.float64), axis=0) / 4
    if masked:
        grid = grid.copy()
        grid[~keep.astype(bool)] = 0.
    return grid


def top_score(grid):
    flat = grid.ravel()
    k = max(1, len(flat) // 100)
    return float(np.sort(np.partition(flat, len(flat) - k)[-k:]).mean())


def components(gt):
    """SAUF gives row-major 8-connected labels, matching canonical scan order."""
    n, cc, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        gt.astype(np.uint8), 8, cv2.CV_32S, cv2.CCL_WU)
    area = stats[:, cv2.CC_STAT_AREA]
    boxes = [[int(s[1]), int(s[0]), int(s[1] + s[3]), int(s[0] + s[2])] for s in stats]
    small = [k for k in range(1, n) if area[k] * (448 / min(gt.shape)) ** 2 <= 196]
    return cc, area, boxes, small, n - 1


def rank_metrics(y, scores):
    pos, neg = scores[y], scores[~y]
    pair = pos[:, None] - neg[None, :]
    auc = float((np.count_nonzero(pair > 0) + .5 * np.count_nonzero(pair == 0)) / pair.size)
    ap = sum(np.count_nonzero(pos == t) / len(pos) * np.count_nonzero(pos >= t) / np.count_nonzero(scores >= t) for t in np.unique(pos))
    return dict(image_auroc=auc, image_ap=float(ap))


def hist_metrics(pos, neg, mass, regions):
    # Keep all bins; empty bins make zero-width segments and change no integral.
    p = pos[::-1].astype(np.float64)
    tp = np.cumsum(p)
    fp = np.cumsum(neg[::-1], dtype=np.float64)
    valid = tp + fp > 0
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=valid)
    x = np.r_[0., fp / fp[-1]]
    recall = np.r_[0., tp / tp[-1]]
    pro = np.r_[0., np.cumsum(mass[::-1], dtype=np.float64) / regions]

    def partial_area(limit):
        # Preserve vertical jumps, terminate the polyline at interpolated limit.
        right = np.searchsorted(x, limit, side='right')
        xx, yy = x[:right], pro[:right]
        if xx[-1] < limit:
            endpoint = yy[-1] + (pro[right] - yy[-1]) * (limit - xx[-1]) / (x[right] - xx[-1])
            xx = np.r_[xx, limit]
            yy = np.r_[yy, endpoint]
        return float(trapezoid(yy, xx) / limit)

    return dict(pixel_ap=float(np.dot(p, precision) / tp[-1]), pixel_auroc=float(trapezoid(recall, x)),
                aupro_005=partial_area(.05), aupro_030=partial_area(.30))


def histogram(maps, gtdata, bins, lo, hi):
    pos = np.zeros(bins, np.int64)
    neg = np.zeros(bins, np.int64)
    mass = np.zeros(bins)
    regions = 0
    scale = (bins - 1) / (hi - lo) if hi > lo else 0.
    for m, (g, cc, areas, _, _, n) in zip(maps, gtdata):
        quantized = np.clip(((m.astype(np.float64) - lo) * scale).astype(np.int64), 0, bins - 1)
        pos += np.bincount(quantized[g], minlength=bins)
        neg += np.bincount(quantized[~g], minlength=bins)
        if n:
            mass += np.bincount(quantized[g], weights=1 / areas[cc[g]], minlength=bins)
        regions += n
    return pos, neg, mass, regions


def audit(args):
    started = time.monotonic()
    checker = Checker()
    p = read(args.protocol)
    assert p['status'] == 'FROZEN' and p['arms'] == ARMS
    assert sha(args.producer) == p['runner_sha256']
    old, upstream = Path(p['old_run']), Path(p['upstream_source'])
    raw, prepared, evaluated = old / 'rebuild01', args.run / 'prepare01', args.run / 'evaluate01'
    input_hashes = {str(args.protocol): sha(args.protocol), str(args.producer): sha(args.producer)}

    def verify(path, expected):
        actual = sha(path)
        assert actual == expected, ('HASH', str(path), expected, actual)
        input_hashes[str(path)] = actual

    def budget():
        assert time.monotonic() - started < p['resources']['audit_seconds'], 'AUDIT_TIME_CAP'
        assert not torch.cuda.is_initialized()

    for prefix, field in [(old, 'old_inputs'), (upstream, 'upstream_inputs')]:
        for rel, value in p[field].items():
            verify(prefix / rel, value)
    rows = read(raw / 'manifest.json')
    assert len(rows) == len({r['image'] for r in rows}) == 224
    selection = read(upstream / 'research/outputs/p1_cpu_prep/selection_manifest.json')
    samples = {r['image']: r for r in selection['samples']}
    prepared_files = {r['source_path']: r for r in read(upstream / 'research/outputs/p1_cpu_prep/prepared_files.json')['files']}
    for r in rows:
        verify(raw / r['file'], r['sha256'])
        with np.load(raw / r['file']) as z:
            assert z['views'].shape == (3, 4, *z['keep'].shape)
            assert tuple(z['grid_hw']) == z['keep'].shape and len(z['original_hw']) == 2
            assert np.isfinite(z['views']).all() and np.all(z['views'] >= 0)
    preflight = read(args.run / 'preflight02/receipt.json')
    seal = read(prepared / 'seal.json')
    receipt = read(evaluated / 'receipt.json')
    assert preflight['status'] == 'CACHE_AND_SOURCE_HASH_PASS'
    assert seal['status'] == 'CALIBRATION_AND_SCORES_SEALED_BEFORE_GT_DECODE'
    assert receipt['status'] == 'COMPLETE_DESCRIPTIVE_FACTORIAL'
    for record in [preflight, seal, receipt]:
        assert record['protocol_sha256'] == sha(args.protocol)
        assert record['runner_sha256'] == p['runner_sha256']
        assert record['model_forwards'] == 0 and record['gpu_used'] is False
    for record in [preflight, seal]:
        assert record['cache_manifest_sha256'] == sha(raw / 'manifest.json')
    assert seal['gt_decodes'] == 0 and receipt['gt_decodes'] == 48
    assert preflight['arrays'] == 224 and preflight['unique_rgb'] == 271 and preflight['gt_files_hashed_not_decoded'] == 48
    verify(prepared / 'scores.json', seal['scores_sha256'])
    verify(prepared / 'thresholds.json', seal['thresholds_sha256'])
    verify(prepared / 'seal.json', receipt['prepare_seal_sha256'])
    for rel, value in receipt['output_sha256'].items():
        verify(evaluated / rel, value)
    for im, value in preflight['rgb_sha256'].items():
        verify(upstream / prepared_files[im]['local_path'], value)
        assert value == prepared_files[im]['sha256']
    for im, value in preflight['gt_sha256'].items():
        verify(upstream / 'data/visa_p1/raw' / im, value)
        assert value == prepared_files[im]['sha256']
    input_hashes[str(args.run / 'preflight02/receipt.json')] = sha(args.run / 'preflight02/receipt.json')
    input_hashes[str(evaluated / 'receipt.json')] = sha(evaluated / 'receipt.json')
    oldscores = index([r for r in read(old / 'score01/scores.json') if r['arm'] == 'map_mean'], ['image', 'seed'])
    olddec = index([r for r in read(old / 'evaluate01/decisions.json') if r['arm'] == 'map_mean'], ['image', 'seed'])
    oldmetrics = index([r for r in read(old / 'evaluate01/metrics.json') if r['arm'] == 'map_mean'], ['class_name', 'seed'])
    scores = index(read(prepared / 'scores.json'), ['image', 'seed', 'arm'])
    thresholds = index(read(prepared / 'thresholds.json'), ['class_name', 'seed', 'arm'])
    assert len(scores) == 1920 and len(thresholds) == 48
    rebuilt = []
    qcount = scalar_checks = cal_mono = 0
    for r in rows:
        if r['role'] not in ['cal', 'query']:
            continue
        with np.load(raw / r['file']) as z:
            for si, seed in enumerate(p['seeds']):
                masked_maps = {}
                for arm in ARMS:
                    masked, sigma = arm.startswith('mask'), int(arm[-1])
                    grid = mean_grid(z['views'][si], z['keep'], masked)
                    score = top_score(grid)
                    q = None
                    if masked:
                        assert score == oldscores[r['image'], seed]['score']
                        scalar_checks += 1
                    if r['role'] == 'cal':
                        m = render(grid, z['original_hw'], sigma)
                        q = float(np.quantile(m, .999))
                        qcount += 1
                        if masked:
                            masked_maps[sigma] = m
                        else:
                            assert np.all(m >= masked_maps[sigma])
                            cal_mono += 1
                        if arm == 'mask_s4':
                            assert q == oldscores[r['image'], seed]['pixel_cal_q999']
                            scalar_checks += 1
                    expected = dict(image=r['image'], class_name=r['class_name'], role=r['role'], seed=seed, arm=arm, score=score, pixel_q999=q)
                    checker.compare(expected, scores[r['image'], seed, arm], 'scores', tolerance=0.)
                    rebuilt.append(expected)
        budget()
    for key, tau in thresholds.items():
        c, seed, arm = key
        cal = [r for r in rebuilt if (r['class_name'], r['seed'], r['arm'], r['role']) == (c, seed, arm, 'cal')]
        assert len(cal) == 16
        checker.compare(dict(class_name=c, seed=seed, arm=arm, image=max(r['score'] for r in cal), pixel=max(r['pixel_q999'] for r in cal)), tau, 'thresholds', tolerance=0.)
        partner = arm.replace('_s4', '_s0')
        assert tau['image'] == thresholds[c, seed, partner]['image']
    for r in rebuilt:
        assert r['score'] == scores[r['image'], r['seed'], r['arm'].replace('_s4', '_s0')]['score']
    assert qcount == 768 and scalar_checks == seal['baseline_scalar_checks'] == 1152
    assert cal_mono == seal['calibration_monotonic_maps'] == 384
    print('AUDIT_PREPARE_PASS', round(time.monotonic() - started, 2), flush=True)

    reported_metrics = index(read(evaluated / 'metrics.json'), ['class_name', 'seed', 'arm', 'mode'])
    reported_observations = index(read(evaluated / 'observations.json'), ['image', 'seed', 'arm', 'mode'])
    reported_numeric = index(read(evaluated / 'numeric.json'), ['class_name', 'seed', 'arm'])
    assert len(reported_metrics) == 96 and len(reported_observations) == 2304 and len(reported_numeric) == 48
    identities, gt_identities, results, parity = [], [], [], []
    component_rows = query_mono = hist_groups = 0
    for c in p['classes']:
        rr = [r for r in rows if r['class_name'] == c and r['role'] == 'query']
        assert len(rr) == 24
        arrays, shapes, gtdata = [], [], []
        y = np.array([samples[r['image']]['label'] == 'anomaly' for r in rr])
        assert not y[:12].any() and y[12:].all()
        for r in rr:
            with np.load(raw / r['file']) as z:
                arrays.append((z['views'].copy(), z['keep'].copy()))
                shapes.append(tuple(z['original_hw']))
            mask = samples[r['image']]['mask']
            if mask:
                path = upstream / 'data/visa_p1/raw' / mask
                verify(path, prepared_files[mask]['sha256'])
                with Image.open(path) as img:
                    g = np.asarray(img.convert('L')) > 0
                gt_identities.append(dict(image=r['image'], mask=mask, sha256=sha(path)))
            else:
                g = np.zeros(shapes[-1], bool)
            assert g.shape == shapes[-1]
            cc, areas, boxes, small, n = components(g)
            gtdata.append((g, cc, areas, boxes, small, n))
            identities.extend(dict(image=r['image'], class_name=c, component=k, area=int(areas[k]), bbox_yx=boxes[k]) for k in small)
        for si, seed in enumerate(p['seeds']):
            base_dec = np.array([bool(olddec[r['image'], seed]['decision']) for r in rr])
            base_tau = thresholds[c, seed, 'mask_s4']['pixel']
            for arm in ARMS:
                masked, sigma = arm.startswith('mask'), int(arm[-1])
                maps = [render(mean_grid(a[0][si], a[1], masked), shape, sigma) for a, shape in zip(arrays, shapes)]
                if not masked:
                    for a, shape, m in zip(arrays, shapes, maps):
                        assert np.all(m >= render(mean_grid(a[0][si], a[1], True), shape, sigma))
                        query_mono += 1
                lo, hi = min(float(m.min()) for m in maps), max(float(m.max()) for m in maps)
                h = histogram(maps, gtdata, 131072, lo, hi)
                with np.load(evaluated / f'hist_{c}_{seed}_{arm}.npz') as stored:
                    assert float(stored['lo']) == lo and float(stored['hi']) == hi
                    assert np.array_equal(h[0], stored['positive']) and np.array_equal(h[1], stored['negative'])
                    assert h[3] == int(stored['regions'])
                    assert np.max(np.abs(h[2] - stored['region_mass'])) <= 1e-12
                hm = hist_metrics(*h)
                low = hist_metrics(*histogram(maps, gtdata, 65536, lo, hi))
                numeric = reported_numeric[c, seed, arm]
                for key in PIXEL:
                    checker.compare(abs(hm[key] - low[key]), numeric['per_metric'][key]['hist_delta'], 'hist_delta')
                checker.compare(max(v['hist_delta'] for v in numeric['per_metric'].values()), numeric['hist_delta'], 'hist_delta_max')
                checker.compare(max(v['subset_exact_delta'] for v in numeric['per_metric'].values()), numeric['subset_exact_delta'], 'subset_delta_max')
                uncertain = [key for key in PIXEL if max(numeric['per_metric'][key].values()) > .001]
                assert uncertain == numeric['uncertain_metrics'] and bool(uncertain) == numeric['numeric_uncertain']
                hist_groups += 1
                tau = thresholds[c, seed, arm]
                ss = np.array([scores[r['image'], seed, arm]['score'] for r in rr])
                full = ss > tau['image']
                if masked:
                    assert np.array_equal(full, base_dec)
                ranks = rank_metrics(y, ss)
                # Extract each small region once per map; reuse for both thresholds.
                regions_data = []
                for m, (_, cc, areas, boxes, small, _) in zip(maps, gtdata):
                    dd = {}
                    for k in small:
                        y0, x0, y1, x1 = boxes[k]
                        v = m[y0:y1, x0:x1][cc[y0:y1, x0:x1] == k]
                        assert len(v) == areas[k]
                        dd[k] = (v, float(v.max()), float(v.mean()))
                    regions_data.append(dd)
                for mode in ['frozen', 'recalibrated']:
                    pt = base_tau if mode == 'frozen' else tau['pixel']
                    expected_components, obs = [], []
                    for i, (r, m, dd) in enumerate(zip(rr, maps, regions_data)):
                        hits = 0
                        for k, (v, peak, mean) in dd.items():
                            coverage = np.count_nonzero(v > pt) / len(v)
                            hit = coverage >= .1
                            hits += int(hit)
                            expected_components.append(dict(image=r['image'], class_name=c, seed=seed, arm=arm, mode=mode, component=k, coverage=coverage, peak=peak, mean=mean, hit=hit, joint=bool(hit and base_dec[i]), full_joint=bool(hit and full[i])))
                        row = dict(image=r['image'], class_name=c, seed=seed, arm=arm, mode=mode, label=int(y[i]), pixel_threshold=pt,
                                   normal_fp_fraction=np.count_nonzero(m > pt) / m.size if not y[i] else None,
                                   small_components=len(dd), small_hits=hits, small_joint_hits=hits * int(base_dec[i]), full_joint_hits=hits * int(full[i]),
                                   fixed_image_decision=bool(base_dec[i]), full_image_decision=bool(full[i]), score=float(ss[i]), image_threshold=tau['image'])
                        checker.compare(row, reported_observations[r['image'], seed, arm, mode], 'observation')
                        obs.append(row)
                        if arm == 'mask_s4':
                            assert hits == olddec[r['image'], seed]['small_hits']
                            assert row['small_joint_hits'] == olddec[r['image'], seed]['small_joint_hits']
                    checker.compare(expected_components, read(evaluated / f'components_{c}_{seed}_{arm}_{mode}.json'), 'components')
                    component_rows += len(expected_components)
                    counts = {key: sum(row[key] for row in obs) for key in COUNTS}
                    normal_fp = [row['normal_fp_fraction'] for row in obs if not row['label']]
                    result = dict(class_name=c, seed=seed, arm=arm, mode=mode, pixel_threshold=pt,
                                  normal_fp_area=float(np.mean(normal_fp)), normal_fp_area_max=max(normal_fp), **counts,
                                  small_hit_rate=counts['small_hits'] / counts['small_components'], small_joint_rate=counts['small_joint_hits'] / counts['small_components'],
                                  full_joint_rate=counts['full_joint_hits'] / counts['small_components'], **ranks,
                                  full_recall=float(full[y].mean()), full_fpr=float(full[~y].mean()), **hm)
                    checker.compare(result, reported_metrics[c, seed, arm, mode], 'metric')
                    results.append(result)
                if arm == 'mask_s4':
                    previous = oldmetrics[c, seed]
                    error = max(abs(hm[k] - previous[k]) for k in PIXEL)
                    assert error <= 1e-12 and tau['pixel'] == previous['pixel_threshold']
                    parity.append(dict(class_name=c, seed=seed, max_metric_error=error))
                budget()
                print('AUDITED_GROUP', c, seed, arm, round(time.monotonic() - started, 2), flush=True)
    checker.compare(identities, read(evaluated / 'component_identity.json'), 'component_identity')
    checker.compare(gt_identities, read(evaluated / 'gt_identity.json'), 'gt_identity')
    checker.compare(parity, read(evaluated / 'baseline_parity.json'), 'baseline_parity')
    summaries = []
    for arm in ARMS:
        for mode in ['frozen', 'recalibrated']:
            group = [r for r in results if r['arm'] == arm and r['mode'] == mode]
            assert len(group) == 12
            summaries.append(dict(arm=arm, mode=mode, macro={k: float(np.mean([r[k] for r in group])) for k in MACRO}, normal_fp_area_max=max(r['normal_fp_area_max'] for r in group), component_event_totals={k: sum(r[k] for r in group) for k in COUNTS}))
    checker.compare(summaries, read(evaluated / 'summary.json'), 'summary')
    assert len(identities) == 78 and len(gt_identities) == 48 and component_rows == 1872
    assert hist_groups == 48 and query_mono == receipt['query_mask_monotonic_maps'] == 576
    assert receipt['baseline_metric_groups'] == 12
    assert receipt['numeric_uncertain_groups'] == sum(r['numeric_uncertain'] for r in reported_numeric.values())
    budget()
    return dict(status='PASS', elapsed_seconds=time.monotonic() - started, auditor_sha256=sha(__file__), input_sha256=input_hashes,
                checks=dict(scores=1920, calibration_quantiles=qcount, thresholds=48, cache_arrays=224, histogram_groups=48, metrics=96, summaries=8, observations=2304, component_rows=component_rows, component_source_ids=78, gt_images=48, baseline_groups=12, cal_monotonic_maps=cal_mono, query_monotonic_maps=query_mono, compared_fields=checker.fields, max_numeric_error=checker.max_error),
                model_forwards=0, gpu_used=False, cpu_threads=2,
                limitations=['Shares torch CPU bilinear and scipy Gaussian rendering libraries; not an independent interpolation-library replication.', 'Rebuilds 65k/131k histograms and independently integrates metrics; producer exact-subset sorts are hash-bound and consistency-checked, not repeated.', 'Exploratory exposed-development data; auditing numerical integrity does not establish efficacy or baseline replacement.'])


def selftest():
    from scipy.ndimage import label as scipy_label
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(1729)
    checks = 0
    for _ in range(40):
        g = rng.random((35, 47)) < .2
        cc, areas, boxes, small, n = components(g)
        expected, en = scipy_label(g, np.ones((3, 3)))
        assert np.array_equal(cc, expected) and n == en
        for k in range(1, n + 1):
            assert np.count_nonzero(cc == k) == areas[k]
        y = np.array([False] * 12 + [True] * 12)
        s = rng.integers(0, 8, 24).astype(float)
        got = rank_metrics(y, s)
        assert abs(got['image_auroc'] - roc_auc_score(y, s)) < 1e-14
        assert abs(got['image_ap'] - average_precision_score(y, s)) < 1e-14
        m = rng.integers(0, 9, g.shape).astype(np.float32)
        hp, hn, hm, nr = histogram([m], [(g, cc, areas, boxes, small, n)], 9, 0, 8)
        out = hist_metrics(hp, hn, hm, nr)
        assert abs(out['pixel_ap'] - average_precision_score(g.ravel(), m.ravel())) < 1e-14
        assert abs(out['pixel_auroc'] - roc_auc_score(g.ravel(), m.ravel())) < 1e-14
        # Dense tied-threshold region recall polyline, independent of histogram.
        fpr, pro = [0.], [0.]
        for threshold in range(8, -1, -1):
            selected = m >= threshold
            fpr.append(np.count_nonzero(selected & ~g) / np.count_nonzero(~g))
            pro.append(sum(np.count_nonzero(selected & (cc == k)) / areas[k] for k in range(1, n + 1)) / n)
        for limit, key in [(.05, 'aupro_005'), (.3, 'aupro_030')]:
            total = 0.
            for j in range(len(fpr) - 1):
                left, right = fpr[j], fpr[j + 1]
                if right <= left or left >= limit:
                    continue
                width = min(right, limit) - left
                end = pro[j] + (pro[j + 1] - pro[j]) * width / (right - left)
                total += width * (pro[j] + end) / 2
            assert abs(out[key] - total / limit) < 1e-12
        checks += 1
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status='SELFTEST_PASS', random_cases=checks, model_forwards=0, gpu_used=False)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol', type=Path)
    ap.add_argument('--run', type=Path)
    ap.add_argument('--producer', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    assert all([args.protocol, args.run, args.producer, args.output])
    assert not args.output.exists(), 'REFUSE_OUTPUT_OVERWRITE'
    try:
        result = audit(args)
    except Exception as error:
        with args.output.open('x') as handle:
            json.dump(dict(status='AUDIT_FAILURE', error=repr(error), auditor_sha256=sha(__file__), model_forwards=0, gpu_used=False), handle, indent=2)
        raise
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
    print(json.dumps({k: v for k, v in result.items() if k != 'input_sha256'}), flush=True)


if __name__ == '__main__':
    main()
