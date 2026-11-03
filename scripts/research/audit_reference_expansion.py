#!/usr/bin/env python3
"""Independent, CPU-only replay of sealed reference-expansion analysis.

Does not import the reconstruction or analysis implementation. Writes one new
JSON receipt, never overwriting a prior receipt. Run --self-test before auditing.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

TOL = 2e-5
SCALAR_ATOL = 1e-12
AREA_ATOL = 1e-7  # INTER_AREA uses rounded spatial coefficients.
INTERPOLATION_ATOL = 1e-7  # FP32 linear-resize rounding across CPU platforms.


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def table(path):
    with (gzip.open if str(path).endswith('.gz') else open)(path, 'rt', newline='') as f:
        return list(csv.DictReader(f))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def weighted(values, weights):
    denominator = math.fsum(float(x) for x in np.ravel(weights))
    if not denominator:
        return None
    return math.fsum(float(x) * float(w) for x, w in zip(np.ravel(values), np.ravel(weights))) / denominator


def ordering(values):
    flat = np.ravel(values)
    return sorted(range(len(flat)), key=lambda i: (-float(flat[i]), i))


def fractional_accounting(a, b, fractions):
    x, y, f = a.ravel(), b.ravel(), fractions.ravel()
    orders = {4: ordering(x), 8: ordering(y)}
    selected = {k: orders[k][:10] for k in (4, 8)}
    average = lambda z, ids: math.fsum(float(z[i]) for i in ids) / 10
    s4, s8 = average(x, selected[4]), average(y, selected[8])
    fixed = average(y - x, selected[4])
    migration = average(y, selected[8]) - average(y, selected[4])
    result = dict(score4_rebuilt=s4, score8_rebuilt=s8, fixed_T4_change=fixed,
                  top_migration=migration, top_overlap=len(set(selected[4]) & set(selected[8])),
                  T4_ids=selected[4], T8_ids=selected[8], decomposition_residual=s8 - s4 - fixed - migration)
    for name, weights in [('gt_fraction', f), ('outside_fraction', 1 - f)]:
        result[name + '_contribution4'] = average(x * weights, selected[4])
        result[name + '_contribution8'] = average(y * weights, selected[8])
        result[name + '_fixed_change'] = average((y - x) * weights, selected[4])
        result[name + '_migration'] = average(y * weights, selected[8]) - average(y * weights, selected[4])
    for k, values in [(4, x), (8, y)]:
        result[f'top{k}_boundary_exact_tie'] = bool(values[orders[k][9]] == values[orders[k][10]])
    return result, {k: float((x if k == 4 else y)[orders[k][9]] - (x if k == 4 else y)[orders[k][10]]) for k in (4, 8)}


def area_integral(mask):
    """Exact piecewise-constant pixel-area integration to 32x32, without resize."""
    h, w = mask.shape
    pixels = mask.astype(np.float64)
    integral = np.pad(pixels.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    values = np.zeros((33, 33), np.float64)
    for row, yy in enumerate(np.linspace(0, h, 33)):
        iy = min(int(yy), h)
        fy = yy - iy
        for col, xx in enumerate(np.linspace(0, w, 33)):
            ix = min(int(xx), w)
            fx = xx - ix
            value = integral[iy, ix]
            if ix < w:
                value += fx * (integral[iy, ix + 1] - integral[iy, ix])
            if iy < h:
                value += fy * (integral[iy + 1, ix] - integral[iy, ix])
            if ix < w and iy < h:
                value += fx * fy * pixels[iy, ix]
            values[row, col] = value
    return np.diff(np.diff(values, axis=0), axis=1) / ((h / 32) * (w / 32))


def connected(mask):
    # SAUF uses row-major component numbering; independent of SciPy label.
    count, ids = cv2.connectedComponentsWithAlgorithm(mask.astype(np.uint8), 8, cv2.CV_32S, cv2.CCL_SAUF)
    return ids, count - 1


def match_source(case, a, k, token):
    candidates = a['distances_by_ref'][:k, token]
    ref = min(range(k), key=lambda i: (float(candidates[i]), i))
    index = int(a['indices_by_ref'][ref, token])
    rotation, patch = divmod(index, 1024)
    row, col = divmod(patch, 32)
    return dict(reference_index=ref, reference=case['references'][ref], angle=case['angles'][rotation],
                patch_row=row, patch_col=col, distance=float(candidates[ref]))


class Checks:
    def __init__(self):
        self.count = Counter()
        self.max_error = Counter()
        self.native_peak_exceedances = []

    def compare(self, actual, expected, scope, atol=SCALAR_ATOL):
        if isinstance(expected, (dict, list)):
            if isinstance(actual, str):
                actual = json.loads(actual)
            require(type(actual) is type(expected), f'{scope}: container type')
            require(len(actual) == len(expected), f'{scope}: container length')
            for key in expected if isinstance(expected, dict) else range(len(expected)):
                self.compare(actual[key], expected[key], scope, atol)
            return
        if expected is None:
            require(actual in ('', None), f'{scope}: expected absent')
        elif isinstance(expected, (bool, np.bool_)):
            require(actual is bool(expected) or actual == str(bool(expected)), f'{scope}: boolean differs')
        elif isinstance(expected, (int, np.integer)):
            require(int(actual) == expected, f'{scope}: integer differs')
        elif isinstance(expected, (float, np.floating)):
            error = abs(float(actual) - float(expected))
            self.max_error[scope] = max(self.max_error[scope], error)
            require(math.isfinite(float(actual)) and error <= atol, f'{scope}: float error {error}')
        else:
            require(actual == expected, f'{scope}: string differs')
        self.count[scope] += 1

    def row(self, actual, expected, scope):
        for key, value in expected.items():
            require(key in actual, f'{scope}: missing {key}')
            native_peak = scope == 'component_metrics' and expected.get('space') == 'native' and key in ('peak4', 'peak8')
            if native_peak and abs(float(actual[key]) - value) > INTERPOLATION_ATOL:
                require(math.isfinite(float(actual[key])), 'Nonfinite reported native peak')
                error = abs(float(actual[key]) - value)
                self.max_error['component_metrics_native_peak'] = max(self.max_error['component_metrics_native_peak'], error)
                self.count['component_metrics_native_peak'] += 1
                self.native_peak_exceedances.append({k: expected[k] for k in ('key', 'image', 'seed', 'space', 'component_id')} |
                    dict(field=key, reported=float(actual[key]), independent=float(value), absolute_error=error,
                         tolerance=INTERPOLATION_ATOL, status='EXCEEDS_TOLERANCE'))
                continue
            self.compare(actual[key], value, scope + '_native_peak' if native_peak else scope,
                         INTERPOLATION_ATOL if native_peak else SCALAR_ATOL)


def case_values(case, a):
    result = {name: case[name] for name in ('key', 'image', 'class_name', 'seed', 'label', 'transition')}
    result.update({name: case[name] for name in ('threshold4', 'threshold8', 'map_threshold4', 'map_threshold8')})
    fractions, keep = a['gt_frac32'], a['keep']
    decomposition, gaps = fractional_accounting(a['d4'], a['d8'], fractions)
    result.update(decomposition)
    result.update(gt_pixels448=int(a['gt448'].sum()), gt_pixels_native=int(a['gt_native'].sum()),
                  gt_token_count=int(np.count_nonzero(fractions)), gt_fraction_sum=float(fractions.sum()),
                  gt448_fraction_sum=float(a['gt448'].sum()) / 196,
                  native_gt_lost_at448=bool(a['gt_native'].any() and not a['gt448'].any()),
                  keep_gt_fraction=weighted(keep, fractions))
    near = {}
    for k in (4, 8):
        s = result[f'score{k}_rebuilt']
        result[f'score{k}_historical'] = case[f'score{k}_historical']
        result[f'score{k}_parity_error'] = abs(s - case[f'score{k}_historical'])
        result[f'image_alarm{k}'] = s > case[f'threshold{k}']
        for name, weights in [('gt', fractions), ('outside', 1 - fractions)]:
            for ending in ['', '_pre']:
                result[f'{name}_mean{k}{ending}'] = weighted(a[f'd{k}{ending}'], weights)
        for j in (4, 8):
            result[f'image{k}_eta{j}_alarm'] = s > case[f'threshold{j}']
            field = f'map{k}_eta{j}'
            eta = case[f'map_threshold{j}']
            positive = np.greater(a[f'map{k}'], eta)
            gt_count = int(a['gt448'].sum())
            hit_count = int(np.count_nonzero(positive & a['gt448']))
            result[field + '_anyhit'] = hit_count > 0
            result[field + '_coverage'] = hit_count / gt_count if gt_count else None
            result[field + '_positive_pixels'] = int(positive.sum())
            offset = a[f'map{k}'].astype(np.float64) - eta
            peak_margin = float(offset[a['gt448']].max()) if gt_count else None
            near[field] = dict(gt_peak_minus_threshold=peak_margin,
                               anyhit_numerically_sensitive=peak_margin is not None and abs(peak_margin) <= TOL,
                               near_threshold_gt_pixels=int(np.count_nonzero((np.abs(offset) <= TOL) & a['gt448'])),
                               near_threshold_all_pixels=int(np.count_nonzero(np.abs(offset) <= TOL)),
                               numpy_float32_vs_float64_count_difference=int(positive.sum()) - int((offset > 0).sum()))
    result['score_change'] = result['score8_rebuilt'] - result['score4_rebuilt']
    result['threshold_change'] = case['threshold8'] - case['threshold4']
    result['margin_change'] = result['score_change'] - result['threshold_change']
    for ending in ['', '_pre']:
        change = a['d8' + ending] - a['d4' + ending]
        result['monotonic_max_increase' + ending] = max(0., float(change.max()))
        result['monotonic_violations' + ending] = int(np.count_nonzero(change > TOL))
    inside = result['gt_mean4'] is not None and result['gt_mean4'] - result['gt_mean8'] > TOL
    outside = result['outside_mean4'] - result['outside_mean8'] > TOL
    result['descriptive_label'] = ('both' if inside and outside else 'gt_fraction_weakening_only' if inside else
                                   'outside_fraction_cooling_only' if outside else 'unknown')
    old, new = a['distances_by_ref'][:4].min(0), a['distances_by_ref'][4:].min(0)
    for name, values in [('new_winner', a['winner8'].ravel() >= 4), ('near_tie', abs(old - new) <= TOL), ('new_strict', old - new > TOL)]:
        for suffix, weights in [('gt_token_proportion', fractions > 0), ('gt_area_weighted', fractions), ('kept_gt_area_weighted', fractions * keep)]:
            result[name + '_' + suffix] = weighted(values, weights.ravel())
    if fractions.any():
        ids = [i for i in range(1024) if fractions.ravel()[i] > 0]
        token = min(ids, key=lambda i: (-float(a['d4'].ravel()[i]), i))
        result.update(strongest_gt_token_row=token // 32, strongest_gt_token_col=token % 32,
                      strongest_gt_token_fraction=float(fractions.ravel()[token]), strongest_gt_token_kept=bool(keep.ravel()[token]),
                      strongest_gt_token_source4=match_source(case, a, 4, token), strongest_gt_token_source8=match_source(case, a, 8, token))
    return result, dict(key=case['key'], image=case['image'], seed=case['seed'], label=case['label'], transition=case['transition'], top_boundary_gaps=gaps, maps=near)


def components(case, a):
    records = []
    for space in ('448', 'native'):
        gt = a['gt448'] if space == '448' else a['gt_native']
        ids, count = connected(gt)
        maps = {k: a[f'map{k}'] if space == '448' else cv2.resize(a[f'map{k}'], (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR) for k in (4, 8)}
        for number in range(1, count + 1):
            mask = ids == number
            record = {name: case[name] for name in ('key', 'class_name', 'image', 'seed', 'transition')}
            record.update(space=space, component_id=number, pixels=int(mask.sum()))
            if space == 'native':
                record['visible_after_nearest448'] = bool(np.asarray(Image.fromarray(mask).resize((448, 448), Image.Resampling.NEAREST)).any())
            for k in (4, 8):
                record[f'peak{k}'] = float(maps[k][mask].max())
                for j in (4, 8):
                    hits = int(np.count_nonzero(maps[k][mask] > case[f'map_threshold{j}']))
                    record[f'map{k}_eta{j}_anyhit'] = hits > 0
                    record[f'map{k}_eta{j}_coverage'] = hits / record['pixels']
            records.append(record)
    return records


def audit(args):
    start = time.monotonic()
    root, bundle_path, analysis = args.root.resolve(), args.bundle.resolve(), args.analysis_dir.resolve()
    original_project = args.original_project_root.resolve() if args.original_project_root else root
    protocol, bundle, summary = load(args.protocol), load(bundle_path), load(analysis / 'summary.json')
    checks = Checks()
    require(bundle['status'] == 'PASS' and summary['status'] == 'COMPLETE', 'Incomplete inputs')
    require(digest(args.protocol) == bundle['protocol_sha256'], 'Protocol SHA mismatch')
    require(digest(bundle_path) == summary['bundle_sha256'], 'Bundle SHA mismatch')
    source_checks = {}
    for group in ('input_sha256', 'implementation_sha256', 'original_source_sha256'):
        for path, expected in protocol[group].items():
            actual = digest((original_project if group == 'original_source_sha256' else root) / path)
            require(actual == expected, f'Source hash mismatch: {path}')
            source_checks[path] = actual
    require(digest(root / 'scripts/research/analyze_reference_expansion.py') == summary['source_sha256'], 'Analysis source SHA mismatch')
    for name, expected in summary['output_sha256'].items():
        require(digest(analysis / name) == expected, f'Analysis output SHA mismatch: {name}')
    sealed_cases = {(x['image'], x['seed']): x for x in protocol['cases']}
    require(len(sealed_cases) == len(bundle['cases']) == 125, 'Cohort size or duplicate identity')
    case_csv = {x['key']: x for x in table(analysis / 'case_metrics.csv')}
    component_csv = {(x['key'], x['space'], int(x['component_id'])): x for x in table(analysis / 'component_metrics.csv')}
    require(len(case_csv) == 125, 'Case CSV uniqueness')
    historical = {(x['configuration'], x['image']): x for x in table(root / 'research/outputs/course_p1p2/tables/per_image_predictions.csv.gz')}
    manifest = load(root / 'research/outputs/course_p1p2/manifest.json')
    rows, parts, sensitivity, inputs = [], [], [], []
    maximum = Counter()
    for c in bundle['cases']:
        identity = (c['image'], c['seed'])
        require(identity in sealed_cases, 'Unexpected bundle case')
        checks.row(c, sealed_cases[identity], 'case_identity')
        expected_key = hashlib.sha256((c['image'] + '|' + str(c['seed'])).encode()).hexdigest()[:20]
        require(c['key'] == expected_key and c['key'] in case_csv, 'Case key mismatch')
        require(c['references'] == manifest['classes'][c['class_name']]['references'][str(c['seed'])]['8'], 'Reference identity mismatch')
        require(c['references'][:4] == manifest['classes'][c['class_name']]['references'][str(c['seed'])]['4'], 'Non-nested references')
        require(c['angles'] == list(range(0, 360, 45)), 'Rotation order')
        path = (bundle_path.parent / c['npz']).resolve()
        require(bundle_path.parent in path.parents, 'NPZ outside bundle directory')
        value = digest(path)
        require(value == c['npz_sha256'] == summary['input_npz'][c['key']]['sha256'], 'Case NPZ hash mismatch')
        inputs.append(dict(key=c['key'], sha256=value))
        with np.load(path, allow_pickle=False) as z:
            a = {name: z[name] for name in z.files}
        require(all(np.isfinite(x).all() for x in a.values()), 'Nonfinite array')
        require(a['distances_by_ref'].shape == a['indices_by_ref'].shape == (8, 1024), 'Reference matrix shape')
        require(a['gt_native'].dtype == a['gt448'].dtype == a['keep'].dtype == np.bool_, 'Binary array type')
        require(np.all((0 <= a['indices_by_ref']) & (a['indices_by_ref'] < 8192)), 'Reference token range')
        require(np.array_equal(a['gt448'], np.asarray(Image.fromarray(a['gt_native']).resize((448, 448), Image.Resampling.NEAREST))), 'GT nearest projection')
        area_error = float(np.abs(a['gt_frac32'] - area_integral(a['gt_native'])).max())
        maximum['independent_area_integral_error'] = max(maximum['independent_area_integral_error'], area_error)
        require(area_error <= AREA_ATOL, 'GT fraction independent area integration')
        if not c['label']:
            require(not a['gt_native'].any(), 'Normal case has GT')
        for k in (4, 8):
            ds = a['distances_by_ref'][:k]
            require(np.array_equal(a[f'winner{k}'].ravel(), ds.argmin(0)), 'Winner first-min tie rule')
            require(np.array_equal(a[f'd{k}_pre'].ravel(), ds.min(0)), 'Unmasked minimum mismatch')
            require(np.array_equal(a[f'd{k}'], np.where(a['keep'], a[f'd{k}_pre'], 0)), 'Mask application mismatch')
            if args.check_map_projection:
                from scipy.ndimage import gaussian_filter
                rebuilt = gaussian_filter(cv2.resize(a[f'd{k}'], (448, 448), interpolation=cv2.INTER_LINEAR), sigma=4).astype(np.float32)
                error = float(np.abs(rebuilt.astype(np.float64) - a[f'map{k}']).max())
                maximum['saved_distance_to_saved_map_error'] = max(maximum['saved_distance_to_saved_map_error'], error)
                require(error <= SCALAR_ATOL, 'Saved distance-to-map projection mismatch')
                checks.count['saved_distance_to_saved_map'] += 1
        values, numeric = case_values(c, a)
        checks.row(case_csv[c['key']], values, 'case_metrics')
        for k in (4, 8):
            old = historical[f'ad_common448_k{k}_s{c["seed"]}', c['image']]
            checks.row(c, {f'threshold{k}': float(old['threshold']), f'map_threshold{k}': float(old['map_threshold']), f'score{k}_historical': float(old['score'])}, 'historical_binding')
            require(c['class_name'] == old['class_name'] and c['label'] == int(old['label']), 'Historical label identity')
            require(values[f'image_alarm{k}'] == bool(int(old['prediction'])), 'Historical decision mismatch')
            error = abs(values[f'score{k}_rebuilt'] - float(old['score']))
            maximum['historical_score_error'] = max(maximum['historical_score_error'], error)
            require(error <= TOL, 'Historical score tolerance')
            count = round(float(old['thresholded_pixel_fraction']) * 448 * 448)
            difference = abs(values[f'map{k}_eta{k}_positive_pixels'] - count)
            maximum['historical_pixel_count_difference'] = max(maximum['historical_pixel_count_difference'], difference)
            require(difference <= numeric['maps'][f'map{k}_eta{k}']['near_threshold_all_pixels'], 'Historical pixel count bound')
            require(abs(float(a['gt448'].mean()) - float(old['gt_fraction'])) <= SCALAR_ATOL, 'Historical GT fraction')
            checks.count['historical_decisions_scores_pixelcounts'] += 1
        for part in components(c, a):
            index = (c['key'], part['space'], part['component_id'])
            require(index in component_csv, 'Missing component CSV record')
            checks.row(component_csv[index], part, 'component_metrics')
            parts.append(part)
        require(values['monotonic_violations'] == values['monotonic_violations_pre'] == 0, 'Nested distance monotonicity')
        rows.append(values)
        sensitivity.append(numeric)
    require(len(parts) == len(component_csv), 'Extra/missing component records')
    transitions = sorted({x['transition'] for x in rows})
    classes = sorted({x['class_name'] for x in rows})
    spatial = {t: dict(n=sum(x['transition'] == t for x in rows),
                       K4_no_GT_hit=sum(x['transition'] == t and x['label'] and not x['map4_eta4_anyhit'] for x in rows),
                       K4_GT_hit_to_K8_loss_own_thresholds=sum(x['transition'] == t and x['map4_eta4_anyhit'] and not x['map8_eta8_anyhit'] for x in rows),
                       K4_GT_hit_to_K8_loss_fixed_eta4=sum(x['transition'] == t and x['map4_eta4_anyhit'] and not x['map8_eta4_anyhit'] for x in rows)) for t in transitions}
    expected_summary = dict(case_count=len(rows), unique_images=len({x['image'] for x in rows}),
                            transition_counts=dict(Counter(x['transition'] for x in rows)), class_counts=dict(Counter(x['class_name'] for x in rows)),
                            component_counts=dict(Counter(x['space'] for x in parts)), descriptive_counts=dict(Counter(x['descriptive_label'] for x in rows)),
                            class_transition_counts={cl: {t: sum(x['class_name'] == cl and x['transition'] == t for x in rows) for t in transitions} for cl in classes},
                            transition_spatial_counts=spatial)
    checks.row(summary, expected_summary, 'summary')
    numeric_by_key = {x['key']: x for x in sensitivity}
    losses = [x for x in rows if x['transition'] == 'TP_to_FN']
    hit_losses = [x for x in losses if x['map4_eta4_anyhit'] and not x['map8_eta8_anyhit']]
    no_original_hit = [x for x in losses if not x['map4_eta4_anyhit']]
    focus = []
    for x in hit_losses:
        n = numeric_by_key[x['key']]
        focus.append({k: x[k] for k in ('key', 'image', 'seed', 'class_name')} | dict(top_boundary_gaps=n['top_boundary_gaps'], map_checks=n['maps']))
    separated = {}
    for label_value, name in [(0, 'normal'), (1, 'anomalous')]:
        selected = [x for x in rows if x['label'] == label_value]
        near = [x for x in sensitivity if x['label'] == label_value]
        separated[name] = dict(records=len(selected), unique_images=len({x['image'] for x in selected}),
                               descriptive_counts=dict(Counter(x['descriptive_label'] for x in selected)),
                               near_top_boundary_records={str(k): sum(x['top_boundary_gaps'][k] <= TOL for x in near) for k in (4, 8)},
                               exact_top_boundary_records={str(k): sum(x['top_boundary_gaps'][k] == 0 for x in near) for k in (4, 8)},
                               near_hit_records={f'map{k}_eta{j}': sum(x['maps'][f'map{k}_eta{j}']['anyhit_numerically_sensitive'] for x in near) for k in (4, 8) for j in (4, 8)})
    return dict(status='PRIMARY_COUNTS_VERIFIED_WITH_NATIVE_PEAK_DISCREPANCY' if checks.native_peak_exceedances else 'PASS',
                utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-start,
                independence='Independent implementation by another agent of the same AI system; not a human review. No producer/analyzer imports.',
                method='Python stable index sort and math.fsum score accounting; summed-area GT integration; OpenCV SAUF 8-connectivity versus producer SciPy labeling; direct saved-map threshold comparisons. Shared PIL nearest and OpenCV linear interpolation primitives.',
                command=sys.argv, local_versions=dict(python=platform.python_version(), machine=platform.machine(), numpy=np.__version__, cv2=cv2.__version__),
                original_project_root=str(original_project),
                audit_source_sha256=digest(__file__), protocol_sha256=digest(args.protocol), bundle_sha256=digest(bundle_path),
                analysis_summary_sha256=digest(analysis / 'summary.json'), source_hashes=source_checks, input_npz_sha256=inputs,
                checked_values=dict(checks.count), maximum_errors=dict(checks.max_error) | dict(maximum),
                map_projection_check=dict(requested=args.check_map_projection, maps_checked=checks.count['saved_distance_to_saved_map'],
                    scope='Saved masked32 distances -> OpenCV bilinear448 -> SciPy Gaussian sigma4 -> FP32 export. This binds reconstructed arrays internally; it is not historical map parity.'),
                tolerances=dict(scalar=SCALAR_ATOL, independent_gt_area=AREA_ATOL, native_interpolation_peak=INTERPOLATION_ATOL, historical_score_and_sensitivity=TOL),
                audit_engineering_history=[dict(initial_attempt='FAILED_BEFORE_RECEIPT_WRITE',
                    initial_attempt_host='local_Mac_arm64',
                    initial_audit_source_sha256='de41c7264fd60ec7a929846e4a5df8e040dd1dfbab9beb7a0bb0c8047e0d6ea5',
                    field='a60c477f2101202af62c/native/component1/peak8', reported=0.20304721593856812,
                    independent=0.2030472308397293, absolute_error=1.4901161193847656e-08,
                    original_audit_tolerance=SCALAR_ATOL,
                    timing='Post-first-audit numerical engineering correction, approved before the second audit. Protocol tolerances are unchanged.',
                    tolerance_basis='1e-7 is below one FP32 epsilon at unit magnitude (1.1920929e-7); it is an engineering screen, not a proved interpolation bound. Only resized peak comparisons use it; actual excesses are retained, not admitted by raising the threshold.',
                    resolution='FP32 cross-platform linear interpolation peak tolerance set to 1e-7 only. All hit/coverage comparisons remain unchanged; no producer or scientific result edited.'),
                    dict(initial_attempt='SECOND_ATTEMPT_FAILED_BEFORE_RECEIPT_WRITE',
                         initial_attempt_host='local_Mac_arm64',
                         initial_audit_source_sha256='68df2cb4817bf65def7d9e0512bfa5688850abb5b7c09674984a3a884265cc5b',
                         field='11dcc6e1e5566bba5df7/native/component2/peak4', reported=0.17602303624153137,
                         independent=0.17602315545082092, absolute_error=1.1920928955078125e-07,
                         original_audit_tolerance=INTERPOLATION_ATOL,
                         resolution='Keep the 1e-7 criterion. Record every excess as a qualified numerical discrepancy while independently verifying all remaining fields; never report unconditional PASS if excesses remain.'),
                    dict(initial_attempt='SERVER_SOURCE_PATH_PREFLIGHT_FAILED_BEFORE_NUMERICAL_CHECKS',
                         initial_audit_source_sha256='fa3f0a09697a6402534ec34572c5b79472e13326206f17ad2686903f182fbd06',
                         error='FileNotFoundError: source/scripts/p1/run_diagnostic.py',
                         resolution='Added explicit original-project-root for original_source_sha256, separate from the frozen input/implementation snapshot. No numerical formulas or tolerances changed; previous local receipt and uploaded source retained.')],
                native_peak_exceedances=checks.native_peak_exceedances,
                recomputed_summary=expected_summary, separated_normal_anomalous=separated,
                own_threshold_hit_losses=focus, original_no_gt_hit_ids=[{k: x[k] for k in ('key', 'image', 'seed', 'class_name')} for x in no_original_hit],
                top_boundary_near_tie_ids=[{k: x[k] for k in ('key', 'image', 'seed', 'label', 'transition', 'top_boundary_gaps')} for x in sensitivity if min(x['top_boundary_gaps'].values()) <= TOL],
                anyhit_near_threshold_ids=[x for x in sensitivity if any(v['anyhit_numerically_sensitive'] for v in x['maps'].values())],
                limitations=['No original maps or per-pixel original keep available; scalar and pixel-count parity cannot establish historical spatial parity.',
                             'Historical CSV lacks mask_kept_fraction; 250 remote-sidecar SHA/keep-fraction checks remain producer evidence, not independently rerun locally.',
                             'Winning reference/rotation/token identities are checked against saved distance matrices; query/reference embeddings were not reloaded to recompute cosine products.',
                             'Native GT arrays are internally checked against nearest448 and area32; original RGB/GT byte verification is the producer preflight, not repeated here.',
                             'GT fractional allocation is geometric accounting, not token purity or defect causality. All selected cases are exposed development.',
                             'Forward count, elapsed GPU time, and GPU peak are bundle telemetry, not independently measured by this CPU replay.'])


def self_test():
    x, y, f = np.zeros((32, 32)), np.zeros((32, 32)), np.zeros((32, 32))
    x.ravel()[:10], y.ravel()[:10], y.ravel()[10:20], f.ravel()[:5] = 4, 1, 2, 1
    result, gaps = fractional_accounting(x, y, f)
    require(result['fixed_T4_change'] == -3 and result['top_migration'] == 1 and result['score8_rebuilt'] - result['score4_rebuilt'] == -2, 'Migration fixture')
    require(result['gt_fraction_fixed_change'] == -1.5 and result['gt_fraction_migration'] == -.5, 'Weighted migration fixture')
    require(result['T8_ids'] == list(range(10, 20)) and gaps[4] == 4, 'Stable ties fixture')
    require(weighted(np.ones(3), np.zeros(3)) is None, 'Empty weighting fixture')
    require(connected(np.eye(3, dtype=bool))[1] == 1, 'Eight-connectivity fixture')
    thin = np.zeros((900, 800), bool); thin[0, 0] = True
    exact = area_integral(thin)
    require(abs(exact.sum() - 1024 / 720000) < 1e-14 and exact[0, 0] > 0, 'Tiny native GT area fixture')
    require(np.allclose(area_integral(np.ones((59, 71), bool)), 1, atol=1e-12), 'Full area fixture')
    c = Checks(); c.compare('False', False, 'bool'); c.compare('[1, 2]', [1, 2], 'list')
    try:
        c.compare('True', False, 'bad')
    except ValueError:
        pass
    else:
        raise AssertionError('Incorrect comparison accepted')
    return dict(status='PASS', checks=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--original-project-root', type=Path, help='Owner of original_source_sha256 files; defaults to --root')
    parser.add_argument('--bundle', type=Path)
    parser.add_argument('--analysis-dir', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--check-map-projection', action='store_true', help='Check saved32 -> saved448 projection in the original CPU runtime; never invokes a model')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return
    require(all(getattr(args, k) for k in ('root', 'bundle', 'analysis_dir', 'protocol', 'output')), 'All audit paths are required')
    require(not args.output.exists(), 'Refusing to overwrite audit receipt')
    result = audit(args)
    result['self_test'] = self_test()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], cases=result['recomputed_summary']['case_count'],
                          own_threshold_hit_losses=len(result['own_threshold_hit_losses']), original_no_gt_hit=len(result['original_no_gt_hit_ids']),
                          elapsed_seconds=result['elapsed_seconds'], output=str(args.output))))


if __name__ == '__main__':
    main()
