#!/usr/bin/env python3
"""Independent CPU replay of a sealed complete-cohort K5/K7 intervention.

Imports neither the producer nor its rotation-geometry helper. The output is
new-only. --self-test uses synthetic arrays and never opens scientific data.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def indexed(records, fields):
    result = {tuple(str(r[k]) for k in fields): r for r in records}
    need(len(result) == len(records), 'Duplicate CSV identity: ' + repr(fields))
    return result


def weighted(values, weights):
    z = math.fsum(float(x) for x in np.ravel(weights))
    return math.fsum(float(x) * float(w) for x, w in zip(np.ravel(values), np.ravel(weights))) / z if z else None


class Verify:
    def __init__(self):
        self.counts, self.errors = Counter(), Counter()

    def equal(self, actual, expected, scope):
        if isinstance(expected, (list, dict)):
            if isinstance(actual, str):
                actual = json.loads(actual)
            need(type(actual) is type(expected) and len(actual) == len(expected), scope + ': container differs')
            for k in expected if isinstance(expected, dict) else range(len(expected)):
                self.equal(actual[k], expected[k], scope)
            return
        if expected is None:
            need(actual is None or actual == '', scope + ': expected missing')
        elif isinstance(expected, (bool, np.bool_)):
            need(actual is bool(expected) or actual == str(bool(expected)), scope + ': bool differs')
        elif isinstance(expected, (int, np.integer)):
            need(int(actual) == int(expected), scope + ': integer differs')
        elif isinstance(expected, (float, np.floating)):
            error = abs(float(actual) - float(expected))
            self.errors[scope] = max(self.errors[scope], error)
            need(math.isfinite(float(actual)) and error <= 1e-12, scope + f': error {error}')
        else:
            need(actual == expected, scope + ': string differs')
        self.counts[scope] += 1

    def record(self, actual, expected, scope):
        for k, v in expected.items():
            need(k in actual, scope + ': missing ' + k)
            self.equal(actual[k], v, scope)


def geometry():
    """Dual boundary probe plus analytical inverse affine, no helper import.

    Rotating a zero image with constant exterior value one directly measures
    external interpolation weights. The producer uses 1 - warped ones.
    """
    table = {name: [] for name in ('angle_degrees', 'patch_row', 'patch_col', 'outside_any',
             'outside_pixel_fraction', 'outside_weight_mean', 'center_source_x', 'center_source_y',
             'center_inside_pixel_center_hull')}
    for angle in range(0, 360, 45):
        rad = math.radians(angle)
        co, si, center = math.cos(rad), math.sin(rad), 224.
        matrix = np.array([[co, si, (1-co)*center-si*center], [-si, co, si*center+(1-co)*center]])
        outside = cv2.warpAffine(np.zeros((448, 448), np.float64), matrix, (448, 448),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.)
        for row in range(32):
            for col in range(32):
                patch = outside[row*14:(row+1)*14, col*14:(col+1)*14]
                x, y = col*14+6.5-center, row*14+6.5-center
                sx, sy = co*x-si*y+center, si*x+co*y+center
                record = dict(angle_degrees=float(angle), patch_row=row, patch_col=col,
                              outside_any=bool(np.any(patch > 0)), outside_pixel_fraction=np.count_nonzero(patch)/196,
                              outside_weight_mean=math.fsum(float(v) for v in patch.ravel())/196,
                              center_source_x=sx, center_source_y=sy,
                              center_inside_pixel_center_hull=0 <= sx <= 447 and 0 <= sy <= 447)
                for key, value in record.items():
                    table[key].append(value)
    return {k: np.asarray(v) for k, v in table.items()}


def arm_definition():
    result = {'K4': [0, 1, 2, 3], 'K8': list(range(8))}
    result.update({f'K5_add_{i}': [0, 1, 2, 3, i] for i in range(4, 8)})
    result.update({f'K7_remove_{i}': [j for j in range(8) if j != i] for i in range(4, 8)})
    return result


def render(distances, keep, members):
    d = np.minimum.reduce([distances[i] for i in members]).reshape(32, 32)
    masked = (d * keep).astype(np.float64)
    order = sorted(range(1024), key=lambda i: (-float(masked.ravel()[i]), i))
    score = math.fsum(float(masked.ravel()[i]) for i in order[:10]) / 10
    amap = gaussian_filter(cv2.resize(masked, (448, 448), interpolation=cv2.INTER_LINEAR), 4).astype(np.float32)
    # argmin returns the first member, reproducing the declared ascending-ID tie rule.
    winners = np.asarray(members)[np.argmin(distances[members], axis=0)]
    return d, masked, order, score, amap, winners


def measure(case, a, name, members, geom, ids, component_count, tolerance):
    raw, masked, order, score, amap, winners = render(a['distances_by_ref'], a['keep'], members)
    out = {k: case[k] for k in ('key', 'image', 'class_name', 'seed', 'label', 'transition')}
    focal = int(name.rsplit('_', 1)[-1]) if '_' in name else None
    mask, frac = a['gt448'], a['gt_frac32']
    count = int(mask.sum())
    peak = float(amap[mask].max()) if count else None
    gap = float(masked.ravel()[order[9]] - masked.ravel()[order[10]])
    out.update(arm=name, members=members, k=len(members), focal_index=focal,
               focal_reference=case['references'][focal] if focal is not None else None,
               score=score, gt_mean=weighted(masked, frac), gt_mean_pre=weighted(raw, frac),
               outside_mean=weighted(masked, 1-frac), gt_pixels=count, gt_peak=peak,
               top_boundary_gap=gap, top_boundary_sensitive=gap <= 2*tolerance)
    source_index = a['indices_by_ref'][winners, np.arange(1024)]
    need(np.all((0 <= source_index) & (source_index < 8192)), 'Rotated patch identity range')
    kept = (frac*a['keep']).ravel()
    out.update(gt_winner_border_fraction=weighted(geom['outside_any'][source_index], kept),
               gt_winner_border_weight=weighted(geom['outside_weight_mean'][source_index], kept),
               top10_winner_border_fraction=sum(bool(geom['outside_any'][source_index[i]]) for i in order[:10])/10)
    if frac.any():
        tokens = [i for i in range(1024) if frac.ravel()[i] > 0]
        token = min(tokens, key=lambda i: (-float(a['d4'].ravel()[i]), i))
        winner, source = int(winners[token]), int(source_index[token])
        out.update(fixed_gt_token=token, fixed_gt_token_kept=bool(a['keep'].ravel()[token]),
                   fixed_gt_token_fraction=float(frac.ravel()[token]), fixed_gt_winner_reference=case['references'][winner],
                   fixed_gt_winner_index=winner, fixed_gt_winner_token_index=source)
        for field in geom:
            out['fixed_gt_winner_'+field] = geom[field][source].item()
    for j in (4, 8):
        tau, eta = case[f'threshold{j}'], case[f'map_threshold{j}']
        positives = amap > eta
        hit_count = int(np.count_nonzero(positives & mask))
        out.update({f'image_alarm{j}': score > tau, f'image_margin{j}': score-tau,
                    f'image_boundary{j}': abs(score-tau) <= tolerance,
                    f'positive_pixels{j}': int(positives.sum()), f'gt_hit{j}': hit_count > 0,
                    f'gt_coverage{j}': hit_count/count if count else None,
                    f'gt_margin{j}': peak-eta if peak is not None else None,
                    f'gt_boundary{j}': abs(peak-eta) <= tolerance if peak is not None else None,
                    f'gated_gt_hit{j}': score > tau and hit_count > 0,
                    f'near_threshold_pixels{j}': int(np.count_nonzero(abs(amap.astype(np.float64)-eta) <= tolerance))})
    components = []
    for number in range(1, component_count + 1):
        region = ids == number
        part = {k: out[k] for k in ('key', 'class_name', 'seed', 'transition', 'arm')}
        part.update(component=number, pixels=int(region.sum()), peak=float(amap[region].max()))
        for j in (4, 8):
            n = int(np.count_nonzero(amap[region] > case[f'map_threshold{j}']))
            part[f'hit{j}'], part[f'coverage{j}'] = n > 0, n/part['pixels']
        components.append(part)
    return out, components, amap


def effects_and_costs(cases, arms):
    effects = []
    labels = {(1, 1): 'SINGLE_SUFFICIENT_AND_DELETION_RESTORES',
              (1, 0): 'SINGLE_SUFFICIENT_BUT_OTHER_SUPPORT_MAINTAINS',
              (0, 1): 'JOINT_EFFECT_WITH_DELETION_RESTORATION', (0, 0): 'NO_SINGLE_HIT_CHANGE'}
    for c in cases:
        base, full = arms[c['key'], 'K4'], arms[c['key'], 'K8']
        for reference in range(4, 8):
            plus, minus = arms[c['key'], f'K5_add_{reference}'], arms[c['key'], f'K7_remove_{reference}']
            for threshold in (4, 8):
                hit = f'gt_hit{threshold}'
                eligible = bool(c['label'] and base[hit] and not full[hit])
                lost = bool(c['label'] and base[hit] and not plus[hit])
                restored = bool(c['label'] and not full[hit] and minus[hit])
                r = {k: c[k] for k in ('key', 'image', 'class_name', 'seed', 'label', 'transition')}
                r.update(reference_index=reference, reference=c['references'][reference], threshold_origin=threshold,
                         gt_eligible=eligible, addition_gt_loss=lost, removal_gt_restore=restored,
                         taxonomy=labels[int(lost), int(restored)] if eligible else 'NOT_ELIGIBLE')
                for prefix, new, old in [('add', plus, base), ('remove', minus, full)]:
                    r[prefix+'_score_delta'] = new['score']-old['score']
                    r[prefix+'_image_alarm_delta'] = int(new[f'image_alarm{threshold}'])-int(old[f'image_alarm{threshold}'])
                    r[prefix+'_gt_peak_delta'] = new['gt_peak']-old['gt_peak'] if c['label'] else None
                    r[prefix+'_gt_coverage_delta'] = new[f'gt_coverage{threshold}']-old[f'gt_coverage{threshold}'] if c['label'] else None
                r['any_gt_boundary'] = any(x[f'gt_boundary{threshold}'] for x in (base, full, plus, minus)) if c['label'] else None
                r['any_image_boundary'] = any(x[f'image_boundary{threshold}'] for x in (base, full, plus, minus))
                need(r['add_score_delta'] <= 1e-12 and r['remove_score_delta'] >= -1e-12, 'Nonmonotone score')
                effects.append(r)
    groups = {(c['class_name'], c['seed']): c['references'] for c in cases}
    costs = []
    for (cl, seed), references in sorted(groups.items()):
        for ref in range(4, 8):
            for threshold in (4, 8):
                selected = [x for x in effects if x['label'] == 0 and (x['class_name'], x['seed'], x['reference_index'], x['threshold_origin']) == (cl, seed, ref, threshold)]
                cost = dict(class_name=cl, seed=seed, reference_index=ref, reference=references[ref], threshold_origin=threshold,
                            selected_normal_records=len(selected), selected_normal_images=len({x['image'] for x in selected}),
                            cost_status='SELECTED_CONTROLS_ONLY' if selected else 'UNKNOWN_NO_CONTROLS')
                for mode in ('add', 'remove'):
                    numbers = Counter(x[mode+'_image_alarm_delta'] for x in selected)
                    for value, word in [(1, 'increases'), (-1, 'decreases'), (0, 'unchanged')]:
                        cost[mode+'_alarm_'+word] = numbers[value] if selected else None
                costs.append(cost)
    costs_by_key = {(c['class_name'], c['seed'], c['reference_index'], c['threshold_origin']): c for c in costs}
    for effect in effects:
        cost = costs_by_key[effect['class_name'], effect['seed'], effect['reference_index'], effect['threshold_origin']]
        for name in ('selected_normal_records', 'selected_normal_images', 'cost_status', 'add_alarm_decreases', 'remove_alarm_increases'):
            effect[name] = cost[name]
    return effects, costs


def expected_sizes_for(cases, focus_keys, component_rows):
    need(len({c['key'] for c in cases}) == len(cases), 'Duplicate bundle case')
    need(len(set(focus_keys)) == len(focus_keys), 'Duplicate focus key')
    need(set(focus_keys) <= {c['key'] for c in cases}, 'Focus key outside cohort')
    groups = {(c['class_name'], c['seed']) for c in cases}
    return {'arm_metrics.csv': len(cases)*10, 'component_metrics.csv': component_rows,
            'identity_effects.csv': len(cases)*8, 'normal_costs.csv': len(groups)*8,
            'focus_effects.csv': len(focus_keys)*8}


def verify_saved_arrays(c, a):
    d, indices, keep = a['distances_by_ref'], a['indices_by_ref'], a['keep']
    need(d.shape == (8, 1024) and d.dtype == np.float32 and np.isfinite(d).all(), 'Saved distance shape/type/finite')
    need(indices.shape == (8, 1024) and np.issubdtype(indices.dtype, np.integer), 'Saved index shape/type')
    need(np.all((indices >= 0) & (indices < 8192)), 'Saved rotated NN index range')
    need(keep.shape == (32, 32) and keep.dtype == bool, 'Saved keep shape/type')
    native = a['gt_native']
    need(native.ndim == 2 and native.dtype == bool, 'Saved native GT shape/type')
    expected_gt = np.asarray(Image.fromarray(native).resize((448, 448), Image.Resampling.NEAREST)) > 0
    expected_frac = cv2.resize(native.astype(np.float64), (32, 32), interpolation=cv2.INTER_AREA)
    need(np.array_equal(a['gt448'], expected_gt), 'Native-to448 GT geometry')
    need(np.array_equal(a['gt_frac32'], expected_frac), 'Native-to32 area GT geometry')
    need(bool(c['label']) == bool(native.any()), 'Label differs from native GT presence')
    # A zero 448 mask is allowed here: the source GT remains the label authority.
    # The current execution preflight has separately verified none disappear.
    for k in (4, 8):
        raw = np.minimum.reduce([d[j] for j in range(k)]).reshape(32, 32)
        expected_masked = (raw*keep).astype(np.float64)
        need(np.array_equal(a[f'd{k}_pre'], raw), 'Saved raw endpoint distance')
        need(np.array_equal(a[f'd{k}'], expected_masked), 'Saved masked endpoint distance')
        need(np.array_equal(a[f'winner{k}'], np.argmin(d[:k], axis=0).reshape(32, 32)), 'Saved endpoint reference winner')
    return {'key': c['key'], 'native_gt_pixels': int(native.sum()),
            'gt448_pixels': int(a['gt448'].sum()), 'arrays_exact': True}


def audit(args):
    start = time.monotonic()
    p, b, summary = load(args.protocol), load(args.bundle), load(args.results/'summary.json')
    need(summary['status'] == 'COMPLETE' and b['status'] == 'PASS', 'Results/bundle are not sealed COMPLETE/PASS')
    need(p['source_sha256'] == summary['source_sha256'] == sha(args.root/'scripts/research/intervene_reference_identity.py'), 'Producer SHA mismatch')
    need(p['geometry_source_sha256'] == sha(args.root/'scripts/research/reference_rotation_geometry.py'), 'Geometry SHA mismatch')
    need(sha(args.protocol) == summary['protocol_sha256'], 'Protocol SHA mismatch')
    need(p['bundle_sha256'] == summary['bundle_sha256'] == sha(args.bundle), 'Bundle SHA mismatch')
    need(p['case_keys'] == [x['key'] for x in b['cases']], 'Cohort identity mismatch')
    expected_arms = arm_definition()
    need({x['name']: x['members'] for x in p['arms']} == expected_arms and len(p['arms']) == 10, 'Changed arm design')
    for file, digest in summary['output_sha256'].items():
        need(sha(args.results/file) == digest, 'Result hash mismatch: '+file)
    fields = {'arm_metrics.csv': ('key', 'arm'), 'component_metrics.csv': ('key', 'arm', 'component'),
              'identity_effects.csv': ('key', 'reference_index', 'threshold_origin'),
              'normal_costs.csv': ('class_name', 'seed', 'reference_index', 'threshold_origin'),
              'focus_effects.csv': ('key', 'reference_index', 'threshold_origin')}
    published = {name: indexed(rows(args.results/name), keys) for name, keys in fields.items()}
    check = Verify(); geom = geometry(); arms = {}; component_rows = 0; endpoint = []; fingerprints = []
    actual_focus = []; all_local_losses = []; array_checks = []
    for c in b['cases']:
        path = (args.bundle.parent/c['npz']).resolve()
        need(args.bundle.resolve().parent in path.parents and sha(path) == c['npz_sha256'], 'Bundle array path/hash')
        fingerprints.append(dict(key=c['key'], sha256=c['npz_sha256']))
        with np.load(path, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        array_checks.append(verify_saved_arrays(c, a))
        own_loss = bool(c['label'] and ((a['map4'] > c['map_threshold4']) & a['gt448']).any() and not ((a['map8'] > c['map_threshold8']) & a['gt448']).any())
        if own_loss:
            all_local_losses.append({k: c[k] for k in ('key', 'image', 'class_name', 'seed', 'label', 'transition')})
            if c['transition'] == 'TP_to_FN':
                actual_focus.append(c['key'])
        n, ids = cv2.connectedComponentsWithAlgorithm(a['gt448'].astype(np.uint8), 8, cv2.CV_32S, cv2.CCL_SAUF)
        for name, members in expected_arms.items():
            value, parts, amap = measure(c, a, name, members, geom, ids, n-1, p['numerical']['sensitivity_scale'])
            check.record(published['arm_metrics.csv'][c['key'], name], value, 'arm_metrics')
            arms[c['key'], name] = value
            for part in parts:
                check.record(published['component_metrics.csv'][c['key'], name, str(part['component'])], part, 'component_metrics')
            component_rows += len(parts)
            if name in ('K4', 'K8'):
                k = len(members)
                difference = float(np.abs(amap.astype(np.float64)-a[f'map{k}']).max())
                need(difference <= p['numerical']['endpoint_map_atol'], 'Endpoint numerical admission')
                for j in (4, 8):
                    prior = a[f'map{k}'] > c[f'map_threshold{j}']
                    need(value[f'positive_pixels{j}'] == int(prior.sum()) and value[f'gt_hit{j}'] == bool((prior & a['gt448']).any()), 'Endpoint discrete parity')
                endpoint.append(dict(key=c['key'], arm=name, map_maxabs=difference, score_error=abs(value['score']-c[f'score{k}_historical'])))
    need(set(p['focus_keys']) <= set(actual_focus), 'Prespecified focus is not a subset of qualified TP-toFN local losses')
    effects, costs = effects_and_costs(b['cases'], arms)
    for value in effects:
        ident = value['key'], str(value['reference_index']), str(value['threshold_origin'])
        check.record(published['identity_effects.csv'][ident], value, 'identity_effects')
        if value['key'] in p['focus_keys']:
            check.record(published['focus_effects.csv'][ident], value, 'focus_effects')
    for value in costs:
        ident = tuple(str(value[k]) for k in fields['normal_costs.csv'])
        check.record(published['normal_costs.csv'][ident], value, 'normal_costs')
    expected_sizes = expected_sizes_for(b['cases'], p['focus_keys'], component_rows)
    need(all(len(published[k]) == n for k, n in expected_sizes.items()), 'Unexpected CSV row count')
    focus = [e for e in effects if e['key'] in p['focus_keys']]
    expected_summary = dict(cases=len(b['cases']), unique_images=len({c['image'] for c in b['cases']}), arm_records=len(arms),
                            effect_records=len(effects), component_records=component_rows, model_forwards=0, training_updates=0,
                            focus_counts={str(j): dict(Counter(e['taxonomy'] for e in focus if e['threshold_origin'] == j)) for j in (4, 8)},
                            all_counts={t: {str(j): dict(Counter(e['taxonomy'] for e in effects if e['transition'] == t and e['threshold_origin'] == j)) for j in (4, 8)} for t in sorted({c['transition'] for c in b['cases']})},
                            focus_keys=p['focus_keys'], normal_cost_cells=len(costs),
                            normal_cost_unknown_cells=sum(c['selected_normal_records'] == 0 for c in costs))
    check.record(summary, expected_summary, 'summary')
    actual_endpoint = indexed(summary['endpoint_checks'], ('key', 'arm'))
    need(len(actual_endpoint) == len(endpoint) == 2*len(b['cases']), 'Endpoint receipt count')
    for e in endpoint:
        check.record(actual_endpoint[e['key'], e['arm']], e, 'endpoint_checks')
    focus_provenance = [{k: v for k, v in r.items() if k in ('key', 'image', 'seed', 'arm') or k.startswith('fixed_gt_') or k.startswith('gt_winner_')}
                        for r in arms.values() if r['key'] in p['focus_keys']]
    return dict(status='PASS', utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-start,
                independent_implementation='Same AI system, separate implementation; not a human audit. No producer or geometry-helper imports.',
                method='Stable Python index sorting/math.fsum; OpenCV SAUF connected components; analytic inverse rotation and dual zero-image/exterior-one boundary probe; all 10 arms, both thresholds, all five CSVs.',
                command=sys.argv, audit_source_sha256=sha(__file__), protocol_sha256=sha(args.protocol), bundle_sha256=sha(args.bundle),
                producer_sha256=p['source_sha256'], geometry_source_sha256=p['geometry_source_sha256'], result_summary_sha256=sha(args.results/'summary.json'),
                input_npz=fingerprints, checked_values=dict(check.counts), maximum_absolute_error=dict(check.errors),
                csv_rows=expected_sizes, recomputed_summary=expected_summary, versions=dict(python=platform.python_version(), numpy=np.__version__, cv2=cv2.__version__),
                unknown_cost_cells=[{k: c[k] for k in ('class_name', 'seed', 'reference_index', 'reference', 'threshold_origin')} for c in costs if c['selected_normal_records'] == 0],
                focus_provenance=focus_provenance, saved_array_checks=array_checks,
                all_own_threshold_local_losses=all_local_losses,
                all_tp_to_fn_own_threshold_local_loss_keys=actual_focus,
                additional_own_threshold_local_loss_keys=[c['key'] for c in all_local_losses if c['key'] not in p['focus_keys']],
                additional_tp_to_fn_local_loss_keys=[k for k in actual_focus if k not in p['focus_keys']],
                declared_scope=p.get('scope', []),
                frozen_original_auditor_sha256='73952b4a56ac4f1234b3ff6400a45e981834161f34daeb5878a2ada8c8e78fa1',
                limitations=['All cohorts have prior development exposure. Counts are per image-seed record; repeated original images do not supply independent replication.',
                             'Thresholds are reused from K4/K8 without calibration; no deployable K5/K7 detector or optimal reference selector is evaluated.',
                             'Geometry records input sampling/reflection weights, not semantic matching, RGB intensity attribution, or transformer receptive fields.',
                             'Independent map arithmetic shares OpenCV resize and SciPy Gaussian primitives with the implementation; no new encoder or GPU computation. Saved feature-to-NN distances are inputs; this audit verifies their downstream array consistency, not a new feature-to-NN computation.',
                             'Original historical maps are unavailable. This audit checks saved reconstruction arrays and new identity interventions, not historical spatial parity.'])


def self_test():
    g = geometry()
    need(len(g['angle_degrees']) == 8192 and not g['outside_any'][:1024].any(), 'Identity geometry')
    need(g['outside_any'][2*1024:3*1024].any(), 'Legacy 90-degree center must preserve one external pixel strip')
    need(abs(g['center_source_x'][0]-6.5) < 1e-12 and abs(g['center_source_y'][0]-6.5) < 1e-12, 'Patch center')
    distances = np.full((8, 1024), .75, np.float32); distances[4] = .25; distances[5] = .5
    keep = np.ones((32, 32), bool); keep[0, 0] = False
    _, d, order, s, _, winners = render(distances, keep, [0, 1, 2, 3, 4])
    need(s == .25 and d[0, 0] == 0 and order[:10] == list(range(1, 11)) and np.all(winners == 4), 'Stable minimum/top-score fixture')
    need(weighted(np.ones(3), np.zeros(3)) is None, 'No-denominator fixture')
    verify = Verify(); verify.equal('', None, 'missing'); verify.equal('False', False, 'bool')
    try:
        indexed([{'key': 'x'}, {'key': 'x'}], ('key',))
    except ValueError:
        pass
    else:
        raise AssertionError('Duplicate identity accepted')
    fixture = [{'key': 'a', 'class_name': 'one', 'seed': 1},
               {'key': 'b', 'class_name': 'one', 'seed': 1},
               {'key': 'c', 'class_name': 'two', 'seed': 2}]
    need(expected_sizes_for(fixture, ['a'], 17) == {'arm_metrics.csv': 30, 'component_metrics.csv': 17,
         'identity_effects.csv': 24, 'normal_costs.csv': 16, 'focus_effects.csv': 8}, 'Dynamic size fixture')
    try:
        expected_sizes_for(fixture, ['absent'], 0)
    except ValueError:
        pass
    else:
        raise AssertionError('Unknown focus accepted')
    native = np.zeros((7, 9), bool); native[2:4, 3:6] = True
    saved = dict(distances_by_ref=distances, indices_by_ref=np.zeros((8, 1024), np.int64),
                 keep=keep, gt_native=native,
                 gt448=np.asarray(Image.fromarray(native).resize((448, 448), Image.Resampling.NEAREST)) > 0,
                 gt_frac32=cv2.resize(native.astype(np.float64), (32, 32), interpolation=cv2.INTER_AREA))
    for k in (4, 8):
        raw = distances[:k].min(axis=0).reshape(32, 32)
        saved.update({f'd{k}_pre': raw, f'd{k}': np.where(keep, raw, 0).astype(np.float64),
                      f'winner{k}': distances[:k].argmin(axis=0).reshape(32, 32)})
    need(verify_saved_arrays({'key': 'synthetic', 'label': 1}, saved)['arrays_exact'], 'Saved array fixture')
    saved['d4'] = saved['d4'].copy(); saved['d4'][0, 0] = .125
    try:
        verify_saved_arrays({'key': 'synthetic', 'label': 1}, saved)
    except ValueError:
        pass
    else:
        raise AssertionError('Corrupt masked endpoint accepted')
    return dict(status='PASS', checks=11, scientific_cases_opened=0, model_forwards=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('root', 'bundle', 'protocol', 'results', 'output'):
        parser.add_argument('--'+field, type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return
    need(all(getattr(args, f) for f in ('root', 'bundle', 'protocol', 'results', 'output')), 'All paths are required')
    need(not args.output.exists(), 'Refusing existing audit receipt')
    result = audit(args)
    result['self_test'] = self_test()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(status=result['status'], csv_rows=result['csv_rows'],
                          focus_counts=result['recomputed_summary']['focus_counts'], elapsed_seconds=result['elapsed_seconds'])))


if __name__ == '__main__':
    main()
