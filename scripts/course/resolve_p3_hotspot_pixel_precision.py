"""Resolve failed hotspot histograms with exact full-dataset tied-score metrics.

The original frozen evaluator, scores, maps, and all original pixel parts are
read-only. A separate protocol is saved before any full exact computation.
Only numerical evaluation precision changes; no method parameter is fitted.
"""
from pathlib import Path
import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import os
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np

EVALUATOR = ROOT / 'scripts/course/evaluate_p3_hotspot_pixels.py'
spec = importlib.util.spec_from_file_location('frozen_hotspot_pixel_evaluator', EVALUATOR)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
OUT, RUN, CONFIGS = ev.OUT, ev.RUN, ev.CONFIGS
PROTOCOL = OUT / 'pixel_precision_protocol.json'


def row_key(row):
    return row['configuration'], row['class_name'], row['arm']


def label_key(key):
    return '/'.join(key)


def row_digest(row):
    payload = json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def exact_path(key):
    cid, cls, arm = key
    return RUN / 'pixel_exact_parts' / cid / f'{cls}_{arm}.json'


def exact_receipt_path(key):
    return exact_path(key).with_suffix('.receipt.json')


def source_parts():
    fingerprint, source_inventory, derived_inventory, parameters, manifest = ev.validate_inputs()
    parts = {}
    for cid in CONFIGS:
        part = ev.gzread(RUN / 'pixel_parts' / f'{cid}.json.gz')
        assert part['configuration'] == cid and part['fingerprint'] == fingerprint, ('Stale original part', cid)
        assert part['status'] in ('PASS', 'BLOCKED_NUMERICAL_PRECISION'), (cid, part['status'])
        assert len(part['class_arm_rows']) == 18 and len(part['oracle_checks']) == 18
        ev.verify_unchanged_inputs(cid, source_inventory, derived_inventory)
        for name, entry in part['gt_inventory'].items():
            assert ev.signature(ROOT / name) == entry['stat'], ('Changed original annotation', name)
        parts[cid] = part
    return fingerprint, source_inventory, derived_inventory, parameters, manifest, parts


def freeze_protocol():
    fingerprint, _, _, _, manifest, parts = source_parts()
    original_sha = {cid: ev.sha(RUN / 'pixel_parts' / f'{cid}.json.gz') for cid in CONFIGS}
    issues = [issue for part in parts.values() for issue in part['precision_issues']]
    failed = sorted({row_key(issue) for issue in issues})
    rows = {row_key(row): row for part in parts.values() for row in part['class_arm_rows']}
    assert set(failed) == {key for key, row in rows.items() if row['approximation_status'] == 'BLOCKED_NUMERICAL_PRECISION'}
    spec = dict(version='p3-hotspot-pixel-precision-v1',
                scope='Numerical evaluation repair only: exact full tied-score metrics replace failed histogram rows; no scoring/map/fit change.',
                resolver_sha256=ev.sha(__file__), frozen_evaluator_sha256=ev.sha(EVALUATOR),
                original_input_fingerprint=fingerprint, original_part_sha256=original_sha,
                failed_rows=[dict(configuration=k[0], class_name=k[1], arm=k[2], original_row_sha256=row_digest(rows[k])) for k in failed],
                classes=list(manifest['classes']), maps=list(ev.ARMS),
                tolerance_unchanged=ev.TOLERANCE, exact_algorithm='Frozen evaluator exact_pixel_curve: shared stable tied-score sort, exact AUROC/AP, 8-connected equal-region PRO with linear FPR integration.',
                exact_data='All official test images and all448 pixels for each failed configuration/class/map arm; no subsampling.',
                execution='Sequential class/arm, one process; OPENBLAS/OMP threads as recorded by runtime. No model forward or GPU.',
                original_failed_precision_issues=issues)
    if PROTOCOL.exists():
        old = ev.read(PROTOCOL)
        assert old == spec, 'Precision protocol/input/code changed; preserve prior repair and use a new version'
    else:
        ev.write(PROTOCOL, spec)
        ev.log(f'Precision protocol frozen before exact evaluation: {len(failed)} failed rows')
    return spec


def validate_protocol():
    protocol = ev.read(PROTOCOL)
    assert protocol['resolver_sha256'] == ev.sha(__file__), 'Changed precision resolver'
    assert protocol['frozen_evaluator_sha256'] == ev.sha(EVALUATOR), 'Changed frozen evaluator'
    context = source_parts()
    assert context[0] == protocol['original_input_fingerprint']
    for cid, digest in protocol['original_part_sha256'].items():
        assert ev.sha(RUN / 'pixel_parts' / f'{cid}.json.gz') == digest, ('Changed original part', cid)
    return protocol, context


def resolve():
    protocol = freeze_protocol()
    protocol, context = validate_protocol()
    fingerprint, source_inventory, derived_inventory, _, manifest, parts = context
    all_rows = {row_key(row): row for part in parts.values() for row in part['class_arm_rows']}
    protocol_sha = ev.sha(PROTOCOL)
    for spec in protocol['failed_rows']:
        key = row_key(spec)
        cid, cls, arm = key
        old_row = all_rows[key]
        assert row_digest(old_row) == spec['original_row_sha256']
        output = exact_path(key)
        expected_input = dict(precision_protocol_sha256=protocol_sha,
                              original_part_sha256=protocol['original_part_sha256'][cid],
                              original_row_sha256=spec['original_row_sha256'])
        if output.exists():
            saved = ev.read(output)
            saved_receipt = ev.read(exact_receipt_path(key))
            assert saved_receipt['result_file_sha256'] == ev.sha(output), ('Changed exact result file', key)
            assert saved_receipt['input_sha256'] == expected_input, ('Changed exact receipt input', key)
            assert saved['status'] == 'PASS_EXACT_FULL' and saved['input_sha256'] == expected_input, ('Stale exact result', key)
            assert saved['result_sha256'] == row_digest(saved['exact_metrics']), ('Changed exact payload', key)
            ev.log(f'exact {label_key(key)}: verified existing result')
            continue
        start = time.perf_counter()
        samples = sorted((s for s in manifest['samples'] if s['class_name'] == cls and s['role'] == 'test'), key=lambda s: s['image'])
        maps, gts, actual_min, actual_max = [], [], float('inf'), -float('inf')
        from PIL import Image
        for sample in samples:
            # This validates the original and derived input bytes against the
            # original frozen inventories. Only the selected arm is retained.
            loaded = ev.load_maps(cid, sample, source_inventory, derived_inventory, verify_hash=True)
            amap = loaded[arm]
            actual_min, actual_max = min(actual_min, float(amap.min())), max(actual_max, float(amap.max()))
            maps.append(amap)
            del loaded
            if sample['mask']:
                path = ev.DATA / sample['mask']
                entry = parts[cid]['gt_inventory'][str(path.relative_to(ROOT))]
                assert ev.sha(path) == entry['sha256'], ('Changed GT content', sample['image'])
                with Image.open(path) as image:
                    gt = np.asarray(image.convert('L').resize((448, 448), Image.Resampling.NEAREST)) > 0
            else:
                gt = np.zeros((448, 448), dtype=bool)
            gts.append(gt)
        load_seconds = time.perf_counter() - start
        assert actual_min == old_row['map_range_low'] and actual_max == old_row['map_range_high'], ('Changed map range', key)
        ev.log(f'exact {label_key(key)}: {len(samples)} images / {sum(a.size for a in maps)} pixels; sorting now')
        tick = time.perf_counter()
        exact = ev.exact_pixel_curve(maps, gts)
        sort_seconds = time.perf_counter() - tick
        for name in ('regions', 'anomaly_pixels', 'normal_pixels'):
            assert exact[name] == old_row[name], ('Exact count mismatch', key, name)
        for metric in ev.PIXEL_METRICS:
            assert np.isfinite(exact[metric]) and -1e-12 <= exact[metric] <= 1. + 1e-12, (key, metric, exact[metric])
        ev.verify_unchanged_inputs(cid, source_inventory, derived_inventory)
        for sample in samples:
            if sample['mask']:
                path = ev.DATA / sample['mask']
                assert ev.signature(path) == parts[cid]['gt_inventory'][str(path.relative_to(ROOT))]['stat'], sample['image']
        result = dict(status='PASS_EXACT_FULL', configuration=cid, class_name=cls, arm=arm,
                      input_sha256=expected_input, result_sha256=row_digest(exact), exact_metrics=exact,
                      original_histogram_metrics={metric: old_row[metric] for metric in ev.PIXEL_METRICS},
                      exact_minus_original_histogram={metric: exact[metric] - old_row[metric] for metric in ev.PIXEL_METRICS},
                      original_bin_doubling_max_abs_delta=old_row['bin_doubling_max_abs_delta'],
                      original_oracle_max_abs_delta=old_row['oracle_max_abs_delta'],
                      image_ids=[s['image'] for s in samples], pixels=sum(a.size for a in maps),
                      map_range=[actual_min, actual_max], load_hash_seconds=load_seconds,
                      exact_sort_seconds=sort_seconds, wall_seconds=time.perf_counter() - start,
                      max_rss_kib_linux=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      runtime=dict(python=sys.version, numpy=np.__version__,
                                   omp_num_threads=os.environ.get('OMP_NUM_THREADS'),
                                   openblas_num_threads=os.environ.get('OPENBLAS_NUM_THREADS')),
                      no_new_model_forward=True, no_map_or_parameter_change=True)
        ev.write(output, result)
        ev.write(exact_receipt_path(key), dict(status='PASS_EXACT_FULL', input_sha256=expected_input,
                 result_file_sha256=ev.sha(output), result_path=str(output.relative_to(ROOT))))
        ev.log(f'exact {label_key(key)}: PASS ({sort_seconds:.2f}s sort)')
        del maps, gts, exact, result
        gc.collect()


def aggregate():
    protocol, context = validate_protocol()
    fingerprint, source_inventory, derived_inventory, _, manifest, parts = context
    protocol_sha = ev.sha(PROTOCOL)
    verification_path = OUT / 'pixel_verification.json'
    if verification_path.exists():
        previous = ev.read(verification_path)
        if previous.get('status') == 'PASS':
            assert previous.get('precision_protocol_sha256') == protocol_sha, 'Existing final pixel metrics belong to a different evaluator/protocol'
            for name, digest in previous['files_sha256'].items():
                assert ev.sha(OUT / name) == digest, ('Changed completed precision output', name)
            ev.log('Existing mixed exact/histogram aggregate verified')
            return
        # Retain any earlier BLOCK aggregate receipt as evidence, before
        # replacing that status with the separately audited exact resolution.
        archive = RUN / 'pixel_exact_parts' / 'original_aggregate_verification.json'
        if archive.exists():
            assert archive.read_bytes() == verification_path.read_bytes(), 'Conflicting prior blocked receipt'
        else:
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(verification_path.read_bytes())
    failed = {row_key(row): row for row in protocol['failed_rows']}
    rows, resolutions, exact_files = [], [], {}
    for part in parts.values():
        for original in part['class_arm_rows']:
            key = row_key(original)
            row = copy.deepcopy(original)
            if key in failed:
                path = exact_path(key)
                exact = ev.read(path)
                exact_receipt = ev.read(exact_receipt_path(key))
                expected = dict(precision_protocol_sha256=protocol_sha,
                                original_part_sha256=protocol['original_part_sha256'][key[0]],
                                original_row_sha256=failed[key]['original_row_sha256'])
                assert exact['status'] == 'PASS_EXACT_FULL' and exact['input_sha256'] == expected, key
                assert exact_receipt['input_sha256'] == expected and exact_receipt['result_file_sha256'] == ev.sha(path), key
                assert exact['result_sha256'] == row_digest(exact['exact_metrics']), key
                for name in ('regions', 'anomaly_pixels', 'normal_pixels'):
                    assert exact['exact_metrics'][name] == original[name], (key, name)
                row.update({name: exact['exact_metrics'][name] for name in ev.PIXEL_METRICS})
                row.update(histogram_bins=0, approximation_status='EXACT_FULL_REPLACES_FAILED_HISTOGRAM',
                           metric_computation='exact_full',
                           original_histogram_bins=original['histogram_bins'],
                           original_bin_doubling_max_abs_delta=original['bin_doubling_max_abs_delta'],
                           original_oracle_max_abs_delta=original['oracle_max_abs_delta'])
                relative = str(path.relative_to(ROOT))
                exact_files[relative] = ev.sha(path)
                exact_files[str(exact_receipt_path(key).relative_to(ROOT))] = ev.sha(exact_receipt_path(key))
                resolutions.append(dict(configuration=key[0], class_name=key[1], arm=key[2],
                    original_row_sha256=row_digest(original), original_failed_row=original,
                    exact_metrics=exact['exact_metrics'], exact_result=relative, exact_result_sha256=exact_files[relative],
                    exact_minus_original_histogram=exact['exact_minus_original_histogram']))
            else:
                assert original['approximation_status'] == 'PASS_BIN_AND_EXACT_SUBSET', key
                assert original['bin_doubling_max_abs_delta'] <= ev.TOLERANCE
                assert original['oracle_max_abs_delta'] <= ev.TOLERANCE
                row.update(metric_computation='histogram', original_histogram_bins=original['histogram_bins'],
                           original_bin_doubling_max_abs_delta=original['bin_doubling_max_abs_delta'],
                           original_oracle_max_abs_delta=original['oracle_max_abs_delta'])
            rows.append(row)
    assert len(rows) == len(CONFIGS) * len(manifest['classes']) * len(ev.ARMS) == 72
    components = [row for part in parts.values() for row in part['components']]
    predictions = [row for part in parts.values() for row in part['predictions']]
    checks = []
    for part in parts.values():
        for original in part['oracle_checks']:
            check = copy.deepcopy(original)
            key = row_key(check)
            check['resolution_status'] = 'FAILED_HISTOGRAM_REPLACED_BY_FULL_EXACT' if key in failed else 'PASS_RETAINED_HISTOGRAM'
            if key in failed:
                check['exact_full_result'] = str(exact_path(key).relative_to(ROOT))
                check['original_subset_failure_retained'] = True
            checks.append(check)
    macro = {}
    names = ev.PIXEL_METRICS + ('background_pixel_fpr', 'normal_image_pixel_fpr', 'anomalous_image_background_pixel_fpr')
    for cid in CONFIGS:
        macro[cid] = {}
        for arm in ev.ARMS:
            block = [r for r in rows if r['configuration'] == cid and r['arm'] == arm]
            assert len(block) == 6
            macro[cid][arm] = {name: float(np.mean([r[name] for r in block])) for name in names}
    macro['ad_k4_mean'] = {}
    for arm in ev.ARMS:
        macro['ad_k4_mean'][arm] = {name: float(np.mean([macro[cid][arm][name] for cid in CONFIGS[1:]])) for name in names}
        macro['ad_k4_mean'][arm].update({name + '_seed_sd': float(np.std([macro[cid][arm][name] for cid in CONFIGS[1:]], ddof=1)) for name in names})
    groups = []
    for cid in CONFIGS:
        for arm in ev.ARMS:
            for resolution in ('448', 'original'):
                for size in ('<=1patch', '<=4patches', '>4patches'):
                    block = [r for r in components if r['configuration'] == cid and r['arm'] == arm
                             and r['resolution'] == resolution and r['size_group'] == size]
                    if block:
                        groups.append(dict(configuration=cid, arm=arm, resolution=resolution, size_group=size,
                            components=len(block), any_hit_fraction=float(np.mean([r['detected_any'] for r in block])),
                            mean_coverage=float(np.mean([r['coverage'] for r in block])),
                            coverage_ge_10pct_fraction=float(np.mean([r['coverage'] >= .1 for r in block])),
                            coverage_ge_50pct_fraction=float(np.mean([r['coverage'] >= .5 for r in block]))))
    retained = [r for r in rows if r['metric_computation'] == 'histogram']
    failed_original = [r for part in parts.values() for r in part['class_arm_rows'] if row_key(r) in failed]
    max_bin = max((r['bin_doubling_max_abs_delta'] for r in retained), default=0.)
    max_oracle = max((r['oracle_max_abs_delta'] for r in retained), default=0.)
    failed_max = dict(bin_doubling=max((r['bin_doubling_max_abs_delta'] for r in failed_original), default=0.),
                      exact_subset=max((r['oracle_max_abs_delta'] for r in failed_original), default=0.))
    ev.csvwrite(OUT / 'pixel_per_class.csv', rows)
    ev.write(OUT / 'pixel_macro.json', macro)
    ev.csvwrite(OUT / 'pixel_components.csv.gz', components)
    ev.csvwrite(OUT / 'pixel_prediction_details.csv.gz', predictions)
    ev.csvwrite(OUT / 'pixel_component_groups.csv', groups)
    ev.write(OUT / 'pixel_oracle_validation.json', dict(status='PASS_AFTER_FULL_EXACT_RESOLUTION', tolerance=ev.TOLERANCE,
        checks=checks, retained_histogram_rows=len(retained), exact_full_rows=len(failed),
        original_failed_precision_max=failed_max,
        selection='Original deterministic first4 normal + first4 projected-positive anomaly subsets retained unchanged; failed rows superseded by ALL-image/ALL-pixel exact evaluation.',
        scope='Original failed subset diagnostics remain failures; final metric values for those rows come from full exact evaluation. Other rows retain checked histogram metrics.'))
    audits = parts[CONFIGS[0]]['mask_resolution_audit']
    for part in parts.values():
        same = [{k: v for k, v in r.items() if k != 'configuration'} for r in part['mask_resolution_audit']]
        reference = [{k: v for k, v in r.items() if k != 'configuration'} for r in audits]
        assert same == reference, 'Original annotation audit disagrees across configurations'
    ev.write(OUT / 'pixel_mask_resolution_audit.json', dict(images=audits,
        totals={name: sum(r[name] for r in audits) for name in ('original_regions', 'represented_original_regions_448', 'lost_original_regions_448', 'binary_regions_448')},
        scope='Unique960 test images; repeated model/seed evaluations not counted as new annotations'))
    ev.write(OUT / 'pixel_precision_resolution.json', dict(status='PASS_NUMERICAL_REPAIR', precision_protocol_sha256=protocol_sha,
        original_parts_sha256=protocol['original_part_sha256'], resolutions=resolutions,
        hist_rows=len(retained), exact_full_rows=len(failed), original_failed_precision_max=failed_max,
        retained_histogram_max_errors=dict(bin_doubling=max_bin, exact_subset=max_oracle),
        exact_result_files_sha256=exact_files,
        coverage_reused_from_original_frozen_parts=True,
        coverage_note='Component coverage, thresholded-pixel counts and original-resolution diagnostics do not depend on histogram bins; original rows copied unchanged.',
        original_parts_modified=False, scores_maps_or_fits_modified=False, tolerance_changed=False,
        note='This resolves numerical approximation only and does not turn the exposed benchmark into independent confirmation.'))
    outputs = ['pixel_per_class.csv', 'pixel_macro.json', 'pixel_components.csv.gz', 'pixel_prediction_details.csv.gz',
               'pixel_component_groups.csv', 'pixel_oracle_validation.json', 'pixel_mask_resolution_audit.json',
               'pixel_precision_protocol.json', 'pixel_precision_resolution.json']
    for cid in CONFIGS:
        ev.verify_unchanged_inputs(cid, source_inventory, derived_inventory)
        assert ev.sha(RUN / 'pixel_parts' / f'{cid}.json.gz') == protocol['original_part_sha256'][cid]
    ev.write(verification_path, dict(status='PASS', fingerprint=fingerprint,
        precision_protocol_sha256=protocol_sha, precision_resolver_sha256=ev.sha(__file__),
        configurations=len(CONFIGS), class_map_rows=len(rows), exact_subsets=len(checks),
        hist_rows=len(retained), exact_full_rows=len(failed), prediction_rows=len(predictions), component_rows=len(components),
        max_full_bin_doubling_abs_delta=max_bin, max_exact_subset_abs_delta=max_oracle,
        legacy_max_error_fields_scope='Retained histogram rows only; original failed precision is separately preserved.',
        retained_histogram_max_errors=dict(bin_doubling=max_bin, exact_subset=max_oracle), original_failed_precision_max=failed_max,
        tolerance=ev.TOLERANCE, normal_threshold_count=50, threshold_rank=49, map_arms=list(ev.ARMS),
        metric_computation='Mixed by row: checked histogram or exact_full; macro averages those explicitly labelled values.',
        image_decision_gating=False, original_maps_unchanged=True, model_forward=0,
        wall_seconds_by_configuration={cid: part['wall_seconds'] for cid, part in parts.items()},
        original_part_status={cid: part['status'] for cid, part in parts.items()},
        parts_sha256=protocol['original_part_sha256'], exact_result_files_sha256=exact_files,
        files_sha256={name: ev.sha(OUT / name) for name in outputs},
        scope='Development benchmark; failed approximations replaced by full exact metrics without changing predictions/maps/parameters.'))
    ev.log(f'Precision aggregate PASS: {len(retained)} checked histogram rows, {len(failed)} exact full rows; original failures retained')


if __name__ == '__main__':
    import fcntl
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--resolve', action='store_true')
    group.add_argument('--aggregate', action='store_true')
    group.add_argument('--all', action='store_true')
    args = parser.parse_args()
    folder = RUN / 'pixel_exact_parts'
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'resolver.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resolve or args.all:
            resolve()
        if args.aggregate or args.all:
            aggregate()
