#!/usr/bin/env python3
"""Independent compact B2 audit. Reads no VisA pixels and imports no producer."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'research/outputs/p3_crop_boundary_v1'
PROTOCOL = ENTRY / 'member_b/server_v2/b2_protocol.json'
SOURCE = ROOT / 'scripts/crop_boundary_server_v2/study_b2.py'
ARMS = ('original_absolute_contrast', 'normalized_contrast', 'fit_occupancy_quantile')
ERRORS = ('e_total', 'e_light', 'e_shift')
COVERAGE = ('support_proxy_recall', 'support_proxy_precision', 'support_proxy_iou',
            'bbox_proxy_coverage', 'padded_bbox_proxy_coverage')
TOL = 1e-10
CHECKS = 0
MAX_DELTA = 0.


def require(value, message):
    global CHECKS
    CHECKS += 1
    if not value:
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def csv_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def boolean(value):
    require(value in ('True', 'False'), 'INVALID_BOOLEAN:' + str(value))
    return value == 'True'


def number(value):
    if value in ('', None):
        return None
    result = float(value)
    require(math.isfinite(result), 'NONFINITE_NUMBER')
    return result


def close(actual, expected, label):
    global MAX_DELTA
    if actual is None or expected is None:
        require(actual is None and expected is None, 'UNDEFINED_MISMATCH:' + label)
        return
    difference = abs(float(actual) - float(expected))
    MAX_DELTA = max(MAX_DELTA, difference)
    require(difference <= TOL, 'NUMERIC_MISMATCH:' + label + ':' + str(difference))


def quantile(values, fraction):
    """Independent sorted linear order-statistic implementation."""
    ordered = sorted(values)
    index = (len(ordered)-1) * fraction
    lower = int(math.floor(index))
    upper = int(math.ceil(index))
    return ordered[lower] + (ordered[upper]-ordered[lower]) * (index-lower)


def key(row):
    return row['subset'], row['image'], row['arm'], row['brightness'], row['dx'], row['dy']


def parse_row(row):
    text = {'subset', 'image', 'cell', 'condition', 'arm', 'reject_reason', 'fallback',
            'fallback_center_error', 'invalid_reason'}
    flags = {'reject', 'valid', 'touch'}
    return {name: value if name in text else boolean(value) if name in flags else number(value)
            for name, value in row.items()}


def recompute_errors(row, clean, light):
    def distance(a, b, dx=0., dy=0.):
        if not a['valid'] or not b['valid']:
            return None
        return max(abs(a['center_x']-b['center_x']-dx), abs(a['center_y']-b['center_y']-dy))
    return {'e_total': distance(row, clean, row['effective_dx'], row['effective_dy']),
            'e_light': distance(light, clean),
            'e_shift': distance(row, light, row['effective_dx'], row['effective_dy'])}


def expected_rejection(row, fit):
    if not row['valid']:
        return [row['invalid_reason']]
    reasons = []
    if row['touch']:
        reasons.append('touch')
    if row['area'] < fit['area_bounds'][0] or row['area'] > fit['area_bounds'][1]:
        reasons.append('area')
    if row['arm'] == ARMS[0]:
        if row['contrast'] < fit['absolute_contrast_min']:
            reasons.append('absolute_contrast')
    elif row['intensity_range'] <= 1 or row['normalized_contrast'] < fit['normalized_contrast_min']:
        reasons.append('normalized_contrast_or_range')
    if any(row[name] is None for name in ERRORS) and not reasons:
        reasons.append('invalid_clean_or_light_anchor')
    return reasons


def aggregate(rows):
    accepted = [r for r in rows if not r['reject'] and all(r[name] is not None for name in ERRORS)]
    invalid = sum(any(r[name] is None for name in ERRORS) for r in rows)
    result = dict(n=len(rows), accepted_n=len(accepted), invalid_count=invalid,
                  reject_count=sum(bool(r['reject']) for r in rows),
                  reject_rate=sum(bool(r['reject']) for r in rows)/len(rows))
    for name in ERRORS:
        for tag, selected in (('full', rows), ('accepted_only', accepted)):
            values = [r[name] for r in selected]
            defined = len(values) > 0 and None not in values
            result[name + '_p95_' + tag] = quantile(values, .95) if defined else None
            result[name + '_max_' + tag] = max(values) if defined else None
    for name in COVERAGE:
        for tag, selected in (('full', rows), ('accepted_only', accepted)):
            values = [r[name] for r in selected]
            result[name + '_min_' + tag] = min(values) if values and None not in values else None
    result['PASS'] = (invalid == 0 and result['e_total_p95_full'] is not None and
                      result['e_total_p95_full'] <= 1 and result['reject_rate'] <= .05 and
                      result['padded_bbox_proxy_coverage_min_full'] is not None and
                      result['padded_bbox_proxy_coverage_min_full'] >= .99)
    result['fallback_center_error'] = 'NOT_DEFINED'
    return result


def audit(args):
    result = dict(evidence_id='CBB-SERVER-B2-AUDIT-001', evidence_type='OUR_EXPERIMENT',
                  verification_status='UNVERIFIED', status='RUNNING',
                  audited_at=datetime.now(timezone.utc).isoformat(), audit_source_sha256=sha(Path(__file__)),
                  inputs={}, new_model_forwards=0, raw_VisA_images_read=0)
    output = args.output
    require(not output.exists() and not output.is_symlink(), 'NEW_AUDIT_OUTPUT_REQUIRED')
    require(output.resolve() not in {args.results.resolve(), args.details.resolve()}, 'OUTPUT_EQUALS_INPUT')
    def verify(path, expected=None):
        digest = sha(path)
        if expected is not None:
            require(digest == expected, 'HASH_MISMATCH:' + str(path))
        result['inputs'][str(Path(path).resolve())] = digest
        return digest
    try:
        protocol = read(PROTOCOL)
        protocol_digest = verify(PROTOCOL)
        receipt = read(args.results / 'receipt.json')
        verify(args.results / 'receipt.json')
        require(receipt['status'] == 'COMPLETE_NORMAL_GEOMETRY_ONLY' and receipt['verification_status'] == 'VERIFIED',
                'PRODUCER_NOT_COMPLETE')
        require(receipt['protocol_sha256'] == protocol_digest, 'PROTOCOL_IDENTITY')
        verify(SOURCE, protocol['script_sha256'])
        require(receipt['source_sha256'] == protocol['script_sha256'], 'SOURCE_IDENTITY')
        require(receipt['pinned_files'] == protocol['pinned_files'], 'RECEIPT_SOURCE_PINS')
        for rel, digest in protocol['pinned_files'].items():
            verify(ROOT / rel, digest)
        for path in (SOURCE, PROTOCOL):
            blob = subprocess.check_output(['git', 'show', receipt['source_commit'] + ':' + str(path.relative_to(ROOT))], cwd=ROOT)
            require(hashlib.sha256(blob).hexdigest() == sha(path), 'RUN_COMMIT_CONTENT_MISMATCH')
        require(receipt['GPU'] is False and receipt['model_forward_calls'] == 0 and receipt['detection_metrics'] == 'NOT_RUN',
                'CPU_ONLY_SCOPE')
        require(receipt['peak_rss_bytes'] <= protocol['resource_limits']['peak_rss_bytes'] and
                receipt['elapsed_seconds'] <= protocol['resource_limits']['wall_seconds'], 'RESOURCE_LIMIT_EXCEEDED')
        require(receipt['fit_invalid_otsu'] == receipt['fit_invalid_quantile'] == [], 'INVALID_FIT_RUN')
        expected_outputs = {'parameters.json', 'geometry_by_seed_cell.csv', 'failure_cases.json', 'normal_failure_cases.png'}
        require(set(receipt['outputs']) == expected_outputs, 'RESULT_ARTIFACT_SET')
        for name, digest in receipt['outputs'].items():
            verify(args.results / name, digest)
        raw_names = [Path(name).name for name in receipt['raw_outputs']]
        require(len(raw_names) == len(set(raw_names)) and set(raw_names) <= {'normal_geometry.csv', 'rejections.csv'} and
                'normal_geometry.csv' in raw_names, 'RAW_ARTIFACT_SET')
        for path, digest in receipt['raw_outputs'].items():
            verify(args.details / Path(path).name, digest)
        old = read(ENTRY / 'member_b/b2_protocol.json')
        for name in ('fit_ids', 'validation_ids', 'references', 'seeds', 'K', 'normal_stress_grid'):
            require(protocol[name] == old[name], 'OLD_ROLE_OR_TRANSFORM_CHANGED:' + name)
        manifest = read(ENTRY / 'evidence/crop6_shift_cpu_preflight_v1/data/manifest.json')['classes']['chewinggum']
        fit_ids, validation_ids = protocol['fit_ids'], protocol['validation_ids']
        reference_ids = [image for images in protocol['references'].values() for image in images]
        identities = fit_ids + validation_ids + reference_ids
        require(len(fit_ids) == len(set(fit_ids)) == len(validation_ids) == len(set(validation_ids)) == 25, '25_25_BUDGET')
        require(len(reference_ids) == len(set(reference_ids)) == 12 and len(set(identities)) == 62, '62_DISJOINT_NORMALS')
        require(all(image.startswith('chewinggum/Data/Images/Normal/') for image in identities), 'NORMAL_CLASS_ONLY')
        require(fit_ids == sorted(manifest['normal_fit'])[:25] and validation_ids == sorted(manifest['normal_fit'])[25:], 'FIT_VALIDATION_ROLE')
        require(protocol['references'] == manifest['references'], 'REFERENCE_ROLE')
        require(not set(identities) & set(manifest['normal_threshold'] + manifest['test']), 'THRESHOLD_TEST_LEAKAGE')
        export = read(ENTRY / 'evidence/crop6_shift_cpu_preflight_v1/data/export_receipt.json')['rgb_sha256']
        expected_identity = {'rgb/' + image: export['rgb/' + image] for image in sorted(identities)}
        require(protocol['input_sha256'] == receipt['input_sha256'] == expected_identity, '62_INPUT_HASH_IDENTITIES')
        require(receipt['normal_budget'] == dict(fit=25, exposed_internal_validation=25, unique_reference=12,
                unique_total=62, threshold=0, test=0), 'RECEIPT_NORMAL_BUDGET')
        require(receipt['independent_confirmation'] is False and receipt['seed_rows_are_repeated_geometry_not_independent'] is True,
                'DEVELOPMENT_OR_SEED_SCOPE')
        rows_text = csv_rows(args.details / 'normal_geometry.csv')
        rows = [parse_row(row) for row in rows_text]
        require(len(rows) == 4050 and receipt['arm_rows'] == 4050 and receipt['unique_transformed_observations'] == 1350,
                '4050_ROWS_1350_OBSERVATIONS')
        lookup = {key(row): row for row in rows}
        require(len(lookup) == len(rows), 'DUPLICATE_GEOMETRY_ROW')
        grid = protocol['normal_stress_grid']
        transforms = list(itertools.product(grid['brightness'], grid['dx'], grid['dy']))
        require(len(transforms) == 27 and protocol['arms'] == list(ARMS), 'FROZEN_MATRIX')
        expected = {(subset, image, arm, brightness, dx, dy) for subset, ids in
                    (('fit', fit_ids), ('validation', validation_ids)) for image in ids for arm in ARMS
                    for brightness, dx, dy in transforms}
        require(set(lookup) == expected, 'FULL_ID_ROLE_ARM_TRANSFORM_MATRIX')
        params = read(args.results / 'parameters.json')
        derived_params = {}
        for label, arm in (('original', ARMS[0]), ('candidate', ARMS[2])):
            fit = [lookup['fit', image, arm, 1., 0, 0] for image in fit_ids]
            require(len(fit) == 25 and all(row['valid'] for row in fit), '25_VALID_CLEAN_FIT')
            derived = {'area_bounds': [.8*min(r['area'] for r in fit), 1.2*max(r['area'] for r in fit)],
                       'absolute_contrast_min': .8*min(r['contrast'] for r in fit),
                       'normalized_contrast_min': .8*min(r['normalized_contrast'] for r in fit)}
            for name in ('absolute_contrast_min', 'normalized_contrast_min'):
                close(params[label][name], derived[name], label + ':' + name)
            for i in (0, 1):
                close(params[label]['area_bounds'][i], derived['area_bounds'][i], label + ':area_bound')
            derived_params[label] = derived
        occupancy = statistics.median(lookup['fit', image, ARMS[0], 1., 0, 0]['bright_occupancy'] for image in fit_ids)
        close(params['frozen_occupancy'], occupancy, 'FIT_ONLY_MEDIAN_OCCUPANCY')
        close(receipt['frozen_occupancy'], occupancy, 'RECEIPT_OCCUPANCY')
        require(set(params['reference_centers']) == set(ARMS), 'REFERENCE_CENTER_ARMS')
        for arm in ARMS:
            require(set(params['reference_centers'][arm]) == {'17', '29', '43'}, 'REFERENCE_SEEDS')
            for center in params['reference_centers'][arm].values():
                require(len(center) == 2 and all(math.isfinite(x) and 0 <= x <= 447 for x in center), 'REFERENCE_CENTER_SANITY')
        require(params['reference_centers'][ARMS[0]] == params['reference_centers'][ARMS[1]], 'SHARED_OLD_REFERENCE_CENTERS')
        main = {(1.,0,0): 'clean', (.7,0,0): 'dim_070', (1.3,0,0): 'bright_130', (1.,12,-8): 'shift_12_m8'}
        shared_exclusions = {'arm', 'reject', 'reject_reason', 'fallback'}
        for row in rows:
            subset, image, arm, brightness, dx, dy = key(row)
            require(row['cell'] == f'b{brightness:g}_dx{dx:g}_dy{dy:g}', 'CELL_KEY')
            require(row['condition'] == main.get((brightness,dx,dy), 'stress_only'), 'CONDITION_KEY')
            require(row['fallback_center_error'] == 'NOT_DEFINED', 'FALLBACK_ERROR_FABRICATED')
            clean = lookup[subset, image, arm, 1., 0, 0]
            light = lookup[subset, image, arm, brightness, 0, 0]
            for name, value in recompute_errors(row, clean, light).items():
                close(row[name], value, 'DECOMPOSITION:' + name)
            if row['valid']:
                require(row['invalid_reason'] == '' and row['center_x'] is not None and row['center_y'] is not None,
                        'VALID_CENTER_FIELDS')
                require(0 < row['area'] < 1 and 0 <= row['center_x'] <= 447 and 0 <= row['center_y'] <= 447,
                        'VALID_AREA_CENTER_RANGE')
                close(row['normalized_contrast'], row['contrast']/row['intensity_range'] if row['intensity_range'] > 1 else 0.,
                      'QUALITY_RATIO')
            else:
                require(row['invalid_reason'] in ('empty_foreground', 'all_foreground') and row['area'] in (0,1),
                        'INVALID_FOREGROUND_REASON')
                require(row['center_x'] is None and row['center_y'] is None and row['contrast'] is None and
                        row['normalized_contrast'] is None, 'INVALID_NOT_ZERO_FILLED')
            fit = derived_params['candidate' if arm == ARMS[2] else 'original']
            reasons = expected_rejection(row, fit)
            require(row['reject_reason'] == ';'.join(reasons) and row['reject'] == bool(reasons), 'REJECT_REASON_RULE')
            require(row['fallback'] == ('whole_only' if reasons else 'none'), 'FALLBACK_DECISION')
            for name in COVERAGE + ('padded_bbox_area_fraction', 'own_clean_support_iou', 'threshold_tie_fraction',
                                    'bright_occupancy', 'saturation_any_channel_fraction', 'zero_any_channel_fraction'):
                require(row[name] is None or 0 <= row[name] <= 1, 'PROPORTION_RANGE:' + name)
            for name in ('component_count', 'selected_component_pixels', 'filled_hole_pixels'):
                require(row[name] >= 0 and row[name] == int(row[name]), 'COMPONENT_INTEGER:' + name)
            close(row['area']*448*448, row['selected_component_pixels']+row['filled_hole_pixels'], 'FILLED_COMPONENT_AREA')
            origin = lookup[subset, image, ARMS[0], 1., dx, dy]
            close(row['effective_dx'], origin['effective_dx'], 'COMMON_NATIVE_DELTA_X')
            close(row['effective_dy'], origin['effective_dy'], 'COMMON_NATIVE_DELTA_Y')
            if dx == 0:
                close(row['effective_dx'], 0., 'ZERO_DX')
            if dy == 0:
                close(row['effective_dy'], 0., 'ZERO_DY')
            if arm == ARMS[1]:
                original = lookup[subset, image, ARMS[0], brightness, dx, dy]
                require(all(row[name] == original[name] for name in row if name not in shared_exclusions),
                        'OLD_QUALITY_ARMS_CHANGED_GEOMETRY')
        rejected = [row for row in rows_text if row['reject'] == 'True']
        require(('rejections.csv' in raw_names) == bool(rejected), 'REJECTION_FILE_PRESENCE')
        if rejected:
            require(csv_rows(args.details / 'rejections.csv') == rejected, 'REJECTION_FILE_NOT_COMPLETE')
        groups = defaultdict(list)
        for row in rows:
            groups[row['subset'], row['arm'], row['cell']].append(row)
        calculated = {group: aggregate(rr) for group, rr in groups.items()}
        actual = csv_rows(args.results / 'geometry_by_seed_cell.csv')
        require(len(actual) == receipt['summary_rows'] == 486, '486_SUMMARIES')
        actual_keys = [(row['subset'], row['arm'], row['cell'], int(row['seed'])) for row in actual]
        require(len(set(actual_keys)) == 486 and set(actual_keys) ==
                {(*group, seed) for group in groups for seed in (17,29,43)}, 'SUMMARY_COMPLETE_MATRIX')
        for row in actual:
            expected_row = calculated[row['subset'], row['arm'], row['cell']]
            require(row['condition'] == groups[row['subset'], row['arm'], row['cell']][0]['condition'], 'SUMMARY_CONDITION')
            for name, expected_value in expected_row.items():
                if isinstance(expected_value, bool):
                    require(boolean(row[name]) == expected_value, 'SUMMARY_BOOLEAN:' + name)
                elif isinstance(expected_value, str):
                    require(row[name] == expected_value, 'SUMMARY_TEXT:' + name)
                elif isinstance(expected_value, int):
                    require(number(row[name]) == expected_value, 'SUMMARY_INTEGER:' + name)
                else:
                    close(number(row[name]), expected_value, 'SUMMARY:' + name)
        gates = {}
        for arm in ARMS:
            failures = sorted(group[2] for group, values in calculated.items()
                              if group[:2] == ('validation', arm) and not values['PASS'])
            gates[arm] = {'PASS': not failures, 'failed_cells': failures}
        require(receipt['rule_gates'] == gates, 'RULE_GATES')
        decision = 'NORMAL_DEVELOPMENT_GEOMETRY_PASS' if gates[ARMS[2]]['PASS'] else 'NO_GO'
        require(receipt['decision'] == decision, 'FINAL_DECISION')
        # Validate the old row parity independently; no producer helper is imported.
        old_rows = csv_rows(ENTRY / 'evidence/crop6_boundary_foreground_v1/chewinggum_localization.csv')
        old_max = 0.
        for old_row in old_rows:
            row = lookup[old_row['subset'], old_row['image'], ARMS[0], 1., int(old_row['dx']), int(old_row['dy'])]
            for left, right in (('error','e_total'), ('area','area'), ('contrast','contrast'), ('center_x','center_x'), ('center_y','center_y')):
                delta = abs(float(old_row[left])-row[right])
                old_max = max(old_max, delta)
                close(row[right], float(old_row[left]), 'ORIGINAL450:' + left)
            require(row['reject'] == boolean(old_row['reject']), 'ORIGINAL450_REJECT')
        require(receipt['old_geometry_parity']['rows'] == 450 and receipt['old_geometry_parity']['checks'] == 2700 and
                receipt['old_geometry_parity']['status'] == 'PASS', 'OLD_PARITY_RECEIPT')
        close(receipt['old_geometry_parity']['maximum_absolute_error'], old_max, 'OLD_PARITY_MAXIMUM')
        prior_summary = csv_rows(ENTRY / 'member_b/b2_results/geometry_by_seed_cell.csv')
        mapping = {'error_p95':'e_total_p95_full', 'error_max':'e_total_max_full', 'reject_count':'reject_count',
                   'reject_rate':'reject_rate', 'support_proxy_recall_min':'support_proxy_recall_min_full',
                   'bbox_proxy_coverage_min':'bbox_proxy_coverage_min_full',
                   'padded_bbox_proxy_coverage_min':'padded_bbox_proxy_coverage_min_full'}
        old_summary_max = 0.
        for prior in prior_summary:
            expected_row = calculated[prior['subset'], prior['arm'], prior['cell']]
            for left, right in mapping.items():
                old_summary_max = max(old_summary_max, abs(float(prior[left])-expected_row[right]))
                close(float(prior[left]), expected_row[right], 'ORIGINAL324:' + left)
            require(boolean(prior['PASS']) == expected_row['PASS'], 'ORIGINAL324_GATE')
        prior_receipt = receipt['old_27_cell_summary_parity']
        require(prior_receipt['rows'] == 324 and prior_receipt['numeric_checks'] == 2268 and prior_receipt['status'] == 'PASS',
                'OLD324_RECEIPT')
        close(prior_receipt['maximum_absolute_error'], old_summary_max, 'OLD324_MAXIMUM')
        def failure_key(row):
            return (-(row['e_total'] if row['e_total'] is not None else float('inf')),
                    row['padded_bbox_proxy_coverage'] if row['padded_bbox_proxy_coverage'] is not None else -1,
                    row['image'], row['cell'])
        expected_cases = sorted((r for r in rows if r['subset'] == 'validation' and r['arm'] == ARMS[2]), key=failure_key)[:6]
        cases = read(args.results / 'failure_cases.json')
        require(len(cases) == 6, 'SIX_FAILURE_CASES')
        for actual_case, expected_case in zip(cases, expected_cases):
            require(actual_case == expected_case, 'FAILURE_SELECTION_OR_VALUES')
        result.update(status='PASS', verification_status='VERIFIED', audited_producer_commit=receipt['source_commit'],
                      decision=decision, independently_recomputed_occupancy=occupancy, independently_recomputed_parameters=derived_params,
                      independently_recomputed_rule_gates=gates, checked_unique_images=62, checked_arm_rows=4050,
                      checked_summaries=486, checked_old_geometry_rows=450, checked_old_summary_rows=324,
                      limitations=['No raw VisA pixels read: receipt input hashes are checked against frozen protocol/export identities, not rehashed from image bytes.',
                                   'Coverage/IoU/precision, intensity statistics, topology and saturation are audited for internal consistency and summary aggregation, not independently reconstructed without pixel masks.',
                                   '12 reference centers have no per-image centers in compact outputs: identity/shape/finite values checked, median cannot be independently recomputed.',
                                   'Native rounding is checked for cross-arm/brightness consistency and old parity; source image dimensions are not re-read.',
                                   'Development normal geometry only; no detector effectiveness or independent confirmation claim.'])
    except Exception as error:
        result.update(status='FAIL', verification_status='CONTRADICTED', error=repr(error))
        raise
    finally:
        result.update(checks=CHECKS, maximum_numeric_difference=MAX_DELTA)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as stream:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
    print(json.dumps({k: result[k] for k in ('status', 'decision', 'checks', 'maximum_numeric_difference')}))


def self_test():
    def r(error=0., reject=False):
        return dict(e_total=error,e_light=error,e_shift=0.,reject=reject,
                    **{name:1. for name in COVERAGE})
    require(quantile([0,10,20,30], .5) == 15, 'SYNTHETIC_MEDIAN')
    require(quantile([0,10,20,30], .95) == 28.499999999999996, 'SYNTHETIC_P95')
    rr = [r() for _ in range(25)]
    require(aggregate(rr)['PASS'], 'SYNTHETIC_PASS')
    rr[-1].update(e_light=None,e_shift=None,reject=True)
    require(aggregate(rr)['invalid_count'] == 1 and not aggregate(rr)['PASS'], 'UNDEFINED_LIGHT_NOT_FILTERED')
    rr = [r() for _ in range(23)] + [r(8,True),r(9,True)]
    s = aggregate(rr)
    require(s['e_total_p95_accepted_only'] == 0 and s['e_total_max_full'] == 9 and not s['PASS'], 'REJECTED_ERROR_NOT_FILTERED')
    s = aggregate([r(2,True) for _ in range(25)])
    require(s['e_total_p95_accepted_only'] is None and not s['PASS'], 'EMPTY_ACCEPTED_NOT_ZERO')
    clean = dict(valid=True,center_x=100.,center_y=200.)
    light = dict(valid=True,center_x=100.,center_y=192.)
    moved = dict(valid=True,center_x=112.,center_y=184.,effective_dx=12.,effective_dy=-8.)
    require(recompute_errors(moved,clean,light) == dict(e_light=8.,e_shift=0.,e_total=8.), 'DECOMPOSITION')
    bad = dict(valid=False,invalid_reason='empty_foreground')
    require(expected_rejection(bad,{}) == ['empty_foreground'], 'INVALID_REJECT')
    fit = dict(area_bounds=[.1,.3],absolute_contrast_min=10.,normalized_contrast_min=.5)
    good = dict(valid=True,touch=False,area=.2,arm=ARMS[2],contrast=20.,intensity_range=40.,normalized_contrast=.5,
                e_total=0.,e_light=0.,e_shift=0.)
    require(expected_rejection(good,fit) == [], 'QUALITY_EQUALITY_ACCEPTS')
    good['normalized_contrast'] = .49
    require(expected_rejection(good,fit) == ['normalized_contrast_or_range'], 'QUALITY_STRICT_REJECTS')
    print(json.dumps(dict(status='PASS', synthetic_checks=CHECKS, real_images_read=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path)
    parser.add_argument('--details', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not all((args.results, args.details, args.output)):
            parser.error('--results --details --output are required')
        audit(args)


if __name__ == '__main__':
    main()
