"""Independent audits of D037 exports; never fit/select a candidate for evaluation.

--portable checks frozen splits, scalar formulae and sklearn point metrics without
raw maps. --maps additionally reconstructs all 120 spatial fits and every primary
derived pixel from the immutable server caches. Neither oracle imports a P3 core
or evaluator. The portable audit alone does not validate local_C/local_H against
pixels, bootstrap intervals, or pixel metrics.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import math
import os

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/course_p3_hotspot_v1'
OLD = ROOT / 'research/outputs/course_p3_readout_v1'
BASE = ROOT / 'research/outputs/course_p1p2'
RUN = ROOT / 'runs/course_p3_hotspot_v1'
RAW = ROOT / 'runs/course_p1p2_v1/predictions'
CONFIGS = ('ac_common448', 'ad_common448_k4_s17', 'ad_common448_k4_s29', 'ad_common448_k4_s43')
BASE_ARMS = ('B0', 'B1', 'B2', 'B3', 'B4', 'P')
SPATIAL_ARMS = (*BASE_ARMS, 'C', 'H')
SCALAR_SPLITS = tuple(f'{i:02}' for i in range(16))
SPATIAL_SPLITS = ('primary', '00', '01', '02', '03')
TOLERANCE = 1e-12


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(4 * 1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else Path(path).open()) as stream:
        return json.load(stream)


def table(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def signature(path):
    value = Path(path).stat()
    return [value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_ino]


def image_key(image):
    return hashlib.sha256(image.encode()).hexdigest()[:20]


def close(actual, expected, context, errors=None):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, (context, actual.shape, expected.shape)
    assert np.isfinite(actual).all() and np.isfinite(expected).all(), context
    error = float(np.max(np.abs(actual - expected))) if actual.size else 0.
    assert error <= TOLERANCE, (context, error, TOLERANCE)
    if errors is not None:
        errors[0] = max(errors[0], error)


def quantile_sorted(ordered, fraction):
    """Linear quantile with an explicit neighboring-order-statistic formula."""
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    left, right = ordered[lower], ordered[upper]
    # Evaluate from the nearer endpoint to reduce cancellation.
    return left + weight * (right - left) if weight < .5 else right - (1. - weight) * (right - left)


def scalar_fit(values):
    assert len(values) == 50 and all(math.isfinite(x) for x in values)
    ordered = sorted(values)
    median = quantile_sorted(ordered, .5)
    iqr = quantile_sorted(ordered, .75) - quantile_sorted(ordered, .25)
    floor = 1e-6 * max(1., max(abs(x) for x in values))
    return dict(median=median, scale=max(iqr, floor), iqr=iqr, floor=floor,
                floor_triggered=iqr < floor)


def record_input(inputs, path, expected=None):
    digest = sha(path)
    if expected is not None:
        assert digest == expected, ('Changed audit input', str(path))
    relative = str(Path(path).relative_to(ROOT))
    if relative in inputs:
        assert inputs[relative] == digest, ('Input changed during audit', relative)
    inputs[relative] = digest
    return digest


def context():
    inputs = {}
    protocol = read(OUT / 'execution_protocol.json')
    record_input(inputs, OUT / 'execution_protocol.json')
    for name, expected in protocol['source_sha256'].items():
        record_input(inputs, ROOT / name, expected)
    assert tuple(protocol['configs']) == CONFIGS
    assert tuple(protocol['arms']) == SPATIAL_ARMS
    assert tuple(protocol['scalar_splits']) == SCALAR_SPLITS
    assert tuple(protocol['spatial_splits']) == SPATIAL_SPLITS
    assert protocol['normal_fit'] == protocol['normal_threshold'] == 50
    assert protocol['alpha'] == .05 and protocol['threshold_rank'] == 49
    assert protocol['derived_map_dtype'] == 'float64'
    manifest = read(BASE / 'manifest.json')
    splits = read(OUT / 'normal_splits.json')
    assert len(manifest['classes']) == 6
    assert set(splits) == set(('primary', *SCALAR_SPLITS))
    samples = {row['image']: row for row in manifest['samples']}
    assert len(samples) == len(manifest['samples'])
    for split_id, classes in splits.items():
        assert set(classes) == set(manifest['classes'])
        for cls, group in classes.items():
            calibration = manifest['classes'][cls]['calibration']
            prefix = 'p3-readout-v1|' if split_id == 'primary' else f'p3-calibration-stability-v1|{split_id}|'
            expected = sorted(calibration, key=lambda image: hashlib.sha256((prefix + image).encode()).hexdigest())
            fit, threshold = group['normal_fit'], group['normal_threshold']
            assert len(fit) == len(threshold) == 50
            assert len(set(fit + threshold)) == 100 and set(fit + threshold) == set(calibration)
            assert fit == expected[:50] and threshold == expected[50:], (split_id, cls)
            assert all(samples[image]['class_name'] == cls and samples[image]['role'] == 'calibration'
                       and samples[image]['label'] == 0 for image in fit + threshold)
    return inputs, protocol, manifest, samples, splits


def score_inputs(inputs, spatial, split_id):
    if spatial:
        receipt_path = OUT / f'score_receipts/{split_id}.json'
        receipt = read(receipt_path)
        assert receipt['records'] == 6240 and receipt['split_id'] == split_id
        score_path, parameter_path = OUT / f'scores/{split_id}.json.gz', OUT / f'parameters/{split_id}.json'
        score_hash, parameter_hash = receipt['scores_sha256'], receipt['parameters_sha256']
        if split_id == 'primary':
            record_input(inputs, OUT / 'derived_inventory.json.gz', receipt['derived_inventory_sha256'])
    else:
        receipt_path = OUT / 'stability/score_receipt.json'
        receipt = read(receipt_path)
        assert tuple(receipt['splits']) == SCALAR_SPLITS and receipt['records_per_split'] == 6240
        assert set(receipt['scores_sha256']) == set(receipt['parameters_sha256']) == set(SCALAR_SPLITS)
        score_path = OUT / f'stability/scores/{split_id}.json.gz'
        parameter_path = OUT / f'stability/parameters/{split_id}.json'
        score_hash, parameter_hash = receipt['scores_sha256'][split_id], receipt['parameters_sha256'][split_id]
    assert receipt['labels_used_for_fit_or_threshold'] is False
    assert receipt['gt_masks_read'] == receipt['new_model_forward'] == 0
    record_input(inputs, receipt_path)
    record_input(inputs, score_path, score_hash)
    record_input(inputs, parameter_path, parameter_hash)
    return read(score_path), read(parameter_path)


def receipt(path, inputs, result):
    for name, expected in inputs.items():
        assert sha(ROOT / name) == expected, ('Audit input changed before receipt', name)
    canonical = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    document = dict(status='PASS', verifier_sha256=sha(__file__), input_sha256=inputs,
                    result_sha256=hashlib.sha256(canonical).hexdigest(), result=result,
                    result_hash_scope='SHA256 of canonical sorted-key compact JSON result; receipt is not self-hashed')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)
    print(json.dumps(dict(status='PASS', receipt=str(path.relative_to(ROOT)), **result)), flush=True)


def portable():
    from sklearn.metrics import average_precision_score, roc_auc_score
    inputs, protocol, manifest, samples, splits = context()
    features = {(row['configuration'], row['image']): row for row in read(OLD / 'scalar_features.json.gz')}
    original = {(row['configuration'], row['image']): row for row in read(OLD / 'scores.json.gz')}
    original_parameters = read(OLD / 'parameters.json')
    expected_keys = {(cid, image) for cid in CONFIGS for image, sample in samples.items()
                     if sample['role'] in ('test', 'calibration')}
    assert len(features) == len(original) == len(expected_keys) == 6240
    assert set(features) == set(original) == expected_keys
    for (_, image), row in features.items():
        assert row['role'] == samples[image]['role'] and row['class_name'] == samples[image]['class_name']
    metric_tables = {}
    for spatial, path, expected_count, verification in (
        (False, OUT / 'stability/per_class.csv', 2304, OUT / 'stability/verification.json'),
        (True, OUT / 'per_class.csv', 960, OUT / 'image_verification.json'),
    ):
        proof = read(verification)
        assert proof['status'] == 'VERIFIED'
        record_input(inputs, verification)
        for name, expected in proof['output_sha256'].items():
            record_input(inputs, verification.parent / name, expected)
        rows = table(path)
        metric_tables[spatial] = {(r['split_id'], r['configuration'], r['class_name'], r['arm']): r for r in rows}
        assert len(rows) == len(metric_tables[spatial]) == expected_count
    errors = [0.]
    checked, threshold_checks, metric_checks, parity_checks = 0, 0, 0, 0
    observed_metrics = {False: set(), True: set()}
    for spatial, split_ids, arms in ((False, SCALAR_SPLITS, BASE_ARMS), (True, SPATIAL_SPLITS, SPATIAL_ARMS)):
        for split_id in split_ids:
            rows, parameters = score_inputs(inputs, spatial, split_id)
            bykey = {(r['configuration'], r['image']): r for r in rows}
            assert len(rows) == len(bykey) == 6240 and set(bykey) == expected_keys
            assert set(parameters) == set(CONFIGS)
            for row in rows:
                key = row['configuration'], row['image']
                assert 'label' not in row
                assert set(row['scores']) == set(row['decisions']) == set(arms)
                for field in ('class_name', 'role', 'global_score', 'local_max', 'top1', 'map_sha256'):
                    assert row[field] == features[key][field], (split_id, key, field)
            for cid in CONFIGS:
                assert set(parameters[cid]) == set(manifest['classes'])
                for cls, group in splits[split_id].items():
                    block = [r for r in rows if r['configuration'] == cid and r['class_name'] == cls]
                    par = parameters[cid][cls]
                    branch_fields = {'global': 'global_score', 'local': 'local_max'}
                    if spatial:
                        branch_fields.update(C='local_C', H='local_H')
                    fit = {}
                    for branch, field in branch_fields.items():
                        fit[branch] = scalar_fit([bykey[cid, image][field] for image in group['normal_fit']])
                        for name, value in fit[branch].items():
                            if isinstance(value, bool):
                                assert par['fit'][branch][name] == value
                            else:
                                close(par['fit'][branch][name], value, (split_id, cid, cls, branch, name), errors)
                    calculated = {}
                    for row in block:
                        z = {branch: (row[field] - fit[branch]['median']) / fit[branch]['scale']
                             for branch, field in branch_fields.items()}
                        values = dict(B0=row['global_score'], B1=row['global_score'], B2=row['local_max'],
                                      B3=row['top1'], B4=(z['global'] + z['local']) / 2, P=max(z['global'], z['local']))
                        if spatial:
                            values.update(C=max(z['global'], z['C']), H=max(z['global'], z['H']))
                        close(row['z_global'], z['global'], 'z_global', errors)
                        close(row['z_local'], z['local'], 'z_local', errors)
                        for arm in arms:
                            close(row['scores'][arm], values[arm], (split_id, cid, row['image'], arm), errors)
                            checked += 1
                            if spatial and split_id == 'primary' and arm in BASE_ARMS:
                                prior = original[cid, row['image']]
                                assert row['scores'][arm] == prior['scores'][arm]
                                assert row['decisions'][arm] == prior['decisions'][arm]
                                parity_checks += 1
                        calculated[row['image']] = values
                    assert set(par['thresholds']) == set(arms)
                    for arm in arms:
                        ids = group['normal_fit'] + group['normal_threshold'] if arm == 'B0' else group['normal_threshold']
                        rank = math.ceil((len(ids) + 1) * .95)
                        assert rank == (96 if arm == 'B0' else 49)
                        threshold = sorted(calculated[image][arm] for image in ids)[rank - 1]
                        close(par['thresholds'][arm], threshold, (split_id, cid, cls, arm, 'threshold'), errors)
                        threshold_checks += 1
                        if spatial and split_id == 'primary' and arm in BASE_ARMS:
                            assert par['thresholds'][arm] == original_parameters[cid][cls]['thresholds'][arm]
                        for row in block:
                            assert row['decisions'][arm] in (0, 1)
                            assert row['decisions'][arm] == int(calculated[row['image']][arm] > threshold)
                        tests = sorted((r for r in block if r['role'] == 'test'), key=lambda r: r['image'])
                        labels = np.array([samples[r['image']]['label'] for r in tests], dtype=bool)
                        values = np.array([calculated[r['image']][arm] for r in tests])
                        predicted = values > threshold
                        measured = dict(threshold=threshold, image_auroc=roc_auc_score(labels, values),
                                        image_ap=average_precision_score(labels, values), fpr=predicted[~labels].mean(),
                                        recall=predicted[labels].mean(), TP=int((predicted & labels).sum()),
                                        FP=int((predicted & ~labels).sum()), FN=int((~predicted & labels).sum()),
                                        TN=int((~predicted & ~labels).sum()))
                        metric_key = split_id, cid, cls, arm
                        exported = metric_tables[spatial][metric_key]
                        for name, value in measured.items():
                            close(float(exported[name]), value, (*metric_key, name), errors)
                        observed_metrics[spatial].add(metric_key)
                        metric_checks += 1
                    if spatial:
                        assert set(par['map_thresholds']) == {'M', 'C', 'H'}
                        for arm, field in (('M', 'local_max'), ('C', 'local_C'), ('H', 'local_H')):
                            threshold = sorted(bykey[cid, image][field] for image in group['normal_threshold'])[48]
                            close(par['map_thresholds'][arm], threshold, (split_id, cid, cls, arm, 'map threshold'), errors)
                            threshold_checks += 1
            print(f'portable {"spatial" if spatial else "stability"}/{split_id}: scalar formulae and metrics PASS', flush=True)
    assert checked == 848640 and parity_checks == 37440
    assert metric_checks == 3264 and threshold_checks == 3624
    assert all(observed_metrics[spatial] == set(metric_tables[spatial]) for spatial in (False, True))
    receipt(OUT / 'portable_verification.json', inputs, dict(
        scalar_score_and_decision_checks=checked, threshold_checks=threshold_checks,
        spatial_class_arm_metrics_checked=960, stability_class_arm_metrics_checked=2304,
        primary_original_arm_exact_checks=parity_checks, max_absolute_error=errors[0],
        normal_split_and_budget='17 predetermined 50/50 splits verified, primary plus 16 stability',
        metric_oracle='Direct sklearn AUROC/AP and confusion counts; independent hand-written scalar quantiles',
        scope='local_C/local_H are frozen scalar inputs here; no raw-map, bootstrap-CI, or pixel-metric validation',
        new_model_forward=0, gpu_used=False))


def immutable_array(path, inventory, names):
    relative = str(path.relative_to(ROOT))
    before = signature(path)
    assert before == inventory[relative]['stat'], ('Changed map stat', relative)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in names}
    assert signature(path) == before, ('Map changed during read', relative)
    for name, value in arrays.items():
        assert value.shape == (448, 448) and np.isfinite(value).all(), (relative, name)
    return arrays


def maps():
    inputs, _, manifest, _, splits = context()
    source = read(OLD / 'source_inventory.json.gz')
    primary_receipt = read(OUT / 'score_receipts/primary.json')
    record_input(inputs, OUT / 'derived_inventory.json.gz', primary_receipt['derived_inventory_sha256'])
    derived = read(OUT / 'derived_inventory.json.gz')
    assert len(source) == 12480 and len(derived) == 6240
    for inventory in (source, derived):
        for name, expected in inventory.items():
            assert signature(ROOT / name) == expected['stat'], name
    errors, fit_checks, map_checks, local_checks, negative, above_one = [0.], 0, 0, 0, 0, 0
    for split_id in SPATIAL_SPLITS:
        rows, parameters = score_inputs(inputs, True, split_id)
        bykey = {(r['configuration'], r['image']): r for r in rows}
        assert len(bykey) == len(rows) == 6240
        for cid in CONFIGS:
            for cls, group in splits[split_id].items():
                def source_path(image):
                    return RAW / cid / cls / (image_key(image) + '.npz')
                normals = np.stack([immutable_array(source_path(image), source, ('map',))['map'].astype(np.float64)
                                    for image in group['normal_fit']])
                ordered = np.sort(normals, axis=0)
                b = quantile_sorted(ordered, .5)
                v = quantile_sorted(ordered, .75) - quantile_sorted(ordered, .25)
                epsilon = 1e-6 * max(1., float(np.abs(normals).max()))
                shared_floor = float(quantile_sorted(np.sort(v.ravel()), .5))
                d = np.maximum(v, max(shared_floor, epsilon))
                del normals, ordered
                par = parameters[cid][cls]
                fit_path = ROOT / par['fit_map_path']
                record_input(inputs, fit_path, par['fit_map_sha256'])
                with np.load(fit_path, allow_pickle=False) as saved:
                    assert set(saved.files) == {'b', 'v', 'd', 'epsilon', 'shared_floor'}
                    for name, value in (('b', b), ('v', v), ('d', d)):
                        assert saved[name].dtype == np.dtype('float64')
                        close(saved[name], value, (split_id, cid, cls, name), errors)
                    close(saved['epsilon'], epsilon, 'spatial epsilon', errors)
                    close(saved['shared_floor'], shared_floor, 'spatial shared floor', errors)
                spatial = par['spatial']
                expected_stats = dict(epsilon=epsilon, shared_floor=shared_floor,
                    shared_floor_trigger_fraction=float((v < shared_floor).mean()),
                    v_below_epsilon_fraction=float((v < epsilon).mean()),
                    effective_epsilon_floor_fraction=float((v < epsilon).mean()) if epsilon >= shared_floor else 0.,
                    d_min=float(d.min()), d_median=float(quantile_sorted(np.sort(d.ravel()), .5)), d_max=float(d.max()))
                for name, value in expected_stats.items():
                    close(spatial[name], value, (split_id, cid, cls, name), errors)
                fit_checks += 1
                if split_id == 'primary':
                    block = [r for r in rows if r['configuration'] == cid and r['class_name'] == cls]
                    for row in block:
                        original = immutable_array(source_path(row['image']), source, ('map',))['map'].astype(np.float64)
                        expected = {'C': original - b}
                        expected['H'] = expected['C'] / d
                        path = RUN / 'maps' / cid / cls / (image_key(row['image']) + '.npz')
                        saved = immutable_array(path, derived, ('C', 'H'))
                        for arm in ('C', 'H'):
                            assert saved[arm].dtype == np.dtype('float64'), (row['image'], arm, saved[arm].dtype)
                            close(saved[arm], expected[arm], (cid, row['image'], arm), errors)
                            close(row['local_' + arm], float(expected[arm].max()), (cid, row['image'], 'local_' + arm), errors)
                            negative += int(np.count_nonzero(saved[arm] < 0))
                            above_one += int(np.count_nonzero(saved[arm] > 1))
                            local_checks += 1
                        close(row['local_max'], float(original.max()), 'original local maximum', errors)
                        assert row['map_sha256'] == source[str(source_path(row['image']).relative_to(ROOT))]['sha256']
                        map_checks += 1
                print(f'maps {split_id}/{cid}/{cls}: independent spatial fit and applicable primary pixels PASS', flush=True)
    assert fit_checks == 120 and map_checks == 6240 and local_checks == 12480
    for inventory in (source, derived):
        for name, expected in inventory.items():
            assert signature(ROOT / name) == expected['stat'], ('Map changed during audit', name)
    receipt(OUT / 'map_formula_verification.json', inputs, dict(
        independent_spatial_fits_checked=fit_checks, primary_derived_map_pairs_checked=map_checks,
        local_C_H_checks=local_checks, derived_pixel_values_checked=map_checks * 2 * 448 * 448,
        negative_derived_values_preserved=negative, above_one_derived_values_preserved=above_one,
        max_absolute_error=errors[0], absolute_tolerance=TOLERANCE,
        source_files_stat_unchanged=len(source), derived_map_files_stat_unchanged=len(derived),
        formula_oracle='np.sort axis=0 and explicit linear order-statistic interpolation; no P3 core imported',
        scope='All 120 b/v/d fits reconstructed; all primary C/H pixels and maxima checked; immutable stat checks, no redundant full-map hash pass',
        pixel_metrics_or_bootstrap_intervals_recomputed=False, new_model_forward=0, gpu_used=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--portable', action='store_true')
    mode.add_argument('--maps', action='store_true')
    args = parser.parse_args()
    portable() if args.portable else maps()
