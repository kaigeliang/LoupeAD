"""Independent audit of the frozen cross-layer correspondence experiment.

No producer import and no encoder calls. The bounded float64 nearest-neighbour
audit checks all bank rows for prespecified query tokens; native rendering and
evaluation replay are documented separately in the final receipt.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '2'

import numpy as np

ARMS = ['deep_hard', 'deep_soft05', 'deep_soft08', 'mid_hard',
        'independent_mean', 'concat', 'deep_to_mid', 'mid_to_deep', 'shuffled']
AP_ARMS = ['deep_to_mid', 'independent_mean', 'concat']
PIXEL = ['pixel_ap', 'pixel_auroc', 'aupro_005', 'aupro_030']
MODES = ['native', 'oracle_00025', 'oracle_001']
HELPER_SHA = '808cc260ca5221486c8f53a7f3ae894cc8bf2d6bbb2e93905bd2a6bb57137cd4'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(array):
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def load_independent_helpers(path, expected):
    """Only the previous independent auditor is eligible, never a producer."""
    assert sha(path) == expected
    spec = importlib.util.spec_from_file_location('frozen_independent_native_helpers', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Checks:
    def __init__(self):
        self.count = 0
        self.max_error = 0.
        self.hashes = {}

    def digest(self, path, expected=None):
        value = sha(path)
        assert expected is None or value == expected, ('SHA', str(path), value, expected)
        self.hashes[str(path)] = value
        return value

    def equal(self, actual, expected, label='', atol=1e-12):
        self.count += 1
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys(), ('KEYS', label)
            for key in expected:
                self.equal(actual[key], expected[key], label + '/' + str(key), atol)
        elif isinstance(expected, (list, tuple)):
            assert len(actual) == len(expected), ('LEN', label)
            for i, (x, y) in enumerate(zip(actual, expected)):
                self.equal(x, y, label + '/' + str(i), atol)
        elif isinstance(expected, (float, np.floating)):
            delta = abs(float(actual) - float(expected))
            assert math.isfinite(delta) and delta <= atol, ('NUMBER', label, actual, expected, atol)
            self.max_error = max(self.max_error, delta)
        else:
            assert actual == expected, ('VALUE', label, actual, expected)


def unit_rows(array):
    array = np.asarray(array, np.float64)
    norm = np.sqrt(np.sum(array * array, axis=-1, keepdims=True))
    assert np.isfinite(array).all() and np.all(norm > 0)
    return array / norm


def scalar_cosine_distance(query, bank):
    """Half squared L2 on saved unit vectors, without re-normalization.

    scipy's direct pairwise distance implementation is independent of the
    producer's GPU norm-plus-dot matrix identity. Saved FP32 normalization is
    not treated as mathematically exact unit length.
    """
    from scipy.spatial.distance import cdist
    query = np.asarray(query, np.float64)
    bank = np.asarray(bank, np.float64)
    assert query.ndim == bank.ndim == 2 and query.shape[1] == bank.shape[1]
    return cdist(query, bank, metric='sqeuclidean') * .5


def formulas(q_deep, q_mid, b_deep, b_mid, deep_scale, mid_scale, permutation):
    """Independent full-bank formula on a bounded set of query tokens."""
    assert deep_scale > 0 and mid_scale > 0
    assert len(b_deep) == len(b_mid)
    perm = np.asarray(permutation, np.int64)
    assert np.array_equal(np.sort(perm), np.arange(len(b_mid)))
    deep = scalar_cosine_distance(q_deep, b_deep)
    mid = scalar_cosine_distance(q_mid, b_mid)
    j_deep = np.argmin(deep, axis=1)
    j_mid = np.argmin(mid, axis=1)
    rows = np.arange(len(q_deep))
    deep_min, mid_min = deep[rows, j_deep], mid[rows, j_mid]
    weighted = .5 * (deep / deep_scale + mid / mid_scale)
    j_concat = np.argmin(weighted, axis=1)
    result = {
        'deep': deep_min,
        'mid': mid_min,
        'independent_mean': .5 * (deep_min / deep_scale + mid_min / mid_scale),
        'concat': weighted[rows, j_concat],
        'deep_to_mid': weighted[rows, j_deep],
        'mid_to_deep': weighted[rows, j_mid],
        'shuffled': .5 * (deep_min / deep_scale + mid[rows, perm[j_deep]] / mid_scale),
        'deep_index': j_deep, 'mid_index': j_mid, 'concat_index': j_concat,
        'mid_at_deep': mid[rows, j_deep],
        'deep_at_mid': deep[rows, j_mid],
        'mid_at_shuffled_deep': mid[rows, perm[j_deep]],
        'gap_deep': np.partition(deep, 1, axis=1)[:, 1] - deep_min,
        'gap_mid': np.partition(mid, 1, axis=1)[:, 1] - mid_min,
        'gap_concat': np.partition(weighted, 1, axis=1)[:, 1] - weighted[rows, j_concat],
    }
    assert np.all(result['independent_mean'] <= result['concat'] + 1e-12)
    assert np.all(result['concat'] <= result['deep_to_mid'] + 1e-12)
    assert np.all(result['concat'] <= result['mid_to_deep'] + 1e-12)
    return result


def fixed_token_indices(count, selected=8):
    """Endpoints and evenly spaced indices, fixed before source/result access."""
    assert count > 0 and selected > 0
    return np.unique(np.linspace(0, count - 1, min(selected, count), dtype=np.int64))


def source_bootstrap_indices(labels, draws, seed):
    """Source indices, with N/A case mix fixed; seeds never resampled separately."""
    labels = np.asarray(labels, bool)
    normal, anomaly = np.flatnonzero(~labels), np.flatnonzero(labels)
    assert len(normal) and len(anomaly)
    rng = np.random.default_rng(seed)
    return np.concatenate([normal[rng.integers(len(normal), size=(draws, len(normal)))],
                           anomaly[rng.integers(len(anomaly), size=(draws, len(anomaly)))]], axis=1)


def audit_source_metadata(root, cohort_path):
    root, cohort_path = Path(root), Path(cohort_path)
    cohort = read(cohort_path)
    C = Checks()
    C.digest(cohort_path)
    assert cohort['classes'] == ['cashew', 'pcb1']
    for rel, digest in cohort['inputs'].items():
        C.digest(root / rel, digest)
    manifest = read(root / 'research/course/visa12_v1/manifest.json')
    by = {r['image']: r for r in manifest['samples']}
    historical_paths = [
        'research/outputs/p1_cpu_prep/selection_manifest.json',
        'research/outputs/probe_transfer_v1/prior_probe_exclusions.json',
        'research/outputs/probe_transfer_v1/run/manifest.json',
        'research/outputs/probe_confirmation_v1/run/manifest.json',
        'research/outputs/local_view_fusion_v1/run/cache_manifest.json',
    ]

    def identities(node):
        if isinstance(node, dict):
            for value in node.values():
                yield from identities(value)
        elif isinstance(node, list):
            for value in node:
                yield from identities(value)
        elif isinstance(node, str) and node.startswith(('cashew/Data/Images/', 'pcb1/Data/Images/')):
            yield node

    historical = set()
    for rel in historical_paths:
        historical.update(identities(read(root / rel)))
    assert historical == {r['image'] for r in cohort['historical_exclusions']}
    assert len(historical) == 184
    old_file = {by[i]['image_audit']['sha256'] for i in historical}
    old_decoded = {by[i]['image_audit']['decoded_sha256'] for i in historical}
    new_files, new_decoded = set(), set()
    selection = []
    salt = cohort['selection_salt']
    for cls in cohort['classes']:
        for pool in ['calibration_normal', 'query_normal', 'query_anomaly']:
            is_cal = pool == 'calibration_normal'
            label = int(pool == 'query_anomaly')
            eligible = [r for r in by.values() if r['class_name'] == cls
                        and r['role'] == ('calibration' if is_cal else 'test')
                        and r['label'] == label and r['image'] not in historical
                        and r['image_audit']['sha256'] not in old_file
                        and r['image_audit']['decoded_sha256'] not in old_decoded]
            key = lambda r: (hashlib.sha256((salt + '|' + r['image']).encode()).hexdigest(), r['image'])
            eligible.sort(key=key)
            count = 32 if is_cal else 24
            chosen = []
            for row in eligible:
                audit = row['image_audit']
                if audit['sha256'] in new_files or audit['decoded_sha256'] in new_decoded:
                    continue
                chosen.append(row)
                new_files.add(audit['sha256'])
                new_decoded.add(audit['decoded_sha256'])
                if len(chosen) == count:
                    break
            assert len(chosen) == count
            for i, row in enumerate(chosen):
                role = ('fit' if i < 16 else 'cal') if is_cal else 'query'
                selection.append((row['image'], role, row['label'], key(row)[0]))
    saved = [(r['image'], r['role'], r['label'], r['selection_key']) for r in cohort['samples']]
    C.equal(selection, saved, 'source_reselection')
    assert len(selection) == len(new_files) == len(new_decoded) == 160
    p1 = read(root / 'research/outputs/p1_cpu_prep/selection_manifest.json')
    for cls in cohort['classes']:
        for seed in ['17', '29', '43']:
            C.equal(cohort['references_by_seed'][cls][seed],
                    p1['classes'][cls]['references'][seed]['4'], 'K4_reference')
    refs = {image for value in cohort['references_by_seed'].values() for images in value.values() for image in images}
    assert len(refs) == 24 and refs <= historical
    assert refs == {r['image'] for r in cohort['reference_identities']}
    metadata = 0
    for row in cohort['samples'] + cohort['historical_exclusions'] + cohort['reference_identities']:
        original = by[row['image']]
        for key in ['class_name', 'official_split', 'label', 'mask', 'sample_id']:
            C.equal(row[key], original[key], 'metadata/' + key)
        for key, value in row['image_audit'].items():
            C.equal(value, original['image_audit'][key], 'image_metadata/' + key)
        assert row['original_role'] == original['role']
        if row['mask']:
            for key, value in row['mask_file_metadata'].items():
                C.equal(value, original['mask_audit'][key], 'mask_file_metadata/' + key)
        metadata += 1
    return dict(status='INDEPENDENT_SOURCE_METADATA_PASS_REMOTE_BYTES_PENDING',
                input_sha256=C.hashes, compared_fields=C.count, selected_sources=160,
                historical_exclusions=184, unique_reference_sources=24,
                metadata_records=metadata, minimum_encoding_forwards=160 * 4 + 24 * 8,
                new_model_forwards=0, new_rgb_decodes=0, new_gt_decodes=0,
                limitation='Source ID/recorded content reconstruction only; canonical RGB and remote file bytes require preflight. Whole-class prior exposure and unknown acquisition groups remain.')


def indexed(rows, keys):
    result = {tuple(row[key] for key in keys): row for row in rows}
    assert len(rows) == len(result), ('DUPLICATE', keys)
    return result


def independent_grid(z, seed_index, arm):
    deep_scale, mid_scale = z['scales'][seed_index]
    d = z['deep_min'][seed_index].astype(np.float64) / deep_scale
    m = z['mid_min'][seed_index].astype(np.float64) / mid_scale
    if arm in ['deep_hard', 'deep_soft05', 'deep_soft08']:
        views = d
    elif arm == 'mid_hard':
        views = m
    elif arm == 'independent_mean':
        views = (d + m) / 2.
    elif arm == 'concat':
        views = z['concat'][seed_index].astype(np.float64)
    elif arm == 'deep_to_mid':
        views = (d + z['mid_at_deep'][seed_index] / mid_scale) / 2.
    elif arm == 'mid_to_deep':
        views = (m + z['deep_at_mid'][seed_index] / deep_scale) / 2.
    elif arm == 'shuffled':
        views = (d + z['mid_at_shuffle'][seed_index] / mid_scale) / 2.
    else:
        raise ValueError(arm)
    result = np.add.reduce(views, axis=0, dtype=np.float64) / 4.
    if arm not in ['deep_soft05', 'deep_soft08']:
        result[~z['keep']] = 0.
    return result.astype(np.float32)


def native_map(z, seed_index, arm):
    import torch
    from scipy.ndimage import gaussian_filter
    grid = independent_grid(z, seed_index, arm)
    shape = tuple(map(int, z['original_hw']))
    tensor = torch.tensor(grid).reshape(1, 1, *grid.shape)
    resized = torch.nn.functional.interpolate(tensor, shape, mode='bilinear', align_corners=False).numpy()[0, 0]
    result = gaussian_filter(resized, 4., mode='reflect', truncate=4.)
    if arm in ['deep_soft05', 'deep_soft08']:
        mask = torch.tensor(z['keep'].astype(np.float32)).reshape(1, 1, *grid.shape)
        support = torch.nn.functional.interpolate(mask, shape, mode='nearest').numpy()[0, 0] > .5
        result = (result.astype(np.float64) * np.where(support, 1., .5 if arm == 'deep_soft05' else .8)).astype(np.float32)
    return result


def image_score(z, seed_index):
    flat = np.sort(independent_grid(z, seed_index, 'deep_hard').ravel().astype(np.float64))
    # Historical image_score uses the top floor(1%) of all masked-grid cells.
    return float(flat[-max(1, int(len(flat) * .01)):].mean())


def audit_rebuild(args, p, cohort, C, started, budget):
    from PIL import Image
    cache = args.run / 'rebuild01'
    pre = Path(p['preflight_receipt'])
    pre_rec = read(pre)
    rebuild = read(cache / 'receipt.json')
    for rec in [pre_rec, rebuild]:
        C.equal(rec['protocol_sha256'], sha(args.protocol), 'protocol_binding')
        C.equal(rec['cohort_sha256'], p['cohort_sha256'], 'cohort_binding')
        C.equal(rec['runner_sha256'], p['runner_sha256'], 'runner_binding')
        assert rec['gt_decodes'] == 0
    assert pre_rec['status'] == 'PREFLIGHT_PASS' and pre_rec['model_forwards'] == 0
    assert rebuild['status'] == 'CACHE_REBUILT' and rebuild['model_forwards'] == 852
    assert rebuild['training_updates'] == 0 and rebuild['query_native_maps_rendered'] == 0
    assert rebuild['peak_gpu_bytes'] <= p['resources']['gpu_bytes']
    assert rebuild['elapsed_seconds'] < p['resources']['gpu_seconds']
    C.equal(rebuild['model_state_sha256_before'], rebuild['model_state_sha256_after'], 'model_frozen')
    C.digest(pre, rebuild['preflight_receipt_sha256'])
    for rel, value in pre_rec['output_sha256'].items():
        C.digest(pre.parent / rel, value)
    for name, key in [('manifest.json', 'manifest_sha256'), ('banks.json', 'banks_sha256'), ('fit_scales.json', 'fit_scales_sha256')]:
        C.digest(cache / name, rebuild[key])
    for cls, value in rebuild['fit_seal_sha256'].items():
        C.digest(cache / f'fit_seal_{cls}.json', value)
    C.digest(cache / 'receipt.json')
    claim_path = args.run / 'encoder_claim.json'
    C.digest(claim_path, rebuild['encoder_claim_sha256'])
    claim = read(claim_path)
    assert claim['output'] == str(cache.resolve()) and claim['planned_forwards'] == 852
    assert claim['forward_cap'] == 1000 and claim['policy'] == 'ONE_PRODUCTION_REBUILD_NO_AUTOMATIC_RESTART'
    C.equal(claim['protocol_sha256'], sha(args.protocol), 'claim_protocol')
    C.equal(claim['runner_sha256'], p['runner_sha256'], 'claim_runner')
    ledger = [json.loads(line) for line in (cache / 'forward_ledger.jsonl').read_text().splitlines()]
    assert [r['forward'] for r in ledger] == list(range(1, 853))
    assert all(r['event'] == 'RESERVED_BEFORE_ENCODER' for r in ledger)
    expected = []
    for cls in p['classes']:
        expected += [f'reference|{r["image"]}|{angle}' for r in cohort['reference_identities']
                     if r['class_name'] == cls for angle in range(0, 360, 45)]
        rows = sorted([r for r in cohort['samples'] if r['class_name'] == cls],
                      key=lambda r: ({'fit': 0, 'cal': 1, 'query': 2}[r['role']], r['image']))
        expected += [f'{r["role"]}|{r["image"]}|{k}' for r in rows for k in range(4)]
        for image in [i for i in p['sentinel_ids'] if i.startswith(cls + '/')]:
            expected += [f'sentinel|{image}|0', f'legacy_api_parity|{image}']
            expected += [f'sentinel|{image}|{k}' for k in range(1, 4)]
    C.equal([r['reason'] for r in ledger], expected, 'forward_ledger')
    C.digest(cache / 'forward_ledger.jsonl')
    assert len(rebuild['nearest_parity']) == 48 and len(rebuild['sentinel_parity']) == len(rebuild['legacy_api_parity']) == 4
    assert all(r['max_distance_error'] <= 2e-5 for r in rebuild['nearest_parity'])
    assert all(r['max_feature_error'] <= 2e-5 for r in rebuild['legacy_api_parity'])
    assert all(r['max_deep_view_error'] <= 2e-5 and r['keep_and_geometry_equal'] for r in rebuild['sentinel_parity'])
    actual = []
    old = {r['image'] for r in cohort['historical_exclusions']}
    source = {r['image']: r for r in cohort['samples']}
    all_source = {r['image']: r for r in cohort['historical_exclusions'] + cohort['reference_identities'] + cohort['samples']}
    assert len(old) == 184 and len(source) == 160 and not old & source.keys()
    for image, row in sorted(all_source.items()):
        path = Path(p['raw_root']) / image
        C.digest(path, row['image_audit']['sha256'])
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB'))
            assert list(im.size) == row['image_audit']['size_wh']
        actual.append(dict(image=image, file_sha256=row['image_audit']['sha256'],
                           canonical_rgb_sha256=canonical_sha(rgb), native_wh=row['image_audit']['size_wh']))
    C.equal(actual, read(pre.parent / 'identities.json'), 'canonical_identities')
    old_rgb = {r['canonical_rgb_sha256'] for r in actual if r['image'] in old}
    new_rgb = [r['canonical_rgb_sha256'] for r in actual if r['image'] in source]
    assert len(set(new_rgb)) == 160 and not old_rgb & set(new_rgb)
    rows = read(cache / 'manifest.json')
    by = {r['image']: r for r in rows}
    assert len(by) == len(rows) == 160 and by.keys() == source.keys()
    banks = {}
    for bank in read(cache / 'banks.json'):
        cls, seed = bank['class_name'], bank['seed']
        C.digest(cache / bank['file'], bank['sha256'])
        with np.load(cache / bank['file']) as z:
            bd, bm, perm = z['deep'].copy(), z['mid'].copy(), z['middle_permutation'].copy()
        assert bd.dtype == bm.dtype == np.float32 and bd.shape == bm.shape == (bank['rows'], 384)
        assert np.isfinite(bd).all() and np.isfinite(bm).all()
        assert max(np.abs(np.linalg.norm(x.astype(np.float64), axis=1) - 1).max() for x in [bd, bm]) < 2e-6
        offset = 1 + int(hashlib.sha256(f'crosslayer-sham-v1|{cls}|{seed}'.encode()).hexdigest()[:16], 16) % (len(bd) - 1)
        assert np.array_equal(perm, (np.arange(len(bd), dtype=np.int64) + offset) % len(bd))
        C.equal(bank['shuffle_offset'], offset, 'shuffle_offset')
        C.equal(bank['shuffle_sha256'], hashlib.sha256(perm.tobytes()).hexdigest(), 'shuffle_sha')
        assert bank['fixed_points'] == 0 and not np.any(perm == np.arange(len(bd)))
        order = [(image, a) for image in cohort['references_by_seed'][cls][str(seed)] for a in range(0, 360, 45)]
        C.equal([(r['image'], r['angle']) for r in bank['blocks']], order, 'bank_identity_order')
        total = 0
        for block in bank['blocks']:
            assert block['offset'] == total and block['count'] == int(np.prod(block['grid_hw']))
            total += block['count']
        assert total == bank['rows']
        banks[cls, seed] = bd, bm, perm
    assert len(banks) == 6
    scales = indexed(read(cache / 'fit_scales.json'), ['class_name', 'seed'])
    assert len(scales) == 6
    nn_tokens = 0
    gap_summary = {key: dict(tokens=0, exact_zero=0, within_distance_tolerance=0, minimum=None) for key in ['gap_deep', 'gap_mid', 'gap_concat']}
    for row_number, row in enumerate(rows):
        original = source[row['image']]
        for key in ['class_name', 'role', 'label', 'token']:
            C.equal(row[key], original[key], 'cache_identity')
        C.equal(row['rgb_sha256'], original['image_audit']['sha256'], 'cache_rgb')
        C.digest(cache / row['file'], row['sha256'])
        C.digest(cache / row['feature_file'], row['feature_sha256'])
        with np.load(cache / row['file']) as raw:
            z = {k: raw[k] for k in raw.files}
        with np.load(cache / row['feature_file']) as raw:
            feature = {k: raw[k] for k in raw.files}
        grid = tuple(z['grid_hw'])
        assert tuple(z['original_hw']) == tuple(original['image_audit']['size_wh'][::-1])
        for key in ['grid_hw', 'original_hw', 'keep']:
            assert np.array_equal(z[key], feature[key])
        assert z['keep'].dtype == np.bool_ and z['keep'].shape == grid and z['keep'].sum() >= 64
        for key in ['deep', 'mid']:
            assert feature[key].dtype == np.float32 and feature[key].shape == (4, int(np.prod(grid)), 384)
            assert np.isfinite(feature[key]).all()
            assert np.abs(np.linalg.norm(feature[key].astype(np.float64), axis=-1) - 1).max() < 2e-6
        for key in ['deep_min', 'mid_min', 'mid_at_deep', 'deep_at_mid', 'mid_at_shuffle', 'concat', 'gap_deep', 'gap_mid', 'gap_concat']:
            assert z[key].shape == (3, 4, *grid) and z[key].dtype == np.float64
            assert np.isfinite(z[key]).all() and z[key].min() >= 0
        for key in gap_summary:
            record, values = gap_summary[key], z[key]
            record['tokens'] += values.size
            record['exact_zero'] += int((values == 0).sum())
            record['within_distance_tolerance'] += int((values <= 2e-12).sum())
            record['minimum'] = float(values.min()) if record['minimum'] is None else min(record['minimum'], float(values.min()))
        C.equal(z['scales'].tolist(), [[scales[row['class_name'], seed]['deep'], scales[row['class_name'], seed]['mid']] for seed in p['seeds']], 'cached_scales')
        for si, seed in enumerate(p['seeds']):
            bd, bm, perm = banks[row['class_name'], seed]
            sd, sm = z['scales'][si]
            independent = .5 * (z['deep_min'][si] / sd + z['mid_min'][si] / sm)
            asym = .5 * (z['deep_min'][si] / sd + z['mid_at_deep'][si] / sm)
            reverse = .5 * (z['mid_min'][si] / sm + z['deep_at_mid'][si] / sd)
            assert np.all(independent <= z['concat'][si] + 1e-12)
            assert np.all(z['concat'][si] <= asym + 1e-12)
            assert np.all(z['concat'][si] <= reverse + 1e-12)
            for key in ['index_deep', 'index_mid', 'index_concat']:
                assert z[key].shape == (3, 4, *grid) and np.issubdtype(z[key].dtype, np.integer)
                assert z[key][si].min() >= 0 and z[key][si].max() < len(bd)
            for view in range(4):
                idx = fixed_token_indices(int(np.prod(grid)), 8)
                result = formulas(feature['deep'][view, idx], feature['mid'][view, idx], bd, bm, sd, sm, perm)
                mapping = dict(deep='deep_min', mid='mid_min', mid_at_deep='mid_at_deep', deep_at_mid='deep_at_mid',
                               mid_at_shuffled_deep='mid_at_shuffle', concat='concat',
                               deep_index='index_deep', mid_index='index_mid', concat_index='index_concat')
                mapping.update({k: k for k in ['gap_deep', 'gap_mid', 'gap_concat']})
                for formula_key, field in mapping.items():
                    # Production stores grids after inverse query rotation.
                    actual = np.rot90(z[field][si, view], view).ravel()[idx]
                    C.equal(actual.tolist(), result[formula_key].tolist(), 'bounded_nn/' + field, atol=2e-12)
                nn_tokens += len(idx)
            if row['role'] == 'fit':
                rec = next(r for r in scales[row['class_name'], seed]['image_records'] if r['image'] == row['image'])
                means = [[float(z['deep_min'][si, view].mean()), float(z['mid_min'][si, view].mean())] for view in range(4)]
                C.equal(means, rec['per_view_mean'], 'fit_means')
                C.equal(np.mean(means, axis=0).tolist(), rec['per_image_mean'], 'fit_image_mean')
        budget()
        if row_number % 8 == 7:
            print('AUDIT_MATCHING', row_number + 1, 'tokens', nn_tokens, 'seconds', round(time.monotonic() - started, 2), flush=True)
    assert nn_tokens == 160 * 3 * 4 * 8
    for cls in p['classes']:
        seal = read(cache / f'fit_seal_{cls}.json')
        assert seal['class_name'] == cls and seal['status'] == 'NORMAL_FIT_SCALES_SEALED'
        assert seal['gt_decodes'] == seal['query_encoded'] == 0
        C.equal(seal['protocol_sha256'], sha(args.protocol), 'fit_seal_protocol')
        C.equal(seal['fit_feature_sha256'], {r['image']: r['feature_sha256'] for r in rows if r['class_name'] == cls and r['role'] == 'fit'}, 'fit_seal_features')
        C.equal(seal['bank_sha256'], {str(r['seed']): r['sha256'] for r in read(cache / 'banks.json') if r['class_name'] == cls}, 'fit_seal_banks')
        C.equal(seal['scales'], [scales[cls, s] for s in p['seeds']], 'fit_seal_scales')
        assert seal['model_forwards_so_far'] == (160 if cls == 'cashew' else 586)
        for seed in p['seeds']:
            rec = scales[cls, seed]
            expected_ids = sorted(r['image'] for r in rows if r['class_name'] == cls and r['role'] == 'fit')
            C.equal(rec['fit_ids'], expected_ids, 'fit_ids')
            value = np.median([r['per_image_mean'] for r in rec['image_records']], axis=0)
            assert np.isfinite(value).all() and value.min() > 1e-12
            C.equal([rec['deep'], rec['mid']], value.tolist(), 'median_scale')
    for check in rebuild['sentinel_parity']:
        C.digest(cache / check['feature_file'], check['feature_sha256'])
    for sentinel in pre_rec['sentinels']:
        C.digest(Path(p['old_cache']) / sentinel['file'], sentinel['sha256'])
    return cache, rows, source, rebuild, dict(rgb_identities=len(all_source), bounded_full_bank_query_tokens=nn_tokens,
                                            source_caches=len(rows), paired_layer_banks=len(banks), fit_scale_pairs=len(scales),
                                            full_cache_gap_diagnostics=gap_summary,
                                            legacy_float32_index_disagreements=sum(r['index_disagreements'] for r in rebuild['nearest_parity']))


def audit_native(args, p, cache, rows, source, C, H, budget):
    """Re-render every normal-calibration/query map from primitive caches."""
    from PIL import Image
    prepared, evaluated = args.run / 'prepared01', args.run / 'evaluate01'
    seal, receipt = read(prepared / 'seal.json'), read(evaluated / 'receipt.json')
    assert seal['status'] == 'NORMAL_ONLY_FIT_AND_CAL_SEALED'
    assert receipt['status'] == 'COMPLETE_DEVELOPMENT_NOT_BASELINE_REPLACEMENT'
    for rec in [seal, receipt]:
        assert rec['model_forwards'] == 0 and rec['gpu_used'] is False
        C.equal(rec['protocol_sha256'], sha(args.protocol), 'native_protocol')
        C.equal(rec['cohort_sha256'], p['cohort_sha256'], 'native_cohort')
        C.equal(rec['runner_sha256'], p['runner_sha256'], 'native_runner')
        C.digest(cache / 'manifest.json', rec['cache_manifest_sha256'])
        for rel, digest in rec['output_sha256'].items():
            C.digest((prepared if rec is seal else evaluated) / rel, digest)
    C.digest(prepared / 'seal.json', receipt['prepare_seal_sha256'])
    C.digest(cache / 'fit_scales.json', seal['fit_scales_sha256'])
    C.equal(receipt['evaluator_sha256'], p['evaluator_sha256'], 'evaluator_binding')
    C.equal(seal['fit_ids'], sorted(r['image'] for r in rows if r['role'] == 'fit'), 'prepare_fit_sources')
    C.equal(seal['cal_ids'], sorted(r['image'] for r in rows if r['role'] == 'cal'), 'prepare_cal_sources')
    assert seal['gt_decodes'] == seal['query_maps_rendered'] == 0
    assert receipt['gt_decodes'] == 48
    assert set(seal['output_sha256']) == {'thresholds.json', 'image_gates.json', 'normal_profiles.json', 'cal_loo.json'}
    thresholds = indexed(read(prepared / 'thresholds.json'), ['class_name', 'seed', 'arm'])
    gates = indexed(read(prepared / 'image_gates.json'), ['class_name', 'seed'])
    profiles = indexed(read(prepared / 'normal_profiles.json'), ['class_name', 'seed', 'arm', 'image'])
    loo = indexed(read(prepared / 'cal_loo.json'), ['class_name', 'seed', 'arm', 'removed'])
    assert [len(x) for x in [thresholds, gates, profiles, loo]] == [54, 6, 864, 288]
    metrics = indexed(read(evaluated / 'metrics.json'), ['class_name', 'seed', 'arm'])
    numeric = indexed(read(evaluated / 'numeric.json'), ['class_name', 'seed', 'arm'])
    oracle = indexed(read(evaluated / 'oracle_thresholds.json'), ['class_name', 'seed', 'arm', 'mode'])
    obs = indexed(read(evaluated / 'observations.json'), ['class_name', 'seed', 'arm', 'mode', 'image'])
    components = indexed(read(evaluated / 'components.json'), ['class_name', 'seed', 'arm', 'mode', 'image', 'component'])
    assert [len(x) for x in [metrics, numeric, oracle, obs]] == [54, 54, 108, 7776]
    identities, all_queries = [], {}
    native_maps = normal_maps = checked_components = 0
    for cls in p['classes']:
        calibration = sorted([r for r in rows if r['class_name'] == cls and r['role'] == 'cal'], key=lambda r: r['image'])
        arrays = []
        for r in calibration:
            with np.load(cache / r['file']) as z:
                arrays.append({k: z[k] for k in z.files})
        for si, seed in enumerate(p['seeds']):
            scores = [image_score(z, si) for z in arrays]
            gate = gates[cls, seed]
            C.equal(gate['cal_ids'], [r['image'] for r in calibration], 'gate_sources')
            C.equal(gate['scores'], scores, 'gate_scores')
            C.equal(gate['threshold'], max(scores), 'gate_threshold')
            assert gate['strict_greater'] is True
            for arm in ARMS:
                sorts = [np.sort(native_map(z, si, arm).ravel()) for z in arrays]
                normal_maps += len(sorts)
                rec = thresholds[cls, seed, arm]
                assert rec['alpha'] == p['alpha']
                C.equal(rec['cal_ids'], [r['image'] for r in calibration], 'threshold_sources')
                H.certificate(sorts, rec, C)
                C.equal(rec['fp_max'], max(rec['fp_per_image']), 'cal_tail')
                for row, fp in zip(calibration, rec['fp_per_image']):
                    C.equal(profiles[cls, seed, arm, row['image']]['fp_area'], fp, 'normal_profile')
                if arm in AP_ARMS:
                    for i, row in enumerate(calibration):
                        entry = loo[cls, seed, arm, row['image']]
                        H.certificate([a for j, a in enumerate(sorts) if j != i], entry, C)
                        C.equal(entry['heldout_fp'], H.fractions([sorts[i]], entry['threshold'])[0], 'cal_loo_holdout')
                budget()
        del arrays
        query = sorted([r for r in rows if r['class_name'] == cls and r['role'] == 'query'], key=lambda r: r['image'])
        all_queries[cls] = query
        gtdata = []
        for row in query:
            src = source[row['image']]
            shape = tuple(src['image_audit']['size_wh'][::-1])
            if src['mask']:
                path = Path(p['raw_root']) / src['mask']
                C.digest(path, src['mask_file_metadata']['sha256'])
                with Image.open(path) as im:
                    g = np.asarray(im.convert('L')) > 0
            else:
                g = np.zeros(shape, bool)
            assert g.shape == shape and bool(g.any()) == bool(row['label'])
            data = H.gt_components(g)
            gtdata.append(data)
            _, labels, areas, boxes, small, n = data
            for k in range(1, n + 1):
                identities.append(dict(class_name=cls, image=row['image'], component=k, area=int(areas[k]), small=k in small, bbox_yx=boxes[k]))
        for si, seed in enumerate(p['seeds']):
            fixed_scores = {}
            for row in query:
                with np.load(cache / row['file']) as z:
                    fixed_scores[row['image']] = image_score(z, si)
            for arm in ARMS:
                maps = []
                for row in query:
                    with np.load(cache / row['file']) as z:
                        maps.append(native_map(z, si, arm))
                native_maps += len(maps)
                assert all(m.dtype == np.float32 and np.isfinite(m).all() and m.min() >= 0 for m in maps)
                lo, hi = min(float(m.min()) for m in maps), max(float(m.max()) for m in maps)
                hist = H.histogram(maps, gtdata, 131072, lo, hi)
                with np.load(evaluated / f'hist_{cls}_{seed}_{arm}.npz') as z:
                    assert np.array_equal(z['positive'], hist[0]) and np.array_equal(z['negative'], hist[1])
                    assert np.allclose(z['region_mass'], hist[2], rtol=0, atol=1e-12)
                    C.equal([int(z['regions']), float(z['lo']), float(z['hi'])], [hist[3], lo, hi], 'histogram_scope')
                expected = H.hist_metrics(*hist)
                C.equal({k: metrics[cls, seed, arm][k] for k in PIXEL}, expected, 'pixel_metrics')
                coarse = H.hist_metrics(*H.histogram(maps, gtdata, 65536, lo, hi))
                num = numeric[cls, seed, arm]
                C.equal(num['exact_subset_ids'], p['exact_subset_ids'][cls], 'exact_subset_identity')
                for metric in PIXEL:
                    C.equal(num['per_metric'][metric]['hist_delta'], abs(coarse[metric] - expected[metric]), 'hist_numeric')
                    assert 0 <= num['per_metric'][metric]['subset_exact_delta'] <= 1
                flags = [k for k in PIXEL if max(num['per_metric'][k].values()) > .001]
                C.equal(num['uncertain_metrics'], flags, 'numeric_flags')
                if arm in AP_ARMS:
                    for bins in [8192, 131072]:
                        pos, neg = H.per_source_hist(maps, gtdata, bins, lo, hi)
                        with np.load(evaluated / f'source_hist_{cls}_{seed}_{arm}_{bins}.npz') as z:
                            assert np.array_equal(z['positive'], pos) and np.array_equal(z['negative'], neg)
                            C.equal(z['source_ids'].tolist(), [r['image'] for r in query], 'source_hist_identity')
                            C.equal([float(z['lo']), float(z['hi'])], [lo, hi], 'source_hist_scale')
                sorts = [np.sort(m.ravel()) for m, row in zip(maps, query) if not row['label']]
                settings = {'native': thresholds[cls, seed, arm]['threshold']}
                for mode, alpha in p['oracle_alphas'].items():
                    cert = oracle[cls, seed, arm, mode]
                    assert cert['alpha'] == alpha and cert['role'] == 'QUERY_NORMAL_ORACLE_NOT_DEPLOYABLE'
                    H.certificate(sorts, cert, C)
                    C.equal(cert['fp_max'], max(cert['fp_per_image']), 'oracle_tail')
                    settings[mode] = cert['threshold']
                for mode, threshold in settings.items():
                    for row, m, data in zip(query, maps, gtdata):
                        image, y = row['image'], bool(row['label'])
                        pred = m > threshold
                        g, labels, areas, boxes, small, n = data
                        fixed_threshold = gates[cls, seed]['threshold']
                        decision = fixed_scores[image] > fixed_threshold
                        hits = 0
                        for k in range(1, n + 1):
                            y0, x0, y1, x1 = boxes[k]
                            coverage = float(pred[y0:y1, x0:x1][labels[y0:y1, x0:x1] == k].mean())
                            hit = coverage >= .1
                            hits += int(hit and k in small)
                            expected_component = dict(class_name=cls, image=image, component=k, area=int(areas[k]), small=k in small,
                                bbox_yx=boxes[k], seed=seed, arm=arm, mode=mode, coverage=coverage, hit=hit, joint=bool(hit and decision))
                            C.equal(components[cls, seed, arm, mode, image, k], expected_component, 'native_component')
                            checked_components += 1
                        expected_obs = dict(class_name=cls, image=image, seed=seed, arm=arm, mode=mode, threshold=threshold,
                            anomaly=y, fp_area=None if y else float(pred.mean()), gt_pixel_recall=float(pred[g].mean()) if y else None,
                            small_hits=hits, fixed_image_gate=decision, fixed_image_score=fixed_scores[image], fixed_image_threshold=fixed_threshold)
                        C.equal(obs[cls, seed, arm, mode, image], expected_obs, 'native_observation')
                print('AUDIT_NATIVE', cls, seed, arm, flush=True)
                budget()
    C.equal(read(evaluated / 'component_identity.json'), identities, 'component_identity')
    assert checked_components == len(components) and normal_maps == 864 and native_maps == 2592
    return all_queries, dict(calibration_maps=normal_maps, query_maps=native_maps,
                             component_events=checked_components, pixel_metric_groups=len(metrics),
                             query_gt_decodes=48, exact_subset_boundary='Source IDs, histogram differences and flag propagation audited; exact raw-score subset sort is not independently rerun.')


def audit_aggregates(evaluated, p, C):
    observations = read(evaluated / 'observations.json')
    events = read(evaluated / 'components.json')
    metrics = read(evaluated / 'metrics.json')
    summary = read(evaluated / 'summary.json')
    assert len(summary) == 81
    for rec in summary:
        cls, arm, mode = rec['class_name'], rec['arm'], rec['mode']
        classes = p['classes'] if cls == 'macro' else [cls]
        oo = [r for r in observations if r['class_name'] in classes and r['arm'] == arm and r['mode'] == mode]
        cc = [r for r in events if r['class_name'] in classes and r['arm'] == arm and r['mode'] == mode]
        ss = [r for r in cc if r['small']]
        nn = [r['fp_area'] for r in oo if not r['anomaly']]
        aa = [r['gt_pixel_recall'] for r in oo if r['anomaly']]
        C.equal(rec['normal_fp_mean'], float(np.mean(nn)), 'summary_fp')
        C.equal(rec['normal_fp_max'], max(nn), 'summary_fp_tail')
        C.equal(rec['gt_pixel_recall'], float(np.mean(aa)), 'summary_recall')
        coverage = [np.mean([r['coverage'] for r in cc if r['class_name'] == c]) for c in classes if any(r['class_name'] == c for r in cc)]
        C.equal(rec['all_region_coverage'], float(np.mean(coverage)) if coverage else None, 'class_macro_coverage')
        C.equal([rec['small_hits'], rec['small_joint_hits'], rec['small_events']],
                [sum(r['hit'] for r in ss), sum(r['joint'] for r in ss), len(ss)], 'pooled_small_events')
        assert rec['small_count_scope'] == 'Pooled component x seed events; not independent samples.'
        for key in PIXEL:
            by_class = [np.mean([r[key] for r in metrics if r['class_name'] == c and r['arm'] == arm]) for c in classes]
            C.equal(rec[key], float(np.mean(by_class)), 'class_macro_metric')
    paired = read(evaluated / 'paired.json')
    assert len(paired) == 72
    rng = np.random.default_rng(p['bootstrap_seed'])
    draws = {(c, y): rng.integers(24, size=(p['bootstrap_draws'], 24)) for c in p['classes'] for y in [False, True]}
    for rec in paired:
        cls, control, mode = rec['class_name'], rec['control'], rec['mode']
        classes = p['classes'] if cls == 'macro' else [cls]
        left = indexed([r for r in observations if r['class_name'] in classes and r['arm'] == 'deep_to_mid' and r['mode'] == mode], ['image', 'seed'])
        right = indexed([r for r in observations if r['class_name'] in classes and r['arm'] == control and r['mode'] == mode], ['image', 'seed'])
        sources = []
        for image in sorted({k[0] for k in left}):
            first = left[image, p['seeds'][0]]
            key = 'gt_pixel_recall' if first['anomaly'] else 'fp_area'
            delta = sum(left[image, s][key] - right[image, s][key] for s in p['seeds']) / len(p['seeds'])
            sources.append(dict(image=image, class_name=first['class_name'], anomaly=first['anomaly'], delta=delta))
        C.equal(rec['source_deltas'], sources, 'paired_source_vectors')
        for y, key in [(False, 'normal_fp'), (True, 'gt_pixel_recall')]:
            values = [[x['delta'] for x in sources if x['class_name'] == c and x['anomaly'] == y] for c in classes]
            C.equal(rec[key + '_difference'], float(np.mean(values)), 'paired_point')
            if mode == 'native':
                bs = np.mean([np.asarray(v)[draws[c, y]].mean(axis=1) for c, v in zip(classes, values)], axis=0)
                C.equal(rec[key + '_conditional_interval'], np.quantile(bs, [.025, .975]).tolist(), 'paired_interval')
        le = indexed([r for r in events if r['class_name'] in classes and r['arm'] == 'deep_to_mid' and r['mode'] == mode and r['small']], ['image', 'seed', 'component'])
        re = indexed([r for r in events if r['class_name'] in classes and r['arm'] == control and r['mode'] == mode and r['small']], ['image', 'seed', 'component'])
        assert le.keys() == re.keys()
        keys = sorted(le)
        gained = [list(k) for k in keys if le[k]['hit'] and not re[k]['hit']]
        lost = [list(k) for k in keys if re[k]['hit'] and not le[k]['hit']]
        C.equal(rec['small_gained'], gained, 'small_gains')
        C.equal(rec['small_lost'], lost, 'small_losses')
        C.equal(rec['small_events'], len(keys), 'small_event_count')
        C.equal(rec['small_hit_rate_difference'], (len(gained) - len(lost)) / len(keys) if keys else None, 'small_pooled_point')
        if mode == 'native':
            numerator = np.zeros(p['bootstrap_draws'])
            denominator = np.zeros(p['bootstrap_draws'])
            for c in classes:
                ids = sorted(r['image'] for r in sources if r['class_name'] == c and r['anomaly'])
                nv = np.array([sum(int(le[k]['hit']) - int(re[k]['hit']) for k in keys if k[0] == image) / 3 for image in ids])
                dv = np.array([sum(k[0] == image for k in keys) / 3 for image in ids])
                numerator += nv[draws[c, True]].sum(axis=1)
                denominator += dv[draws[c, True]].sum(axis=1)
            valid = denominator > 0
            interval = np.quantile(numerator[valid] / denominator[valid], [.025, .975]).tolist() if valid.any() else None
            C.equal(rec['small_hit_conditional_interval'], interval, 'small_source_cluster_interval')
            C.equal(rec['small_hit_bootstrap_nonempty_draws'], int(valid.sum()), 'small_nonempty_draws')
    return dict(summary_rows=len(summary), paired_rows=len(paired))


def audit_ap(evaluated, p, queries, C, H, budget):
    """Independent histogram AP arithmetic, source draws and macro aggregation."""
    rng = np.random.default_rng(p['bootstrap_seed'])
    draws, weights = {}, {}
    with np.load(evaluated / 'ap_bootstrap_draws.npz') as saved:
        for cls in p['classes']:
            rows = queries[cls]
            normal = np.array([i for i, r in enumerate(rows) if not r['label']])
            anomaly = np.array([i for i, r in enumerate(rows) if r['label']])
            draws[cls] = np.concatenate([normal[rng.integers(24, size=(2000, 24))], anomaly[rng.integers(24, size=(2000, 24))]], axis=1)
            assert np.array_equal(saved['indices_' + cls], draws[cls])
            C.equal(saved['source_ids_' + cls].tolist(), [r['image'] for r in rows], 'bootstrap_identities')
            weights[cls] = np.array([np.bincount(row, minlength=48) for row in draws[cls]], np.float64)
        results = {}
        for arm in AP_ARMS:
            result = {}
            for cls in p['classes']:
                coarse_draws, fine_draws, points, coarse_points, leave = [], [], [], [], []
                for seed in p['seeds']:
                    for bins, n in [(8192, 2000), (131072, 64)]:
                        with np.load(evaluated / f'source_hist_{cls}_{seed}_{arm}_{bins}.npz') as z:
                            pos, neg = z['positive'], z['negative']
                        vals = []
                        for start in range(0, n, 16):
                            w = weights[cls][start:min(start + 16, n)]
                            vals.extend(H.ap_count(w @ pos, w @ neg).tolist())
                            budget()
                        point = float(H.ap_count(pos.sum(axis=0), neg.sum(axis=0)))
                        if bins == 8192:
                            coarse_draws.append(vals)
                            coarse_points.append(point)
                        else:
                            fine_draws.append(vals)
                            points.append(point)
                            positive, negative = pos.sum(axis=0), neg.sum(axis=0)
                            leave.append([float(H.ap_count(positive - a, negative - b)) for a, b in zip(pos, neg)])
                result[cls] = dict(coarse=np.mean(coarse_draws, axis=0), fine=np.mean(fine_draws, axis=0),
                                   point=float(np.mean(points)), coarse_point=float(np.mean(coarse_points)), leave=np.mean(leave, axis=0))
                print('AUDIT_AP', arm, cls, flush=True)
            result['macro'] = {key: np.mean([result[c][key] for c in p['classes']], axis=0) for key in ['coarse', 'fine', 'point', 'coarse_point']}
            C.equal(saved['ap_' + arm].tolist(), result['macro']['coarse'].tolist(), 'macro_bootstrap_draws')
            C.equal(saved['ap_high_' + arm].tolist(), result['macro']['fine'].tolist(), 'macro_fine_draws')
            results[arm] = result
    records = read(evaluated / 'ap_bootstrap.json')
    assert len(records) == 2 and [r['control'] for r in records] == AP_ARMS[1:]
    for rec in records:
        control = rec['control']
        a, b = results['deep_to_mid']['macro'], results[control]['macro']
        delta = a['coarse'] - b['coarse']
        errors = np.abs(delta[:64] - (a['fine'] - b['fine']))
        point, coarse = float(a['point'] - b['point']), float(a['coarse_point'] - b['coarse_point'])
        sensitivity = max(abs(point - coarse), float(errors.max()))
        for key, value in [('point_difference_131072', point), ('point_difference_8192', coarse),
                           ('fullsample_numeric_difference', abs(point - coarse)), ('bootstrap_mean', float(delta.mean())),
                           ('empirical_numeric_sensitivity', sensitivity)]:
            C.equal(rec[key], value, 'bootstrap_record/' + key)
        C.equal(rec['conditional_interval_8192'], np.quantile(delta, [.025, .975]).tolist(), 'bootstrap_interval')
        C.equal(rec['matched_draw_numeric_errors'], errors.tolist(), 'matched_fine_errors')
        assert rec['draws'] == 2000 and rec['high_resolution_draws'] == 64 and rec['numeric_uncertain'] == bool(sensitivity > .001)
        per_class, leaves = [], []
        for cls in p['classes']:
            ca, cb = results['deep_to_mid'][cls], results[control][cls]
            per_class.append(dict(class_name=cls, point_difference_131072=ca['point'] - cb['point'],
                                  conditional_interval_8192=np.quantile(ca['coarse'] - cb['coarse'], [.025, .975]).tolist()))
            others = sum(results['deep_to_mid'][k]['point'] - results[control][k]['point'] for k in p['classes'] if k != cls)
            for i, row in enumerate(queries[cls]):
                leaves.append(dict(image=row['image'], class_name=cls, anomaly=bool(row['label']),
                                   delta=float((ca['leave'][i] - cb['leave'][i] + others) / len(p['classes']))))
        C.equal(rec['per_class'], per_class, 'class_bootstrap')
        C.equal(rec['source_leave_one_out'], leaves, 'source_leave_one_out_macro_weights')
    return dict(bootstrap_source_draws=2000, matched_fine_draws=64, primary_contrasts=2, leave_one_source_out=96)


def audit(args):
    started = time.monotonic()
    C = Checks()
    p = read(args.protocol)
    assert p['status'] == 'FROZEN' and p['arms'] == ARMS and p['classes'] == ['cashew', 'pcb1'] and p['seeds'] == [17, 29, 43]
    assert p['resources']['planned_forwards'] == 852 and p['resources']['forward_cap'] == 1000
    assert p['bootstrap_draws'] == 2000 and p['bootstrap_check_draws'] == 64 and p['alpha'] == .001
    assert p['oracle_alphas'] == {'oracle_00025': .00025, 'oracle_001': .001}
    C.digest(args.protocol)
    C.digest(args.producer, p['runner_sha256'])
    C.digest(args.evaluator, p['evaluator_sha256'])
    cohort_path = args.protocol.parent / p['cohort_file']
    C.digest(cohort_path, p['cohort_sha256'])
    C.digest(args.native_helper, HELPER_SHA)
    for path, digest in p['bound_files'].items():
        C.digest(Path(path), digest)
    for helper in p['helper_sources'].values():
        C.digest(Path(helper['path']), helper['sha256'])
    H = load_independent_helpers(args.native_helper, HELPER_SHA)
    import torch
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    def budget():
        assert time.monotonic() - started < p['resources']['audit_seconds'], 'INDEPENDENT_AUDIT_TIME_BUDGET'
    cache, rows, sources, rebuild, counts = audit_rebuild(args, p, read(cohort_path), C, started, budget)
    queries, native_counts = audit_native(args, p, cache, rows, sources, C, H, budget)
    evaluated = args.run / 'evaluate01'
    counts.update(native_counts)
    counts.update(audit_aggregates(evaluated, p, C))
    counts.update(audit_ap(evaluated, p, queries, C, H, budget))
    budget()
    return dict(status='INDEPENDENT_NATIVE_AUDIT_PASS', auditor_sha256=sha(__file__),
                compared_fields=C.count, maximum_numeric_error=C.max_error, input_sha256=C.hashes,
                counts=counts, new_model_forwards=0, gpu_used=False, elapsed_seconds=time.monotonic() - started,
                boundary='Native maps/calibration/histograms/operating events/aggregation/bootstrap independently recomputed from bound saved primitives. Full-bank NN checked for exactly 8 deterministic tokens per view/source/seed, not every token; no independent encoder execution. Shared torch bilinear and scipy Gaussian kernels; frozen prior independent metric helpers. Exact raw-score subset sort was not repeated. Development evidence does not establish baseline replacement.')


def selftest():
    C = Checks()
    rng = np.random.default_rng(2026102906)
    asym_differs_from_concat = False
    for _ in range(32):
        qd, qm = unit_rows(rng.normal(size=(7, 9))), unit_rows(rng.normal(size=(7, 9)))
        bd, bm = unit_rows(rng.normal(size=(11, 9))), unit_rows(rng.normal(size=(11, 9)))
        sd, sm = rng.uniform(.1, 3., size=2)
        permutation = np.roll(np.arange(11), 3)
        result = formulas(qd, qm, bd, bm, sd, sm, permutation)
        # Weighted concatenation has constant norms: half its squared Euclidean
        # distance equals .5 * (cosine_deep/sd + cosine_mid/sm).
        qq = np.concatenate([qd / np.sqrt(2 * sd), qm / np.sqrt(2 * sm)], axis=1)
        bb = np.concatenate([bd / np.sqrt(2 * sd), bm / np.sqrt(2 * sm)], axis=1)
        distances = ((qq[:, None, :] - bb[None, :, :]) ** 2).sum(-1) / 2
        C.equal(result['concat'].tolist(), distances.min(1).tolist(), 'weighted_concat_identity')
        assert np.any(np.abs(result['deep_to_mid'] - result['independent_mean']) > 1e-6)
        asym_differs_from_concat |= bool(np.any(np.abs(result['deep_to_mid'] - result['concat']) > 1e-6))
        # Small scalar loops are a distinct implementation from the matrix path.
        for i in range(7):
            d = [max(0., 1 - sum(float(x) * float(y) for x, y in zip(qd[i], b))) for b in bd]
            m = [max(0., 1 - sum(float(x) * float(y) for x, y in zip(qm[i], b))) for b in bm]
            jd, jm = min(range(11), key=lambda k: d[k]), min(range(11), key=lambda k: m[k])
            C.equal(float(result['deep_to_mid'][i]), (d[jd] / sd + m[jd] / sm) / 2, 'asym_scalar')
            C.equal(float(result['mid_to_deep'][i]), (d[jm] / sd + m[jm] / sm) / 2, 'reverse_scalar')
            C.equal(float(result['shuffled'][i]), (d[jd] / sd + m[permutation[jd]] / sm) / 2, 'sham_scalar')
    assert asym_differs_from_concat
    # Duplicate bank rows must select the first canonical row, including across
    # a hypothetical production chunk boundary.
    q = np.eye(3, dtype=np.float64)
    b = np.vstack([q, q])
    result = formulas(q, q, b, b, 1., 1., np.roll(np.arange(6), 1))
    C.equal(result['deep_index'].tolist(), [0, 1, 2], 'argmin_ties')
    C.equal(result['mid_index'].tolist(), [0, 1, 2], 'argmin_ties_mid')
    C.equal(result['concat_index'].tolist(), [0, 1, 2], 'argmin_ties_concat')
    labels = [False] * 24 + [True] * 24
    draws = source_bootstrap_indices(labels, 2000, 20261029)
    assert (draws[:, :24] < 24).all() and (draws[:, 24:] >= 24).all()
    assert np.array_equal(draws, source_bootstrap_indices(labels, 2000, 20261029))
    assert fixed_token_indices(1024).tolist() == [0, 146, 292, 438, 584, 730, 876, 1023]
    return dict(status='INDEPENDENT_MATH_SELFTEST_PASS', checks=C.count,
                max_numeric_error=C.max_error, random_formula_cases=32,
                bootstrap_draws=2000, model_forwards=0, gpu_used=False,
                auditor_sha256=sha(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--source-check', action='store_true')
    ap.add_argument('--root', type=Path)
    ap.add_argument('--cohort', type=Path)
    ap.add_argument('--protocol', type=Path)
    ap.add_argument('--run', type=Path)
    ap.add_argument('--producer', type=Path)
    ap.add_argument('--evaluator', type=Path)
    ap.add_argument('--native-helper', type=Path, default=Path(__file__).with_name('audit_adaptive_softmask_validation.py'))
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    if args.selftest:
        result = selftest()
    elif args.source_check:
        result = audit_source_metadata(args.root, args.cohort)
    else:
        assert all(getattr(args, name) is not None for name in ['protocol', 'run', 'producer', 'evaluator', 'output'])
        try:
            result = audit(args)
        except Exception as error:
            failure = args.output.with_suffix('.failure.json')
            with failure.open('x') as f:
                json.dump(dict(status='INDEPENDENT_AUDIT_FAILURE', error=repr(error), auditor_sha256=sha(__file__),
                               model_forwards=0, gpu_used=False), f, indent=2, sort_keys=True)
            raise
    if args.output:
        assert not args.output.exists()
        with args.output.open('x') as f:
            json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
