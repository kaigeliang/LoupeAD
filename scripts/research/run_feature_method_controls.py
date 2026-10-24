"""Same-feature normal-only scoring controls; never imports an encoder or labels.

The immutable original normal experiment is read, not resumed or modified.
PatchCore Eq7 and LDKNN are documented scoring adaptations, not full reproductions.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import time

for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import numpy as np
import prepare_crop_feature_controls as prep
import run_crop_feature_controls as base
import feature_control_methods as methods

METHODS = ('nn_cos_stitch', 'nn_l2_stitch', 'ldknn_l2_selected',
           'ldknn_l2_parent', 'nn_l2_tokenmax', 'patchcore_eq7_l2_tokenmax')
VERSION = 'same-feature-normal-method-controls-v1'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bound(config, name):
    item = config[name]
    path = Path(item['path'])
    require(prep.sha(path) == item['sha256'], 'binding mismatch: ' + name)
    return path


def backend_gate(matcher):
    """Tiny synthetic CPU/backend oracle before reading any real feature file."""
    rng = np.random.default_rng(20261024)
    parent = rng.normal(size=(128, 384)).astype(np.float32)
    parent /= np.linalg.norm(parent, axis=1, keepdims=True)
    parent[:12] = np.eye(1, 384, dtype=np.float32)[0]
    parent[31] = np.eye(1, 384, k=1, dtype=np.float32)[0]
    query = rng.normal(size=(32, 384)).astype(np.float32)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    query[0], query[1] = parent[0], parent[31]
    cpu = methods.FeatureSearch(16, 32)
    target = methods.FeatureSearch(16, 32, matcher=matcher)
    outputs = []
    for search in (cpu, target):
        bank = search.bind(parent)
        nn = search.nested_knn(query, bank, [np.arange(64), np.arange(128)], metric='cosine')
        self_nn = search.knn(parent[:12], bank, k=9, exclude_token_ids=np.arange(12))
        require(not np.any(self_nn.indices == np.arange(12)[:, None]), 'self exclusion failed')
        require(np.array_equal(self_nn.distances, np.zeros((12, 9))), 'duplicate distance failed')
        density = methods.DensityCache(search, bank, 9)
        rho = density.get(nn[-1].indices[:, 0])
        l2 = nn[-1].to_metric('unit_sphere_euclidean')
        signed = methods.ldknn_scores(l2, rho, 1)
        require(signed[1] < 0, 'negative LDKNN score was lost')
        pc = methods.patchcore_image_score(query, bank, search, b=9, nearest=l2)
        outputs.append((nn, self_nn, rho, signed, pc))
    errors = {}
    for j in (0, 1):
        left, right = outputs[0][0][j], outputs[1][0][j]
        require(np.array_equal(left.indices, right.indices), 'CPU/backend nearest ID mismatch')
        errors['nn_' + str(j)] = float(np.abs(left.distances - right.distances).max())
    require(np.array_equal(outputs[0][1].indices, outputs[1][1].indices), 'CPU/backend duplicate tie mismatch')
    errors['density'] = float(np.abs(outputs[0][2] - outputs[1][2]).max())
    errors['signed_ldknn'] = float(np.abs(outputs[0][3] - outputs[1][3]).max())
    errors['patchcore_score'] = abs(outputs[0][4]['score'] - outputs[1][4]['score'])
    require(max(errors.values()) <= 2e-5, 'CPU/backend numerical gate failed')
    return {'status': 'PASS_SYNTHETIC_BACKEND_GATE', 'target': matcher.device, 'tolerance_abs': 2e-5,
            'errors': errors, 'k': 9, 'b': 9, 'self_exclusion_duplicate_ties_signed_scores': 'PASS',
            'real_features_read': False}


def run(config, output, device):
    started = time.monotonic()
    require(config['version'] == VERSION and config['authorized'] is True, 'unauthorized execution')
    require(config['device'] == device, 'device mismatch')
    require(config['methods'] == list(METHODS), 'method set changed')
    require(config['ldknn_k'] == 9 and config['ldknn_alpha'] == 1 and config['patchcore_b'] == 9,
            'frozen parameters changed')
    protocol_path = bound(config, 'protocol')
    protocol = prep.read(protocol_path)
    require(protocol['version'] == VERSION and protocol['scope']['normal_only'] is True,
            'protocol scope mismatch')
    require([m['id'] for m in protocol['methods']] == list(METHODS), 'protocol method mismatch')
    require(0 < config['max_wall_seconds'] <= protocol['resources']['max_wall_seconds']
            and 0 < config['max_gpu_allocated_bytes'] <= protocol['resources']['max_gpu_allocated_bytes']
            and 0 < config['max_similarity_bytes'] <= protocol['resources']['max_similarity_bytes'],
            'resource ceiling exceeds protocol')
    root = Path(__file__).resolve().parent
    require(set(config['source_sha256']) == {'run_feature_method_controls.py', 'feature_control_methods.py',
            'run_crop_feature_controls.py', 'prepare_crop_feature_controls.py'}, 'incomplete source seals')
    for name, digest in config['source_sha256'].items():
        require(prep.sha(root / name) == digest, 'source changed: ' + name)
    plan_path, bundle_path = bound(config, 'plan'), bound(config, 'bundle')
    plan = prep.read(plan_path)
    require(plan['preparation_script_sha256'] == prep.sha(prep.__file__), 'preparation source changed')
    binding, groups, images, weight = prep.source_contract()
    require(plan['source_binding_sha256'] == binding and plan['groups'] == groups
            and plan['expected_images'] == images and plan['weight_sha256'] == weight,
            'original source contract changed')
    require(plan['scope']['conditions'] == ['clean'] and
            plan['scope']['query_roles'] == ['normal_fit', 'normal_threshold'], 'normal scope changed')
    old_receipt = prep.read(bound(config, 'original_receipt'))
    require(old_receipt['status'] == 'NORMAL_MATRIX_COMPLETE' and old_receipt['normal_only'] is True,
            'original matrix incomplete')
    require(old_receipt['plan_sha256'] == prep.sha(plan_path) and
            old_receipt['bundle_sha256'] == prep.sha(bundle_path), 'original input binding mismatch')
    audit = prep.read(bound(config, 'original_audit'))
    require(audit['status'] == 'PASS_SAVED_NORMAL_RESULTS', 'original independent audit absent')
    require(audit['bindings']['run']['receipt_sha256'] == config['original_receipt']['sha256']
            and audit['plan_sha256'] == prep.sha(plan_path) and audit['bundle_sha256'] == prep.sha(bundle_path),
            'independent audit does not bind this original run')
    scalar_path = bound(config, 'original_scalar_rows')
    require(prep.sha(scalar_path) == old_receipt['artifacts']['scalar_rows.jsonl'], 'original score hash changed')
    old = {}
    with scalar_path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['class_name'], row['reference_seed'], row['image_id'], row['arm_id']
            require(key not in old, 'duplicate original row')
            old[key] = row
    require(len(old) == 21600, 'original row count mismatch')
    guard = base.Guard(config)
    bundle = base.Bundle(bundle_path, plan, guard)
    stitch = base.load_stitch(plan)
    import cv2
    cv2.setNumThreads(2)
    resources_before = base.resource_snapshot(device)
    matcher = base.Matcher(config, device, guard)
    backend_check = backend_gate(matcher)
    base.write_json(output / 'backend_gate.json', backend_check)
    search = methods.FeatureSearch.from_matcher(matcher, max_similarity_bytes=config['max_similarity_bytes'])
    require(3 * 131072 * 384 * 4 + 4 * 4096 * 384 * 4 + config['max_similarity_bytes']
            <= config['max_host_working_bytes'], 'estimated bank/query host workspace exceeds cap')
    budgets = [32768, 65536, 131072]
    rows, density_stats, parity = [], [], {'rows': 0, 'top_abs': 0., 'max_abs': 0.}
    # Head parameters are fixed before examining any new method scores.
    with (output / 'method_scalar_rows.jsonl').open('x') as stream:
        for cls, group in plan['groups'].items():
            for seed in plan['scope']['reference_seeds']:
                refs = group['references'][str(seed)]
                index_sets = [prep.nested_indices(refs, n // 128, subset_seed=plan['subset']['seed'])
                              for n in budgets]
                for branch in ('H', 'L'):
                    guard.check()
                    parent = np.concatenate([np.asarray(bundle.array(i, branch)).reshape(-1, 384) for i in refs])
                    bank = search.bind(parent)
                    del parent
                    parent_density = methods.DensityCache(search, bank, k=9, metric='unit_sphere_euclidean')
                    selected = [methods.DensityCache(search, bank, k=9, metric='unit_sphere_euclidean', bank_indices=ix)
                                for ix in index_sets[:-1]] + [parent_density]
                    for image in group['normal_fit'] + group['normal_threshold']:
                        keep, wh = bundle.array(image, 'keep'), bundle.entries[image]['native_wh']
                        for qb in ('H', 'L'):
                            query = bundle.array(image, qb).reshape(-1, 384)
                            matches = search.nested_knn(query, bank, index_sets, k=1, metric='cosine')
                            for n, indices, nn, density in zip(budgets, index_sets, matches, selected):
                                guard.check()
                                arm = f'Q{qb}_B{branch}_N{n}'
                                l2 = nn.to_metric('unit_sphere_euclidean')
                                raw_cos, raw_l2 = nn.distances[:, 0], l2.distances[:, 0]
                                d_selected = density.get(l2.indices[:, 0])
                                d_parent = parent_density.get(l2.indices[:, 0])
                                ld_selected = raw_l2 - d_selected
                                ld_parent = raw_l2 - d_parent
                                if n == 131072:
                                    require(np.array_equal(ld_selected, ld_parent), 'full-bank density null failed')
                                values = {}
                                for method, distances in zip(METHODS[:4], (raw_cos, raw_l2, ld_selected, ld_parent)):
                                    _, scalars = base.map_readout(distances.reshape(4, 32, 32), wh, keep, stitch)
                                    values[method] = scalars
                                original = old[(cls, seed, image, arm)]
                                for key in ('top', 'max'):
                                    error = abs(values['nn_cos_stitch'][key] - original[key])
                                    parity[key + '_abs'] = max(parity[key + '_abs'], error)
                                    require(error <= 2e-5, 'original scalar parity failed')
                                parity['rows'] += 1
                                pc = methods.patchcore_image_score(query, bank, search, b=9,
                                     metric='unit_sphere_euclidean', bank_indices=indices, nearest=l2)
                                require(abs(pc['raw_score'] - float(raw_l2.max())) <= 2e-5, 'PC raw max mismatch')
                                for method, score in [('nn_l2_tokenmax', pc['raw_score']),
                                                       ('patchcore_eq7_l2_tokenmax', pc['score'])]:
                                    values[method] = {'top': score, 'max': score}
                                metadata = {'class_name': cls, 'reference_seed': seed, 'image_id': image,
                                            'role': bundle.entries[image]['role'], 'condition': 'clean', 'arm_id': arm}
                                row = {**metadata, 'methods': values,
                                       'diagnostics': {'pc_weight': pc['weight'], 'pc_query_index': pc['query_index'],
                                                       'pc_reference_index': pc['matched_index'],
                                                       'ld_selected_raw_max': float(ld_selected.max()),
                                                       'ld_parent_raw_max': float(ld_parent.max()),
                                                       'ld_selected_negative_tokens': int((ld_selected < 0).sum()),
                                                       'ld_parent_negative_tokens': int((ld_parent < 0).sum())}}
                                stream.write(json.dumps(row, allow_nan=False) + '\n')
                                for method in METHODS:
                                    rows.append({**metadata, 'arm_id': method + '::' + arm, **values[method]})
                        stream.flush()
                    density_stats.append({'class_name': cls, 'reference_seed': seed, 'bank_branch': branch,
                                          'parent': parent_density.stats,
                                          'selected': {str(n): d.stats for n, d in zip(budgets, selected)}})
                    base.write_json(output / f'progress_{cls}_{seed}_{branch}.json',
                                    {'scalar_groups': parity['rows'], 'method_rows': len(rows),
                                     'elapsed_seconds': time.monotonic() - started, 'density': density_stats[-1]})
                    print(json.dumps({'completed': [cls, seed, branch], 'scalar_groups': parity['rows'],
                                      'elapsed_seconds': round(time.monotonic() - started, 2)}), flush=True)
                    del density, selected, parent_density, bank, matches, nn, l2
    require(parity['rows'] == 21600 and len(rows) == 129600, 'method matrix incomplete')
    expanded = deepcopy(plan)
    expanded['arms'] = [{'id': m + '::' + a['id']} for m in METHODS for a in plan['arms']]
    parameters, calibrated = base.calibrate(rows, expanded)
    require(len(parameters) == 1296, 'incomplete calibration groups')
    base.write_json(output / 'method_calibration.json', parameters)
    base.write_json(output / 'method_normal_scores.json', calibrated)
    base.write_json(output / 'density_statistics.json', density_stats)
    base.write_json(output / 'original_scalar_parity.json', parity)
    guard.check()
    receipt = {'version': VERSION, 'status': 'NORMAL_METHOD_MATRIX_COMPLETE', 'normal_only': True,
               'method_rows': len(rows), 'scalar_groups': parity['rows'], 'calibration_groups': len(parameters),
               'methods': list(METHODS), 'source_sha256': config['source_sha256'], 'backend': matcher.identity,
               'plan_sha256': prep.sha(plan_path), 'bundle_sha256': prep.sha(bundle_path),
               'protocol_sha256': prep.sha(protocol_path),
               'original_receipt_sha256': config['original_receipt']['sha256'],
               'original_audit_sha256': config['original_audit']['sha256'],
               'original_scalar_parity': parity, 'wall_seconds': time.monotonic() - started,
               'backend_gate': backend_check, 'search_statistics': search.stats,
               'verified_feature_file_keys': len(bundle.verified),
               'test_images_read': 0, 'gt_masks_read': 0, 'generalization_metrics_computed': False,
               'resources_before': resources_before, 'resources_after': base.resource_snapshot(device),
               'limitations': config['limitations'], 'isolated_efficiency_benchmark': False,
               'artifacts': {p.name: prep.sha(p) for p in output.iterdir() if p.is_file()}}
    if matcher.torch is not None:
        receipt['peak_gpu_allocated_bytes'] = matcher.torch.cuda.max_memory_allocated()
        receipt['peak_gpu_reserved_bytes'] = matcher.torch.cuda.max_memory_reserved()
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execution', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        result = run(prep.read(args.execution), args.output, args.device)
        result['execution_sha256'] = prep.sha(args.execution)
        base.write_json(args.output / 'receipt.json', result)
        print(json.dumps({'status': result['status'], 'output': str(args.output)}))
    except BaseException as exc:
        base.write_json(args.output / 'failure.json', {'status': 'FAILED', 'error_type': type(exc).__name__,
                        'error': str(exc), 'wall_seconds': time.monotonic() - started,
                        'partial_outputs_not_results': True, 'auto_resume': False})
        raise


if __name__ == '__main__':
    main()
