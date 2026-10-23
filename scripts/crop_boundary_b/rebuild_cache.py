#!/usr/bin/env python3
"""Bounded CUDA-only reproduction adapter; never invokes the frozen six-class CLI.

preflight is CPU-only. run is one attempt in a NEW directory and first gates all
normal calibration rows before any test encoding. No CPU/MPS fallback is offered.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
ENTRY = REPO / 'research/outputs/p3_crop_boundary_v1'
OLD = ENTRY / 'evidence/crop6_v1'
PROTOCOL = ENTRY / 'member_b/rebuild_protocol.json'
CLASSES = ('capsules', 'chewinggum')
SEEDS = (17, 29, 43)
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temp, path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def source_check():
    p = read(PROTOCOL)
    for name, digest in p['pinned_files'].items():
        require(sha(REPO / name) == digest, 'PIN_MISMATCH: ' + name)
    require(sha(Path(__file__)) == p['adapter_sha256'], 'ADAPTER_CHANGED_AFTER_FREEZE')
    m = read(OLD / 'assets/manifest.json')
    require(m['K'] == 4 and m['seeds'] == list(SEEDS), 'K_SEEDS_CHANGED')
    require(m['conditions'] == list(CONDITIONS), 'CONDITIONS_CHANGED')
    for c in CLASSES:
        s = m['classes'][c]
        groups = [set(s[k]) for k in ('normal_fit', 'normal_threshold', 'test')]
        require(len(groups[0]) == len(groups[1]) == 50, 'NORMAL_BUDGET')
        require(all(not a & b for i, a in enumerate(groups) for b in groups[i + 1:]), 'SPLIT_OVERLAP')
        for seed in SEEDS:
            refs = s['references'][str(seed)]
            require(len(refs) == len(set(refs)) == 4, 'REFERENCE_K')
            require(not set(refs) & set.union(*groups), 'REFERENCE_OVERLAP')
        rows = [r for r in m['records'] if r['class_name'] == c]
        expected = [(i, 'clean', 'normal_fit') for i in s['normal_fit']]
        expected += [(i, 'clean', 'normal_threshold') for i in s['normal_threshold']]
        expected += [(i, condition, 'test') for condition in CONDITIONS for i in s['test']]
        require([(r['image'], r['condition'], r['group']) for r in rows] == expected, 'ROW_ORDER_OR_ID_MISMATCH')
        for seed in SEEDS:
            directory = OLD / 'groups' / f'{c}_s{seed}'
            receipt = read(directory / 'score_receipt.json')
            for name in ('index.json', 'parameters.json', 'scores.json'):
                require(sha(directory / name) == receipt['artifacts'][name], 'HISTORICAL_ANCHOR_CORRUPT')
            require(read(directory / 'index.json') == [dict(**r, seed=seed) for r in rows], 'HISTORICAL_INDEX_MISMATCH')
    require(sum(r['class_name'] in CLASSES for r in m['records']) == 1440, 'TWO_CLASS_MATRIX')
    return p, m


def required_assets(manifest):
    inv = read(OLD / 'assets_inventory.json')
    images = set()
    for c in CLASSES:
        s = manifest['classes'][c]
        images.update(s['normal_fit'] + s['normal_threshold'] + s['test'])
        images.update(x for rr in s['references'].values() for x in rr)
    names = {'rgb/' + image for image in images}
    names.update('clean_baseline/' + c + '.npz' for c in CLASSES)
    names.update(name for name in inv if name.startswith(('third_party/', 'weights/')))
    names.update(('parity.npz', 'manifest.json'))
    return {name: inv[name] for name in sorted(names)}


def inspect_environment():
    versions = {}
    for package in ('numpy', 'scipy', 'pillow', 'opencv-python', 'torch', 'torchvision', 'scikit-learn', 'einops', 'timm', 'omegaconf'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    result = dict(os=platform.platform(), machine=platform.machine(), python=sys.version,
                  packages=versions, cuda_available=False, mps_available=False,
                  visibility_scope='Current tool subprocess; sandbox may hide MPS. A false MPS probe does not establish absence of Apple GPU; compare local_environment_assets.json outside-sandbox probe.')
    try:
        import torch
        result.update(cuda_available=torch.cuda.is_available(), cuda_build=torch.version.cuda,
                      mps_available=bool(hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()))
    except Exception as e:
        result['torch_error'] = repr(e)
    if shutil.which('nvidia-smi'):
        for key, query in [('gpu', '--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu'),
                           ('processes', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory')]:
            proc = subprocess.run(['nvidia-smi', query, '--format=csv,noheader'], capture_output=True, text=True)
            result[key] = proc.stdout.strip() if proc.returncode == 0 else {'error': proc.stderr.strip()}
    else:
        result['nvidia_smi'] = 'MISSING'
    return result


def preflight(assets, output_parent):
    p, manifest = source_check()
    inventory = required_assets(manifest)
    missing, invalid, verified = [], [], []
    for name, item in inventory.items():
        path = assets / name
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            invalid.append(name)
        else:
            verified.append(name)
    env = inspect_environment()
    blockers = []
    if missing or invalid:
        blockers.append('REQUIRED_ASSET_IDENTITY_INCOMPLETE')
    if not env['cuda_available'] or env.get('nvidia_smi') == 'MISSING':
        blockers.append('CUDA_GPU_REQUIRED_NO_CPU_OR_MPS_FALLBACK')
    essential = ('numpy', 'scipy', 'pillow', 'opencv-python', 'torch', 'torchvision', 'scikit-learn')
    if any(env['packages'][x] is None for x in essential):
        blockers.append('REQUIRED_DEPENDENCIES_MISSING')
    parent = output_parent.resolve()
    while not parent.exists():
        parent = parent.parent
    free = shutil.disk_usage(parent).free
    if free < p['budget']['minimum_free_output_bytes']:
        blockers.append('INSUFFICIENT_FREE_OUTPUT_DISK')
    return dict(evidence_id='CBB-REBUILD-PREFLIGHT-001', evidence_type='OUR_EXPERIMENT',
                verification='BLOCKED' if blockers else 'VERIFIED',
                status='BLOCKED' if blockers else 'READY_FOR_NORMAL_PARITY_NOT_EVALUATED',
                created_unix=time.time(), protocol_sha256=sha(PROTOCOL), adapter_sha256=sha(__file__),
                environment=env, assets_root=str(assets.resolve()),
                required_files=len(inventory), required_bytes=sum(x['bytes'] for x in inventory.values()),
                verified_files=len(verified), missing_files=missing, invalid_files=invalid,
                free_output_bytes=free, blockers=blockers, model_forward_calls=0,
                limitation='Static/source and available-file checks only; no CUDA parity or model execution.')


def load_frozen(output):
    # The immutable old module is a numerical library, not its six-class CLI.
    # Every imported source has already been independently hash-verified.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(OLD))
    spec = importlib.util.spec_from_file_location('_crop_boundary_b_frozen_producer', OLD / 'run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = output
    module.core.ROOT = output
    module.sources = lambda: {**read(PROTOCOL)['pinned_files'], 'adapter': sha(__file__)}
    return module


def normal_score_parity(old, output, c, seed, rows, raw, top, protocol):
    directory = output / 'normal_parity' / f'{c}_s{seed}'
    directory.mkdir(parents=True, exist_ok=False)
    # Preserve a compact normal-only replay artifact. Final-group normal rows
    # reuse these predictions without another encoder call.
    import numpy as np
    np.save(directory / 'rawmaps.npy', raw[:100])
    np.save(directory / 'native_top.npy', top[:100])
    old.save(directory / 'index.json', rows[:100])
    old.score_group(directory, rows[:100], raw[:100], top[:100], protocol)
    new = read(directory / 'scores.json')
    prior_dir = OLD / 'groups' / f'{c}_s{seed}'
    prior = read(prior_dir / 'scores.json')[:100]
    params = read(directory / 'parameters.json')['arms']
    original = read(prior_dir / 'parameters.json')['arms']
    errors, threshold_errors, decisions = [], [], 0
    for a in ('AD_P',) + old.core.ARMS:
        threshold_errors.append(abs(params[a]['threshold'] - original[a]['threshold']))
        for arow, brow in zip(new, prior):
            require(arow['image'] == brow['image'] and arow['group'] == brow['group'], 'NORMAL_ANCHOR_ID')
            errors.append(abs(arow['scores'][a] - brow['scores'][a]))
            decisions += (arow['scores'][a] > params[a]['threshold']) != (brow['scores'][a] > original[a]['threshold'])
    require(max(errors) < 2e-4 and max(threshold_errors) < 2e-4 and decisions == 0, 'NORMAL_SCORE_PARITY_FAILED')
    return dict(class_name=c, seed=seed, normal_rows=100, score_max_error=max(errors),
                threshold_max_error=max(threshold_errors), decision_mismatches=int(decisions),
                historical_scores_sha256=sha(prior_dir / 'scores.json'))


def run(assets, output, gpu_uuid):
    require(not output.exists(), 'OUTPUT_EXISTS_NO_OVERWRITE_OR_AUTOMATIC_RETRY')
    require(not any(root == output.resolve() or root in output.resolve().parents
                    for root in (ENTRY.resolve(), (REPO / 'report').resolve(),
                                 (REPO / 'research/outputs/writing_20261020').resolve())),
            'PROTECTED_OUTPUT_PATH')
    require(gpu_uuid and gpu_uuid.startswith('GPU-') and ',' not in gpu_uuid, 'SELECT_EXACT_GPU_UUID')
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu_uuid, PYTHONDONTWRITEBYTECODE='1', XFORMERS_DISABLED='1',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    check = preflight(assets, output.parent)
    require(not check['blockers'], 'PREFLIGHT_BLOCKED: ' + ','.join(check['blockers']))
    require(output.resolve() != assets.resolve() and assets.resolve() not in output.resolve().parents,
            'OUTPUT_MUST_NOT_BE_INSIDE_ASSETS')
    # Advisory card lock is in addition to the frozen setup's live process check.
    import fcntl
    lock = open('/tmp/aiaa3201-crop-rebuild-' + gpu_uuid + '.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'assets').symlink_to(assets.resolve(), target_is_directory=True)
    shutil.copyfile(PROTOCOL, output / 'protocol.json')
    save(output / 'preflight.json', check)
    start = time.perf_counter()
    try:
        import numpy as np
        import torch
        p, manifest = source_check()
        old = load_frozen(output)
        model, resources = old.core.setup()  # CUDA only, no foreign compute PID allowed.
        stores, banks_cpu, bank_info, times, feature_checks, native_errors, parities = {}, {}, {}, [], [], [], []
        def guard():
            require(time.perf_counter() - start < p['budget']['wallclock_cap_seconds'], 'WALLCLOCK_CAP_NO_AUTO_EXPAND')
        with np.load(assets / 'parity.npz', allow_pickle=False) as anchor:
            for image, expected in zip(anchor['images'].tolist(), anchor['features']):
                c = image.split('/')[0]
                if c not in CLASSES:
                    continue
                require(image in manifest['classes'][c]['normal_fit'], 'PARITY_IMAGE_NOT_NORMAL_FIT')
                whole, *_ = old.load_views(output, image, 'clean')
                raw, fresh = old.whole_features(model, [whole])
                error = float(abs(fresh[0] - expected / np.linalg.norm(expected, axis=-1, keepdims=True)).max())
                require(error < 2e-5, 'NORMAL_FEATURE_PARITY_FAILED')
                with np.load(assets / 'clean_baseline' / (c + '.npz'), allow_pickle=False) as base:
                    loc = old.clean_lookup(manifest['classes'][c])
                    observed = old.foreground_mask(raw[0], assets / 'third_party/AnomalyDINO/src/backbones.py')
                    require(np.array_equal(observed, base['keep'][loc[image]].astype(bool)), 'NORMAL_KEEP_PARITY_FAILED')
                feature_checks.append(dict(image=image, feature_max_error=error, mask_disagreement=0))
        require(len(feature_checks) == 4, 'FOUR_NORMAL_FEATURE_ANCHORS_REQUIRED')
        for c in CLASSES:
            guard()
            spec = manifest['classes'][c]
            rows0 = [r for r in manifest['records'] if r['class_name'] == c]
            loc = old.clean_lookup(spec)
            base = np.load(assets / 'clean_baseline' / (c + '.npz'), allow_pickle=False)
            require(list(base['images']) == list(loc), 'CLEAN_BASELINE_ID_ORDER')
            banks, info = old.make_banks(model, spec)
            bank_info[c] = info
            for seed in SEEDS:
                d = output / 'groups' / f'{c}_s{seed}'
                d.mkdir(parents=True, exist_ok=False)
                rows = [dict(**r, seed=seed) for r in rows0]
                old.save(d / 'index.json', rows)
                maps = np.lib.format.open_memmap(d / 'rawmaps.npy', mode='w+', dtype=np.float32, shape=(len(rows), 3, 448, 448))
                tops = np.lib.format.open_memmap(d / 'native_top.npy', mode='w+', dtype=np.float64, shape=(len(rows),))
                stores[c, seed] = d, rows, maps, tops
            for i, row in enumerate(rows0[:100]):
                guard()
                t = time.perf_counter()
                q, _ = old.query(model, row, base, loc)  # Once per image; shared by all three seeds.
                for si, seed in enumerate(SEEDS):
                    maps, top, native = old.maps_from_query(q, banks[seed])
                    error = float(abs(native - base['nativeAD'][si, loc[row['image']]]).max())
                    require(error < 2e-5, 'NORMAL_NATIVE_PARITY_FAILED')
                    native_errors.append(error)
                    _, _, dest, tops = stores[c, seed]
                    dest[i], tops[i] = maps, top
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
            for seed in SEEDS:
                _, rows, maps, tops = stores[c, seed]
                maps.flush(); tops.flush()
                parities.append(normal_score_parity(old, output, c, seed, rows, maps, tops, p))
            banks_cpu[c] = {seed: [a.cpu() for a in arrays] for seed, arrays in banks.items()}
            del banks
            torch.cuda.empty_cache()
            base.close()
        # Both classes must pass normal-only gates before any test image is encoded.
        estimate = time.perf_counter() - start + 1240 * float(np.mean(times)) * 2
        require(estimate < p['budget']['wallclock_cap_seconds'], 'LOCAL_NORMAL_BENCHMARK_BUDGET_BLOCKED')
        save(output / 'normal_parity_receipt.json', dict(status='PASS', feature_checks=feature_checks,
             clean_native_max_error=max(native_errors), parities=parities,
             elapsed_seconds=time.perf_counter() - start, estimated_total_seconds_with_2x_remaining=estimate,
             protocol_sha256=sha(PROTOCOL), adapter_sha256=sha(__file__), test_forward_calls=0))
        for c in CLASSES:
            spec = manifest['classes'][c]
            loc = old.clean_lookup(spec)
            base = np.load(assets / 'clean_baseline' / (c + '.npz'), allow_pickle=False)
            banks = {seed: [a.cuda() for a in arrays] for seed, arrays in banks_cpu.pop(c).items()}
            rows0 = [r for r in manifest['records'] if r['class_name'] == c]
            for i in range(100, len(rows0)):
                guard()
                row = rows0[i]
                q, _ = old.query(model, row, base, loc)
                for si, seed in enumerate(SEEDS):
                    maps, top, native = old.maps_from_query(q, banks[seed])
                    if row['condition'] == 'clean':
                        require(float(abs(native - base['nativeAD'][si, loc[row['image']]]).max()) < 2e-5, 'CLEAN_TEST_NATIVE_PARITY')
                    _, _, dest, tops = stores[c, seed]
                    dest[i], tops[i] = maps, top
                if i % 50 == 0:
                    save(output / 'progress.json', dict(class_name=c, completed=i + 1, total=len(rows0)))
            for seed in SEEDS:
                d, rows, maps, tops = stores[c, seed]
                maps.flush(); tops.flush()
                require(np.isfinite(maps).all() and np.isfinite(tops).all(), 'NONFINITE_CACHE')
                old.score_group(d, rows, maps, tops, p)
                prior = read(OLD / 'groups' / f'{c}_s{seed}' / 'scores.json')
                fresh = read(d / 'scores.json')
                err = max(abs(a['scores'][arm] - b['scores'][arm]) for a, b in zip(fresh, prior) for arm in a['scores'])
                require(err < 2e-4, 'POST_FREEZE_HISTORICAL_SCORE_PARITY_FAILED_NO_TUNING')
                newparams = read(d / 'parameters.json')['arms']
                oldparams = read(OLD / 'groups' / f'{c}_s{seed}' / 'parameters.json')['arms']
                require(all((a['scores'][arm] > newparams[arm]['threshold']) ==
                            (b['scores'][arm] > oldparams[arm]['threshold'])
                            for a, b in zip(fresh, prior) for arm in a['scores']),
                        'POST_FREEZE_DECISION_PARITY_FAILED_NO_TUNING')
                old.clean_adp_parity(seed, rows, d, base, loc)
            del banks
            torch.cuda.empty_cache()
            base.close()
        groups = {f'{c}_s{s}': sha(output / 'groups' / f'{c}_s{s}' / 'score_receipt.json') for c in CLASSES for s in SEEDS}
        save(output / 'rebuild_receipt.json', dict(status='CACHES_SEALED_NOT_NEW_METHOD_EVALUATION',
             groups=groups, records=4320, new_forward_images=14692,
             protocol_sha256=sha(PROTOCOL), adapter_sha256=sha(__file__), bank_receipts=bank_info,
             normal_parity_sha256=sha(output / 'normal_parity_receipt.json'),
             elapsed_seconds=time.perf_counter() - start, resources_before=resources,
             resources_after=old.core.resource(), peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
             torch_version=torch.__version__, history_map_byte_parity='NOT_CLAIMED', training_updates=0))
    except BaseException as e:
        save(output / 'failure.json', dict(status='FAILED_NO_AUTOMATIC_RETRY', error=repr(e),
             elapsed_seconds=time.perf_counter() - start, protocol_sha256=sha(PROTOCOL), adapter_sha256=sha(__file__)))
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=('preflight', 'run'))
    ap.add_argument('--assets-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True, help='Receipt JSON for preflight; NEW run directory for run')
    ap.add_argument('--gpu-uuid')
    args = ap.parse_args()
    if args.command == 'preflight':
        require(not args.output.exists(), 'PREFLIGHT_RECEIPT_EXISTS')
        result = preflight(args.assets_root, args.output.parent)
        save(args.output, result)
        print(json.dumps({k: result[k] for k in ('status', 'verified_files', 'required_files', 'blockers')}))
    else:
        run(args.assets_root, args.output, args.gpu_uuid)


if __name__ == '__main__':
    main()
