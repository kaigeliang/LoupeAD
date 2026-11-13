"""Replay historical common448 maps from signed feature caches, without an encoder."""
import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import time

os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
import torch


def digest(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    assert digest(data) == expected, path
    return data


def read(path, expected=None):
    return json.loads(checked(path, expected) if expected else path.read_bytes())


def key(text):
    return digest(text.encode())[:20]


def npz_bytes(**arrays):
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    return buffer.getvalue()


def geometry(project, pins):
    official = project / 'third_party/AnomalyDINO/src'
    bindings = dict(np=np, cv2=cv2, PCA=PCA, gaussian_filter=gaussian_filter)
    backbones = ast.parse(checked(official / 'backbones.py', pins['backbones_sha256']))
    wrapper = next(node for node in backbones.body if getattr(node, 'name', '') == 'DINOv2Wrapper')
    mask = next(node for node in wrapper.body if getattr(node, 'name', '') == 'compute_background_mask')
    utils = ast.parse(checked(official / 'utils.py', pins['utils_sha256']))
    smooth = next(node for node in utils.body if getattr(node, 'name', '') == 'dists2map')
    exec(compile(ast.Module(body=[mask, smooth], type_ignores=[]), '<signed geometry>', 'exec'), bindings)
    return bindings['compute_background_mask'], bindings['dists2map']


def replay(protocol, home, out, categories=None, label=0):
    start = time.monotonic()
    p = read(protocol)
    pins = p['inputs']
    project = home / 'projects/aiaa3201-member-b-baselines'
    old = project / 'runs/course_p1p2_visa12_v1'
    qcache = home / 'runs/feature_readout_probe_20261102'
    restored = home / 'runs/missing_support_v1_20261101/recovered'
    reference_root = restored / 'runs/course_p1p2_visa12_v1/features/common448'
    history = read(home / 'runs/extended_failure_details.json', pins['history_sha256'])
    manifest = read(project / 'research/course/visa12_v1/manifest.json', pins['manifest_sha256'])
    query_receipt = read(qcache / 'receipt.json', pins['query_cache_receipt_sha256'])
    refs_receipt = read(restored / 'receipt.json', pins['reference_cache_receipt_sha256'])['features']
    qindex = {x['image']: x for x in query_receipt['records']}
    manifest_samples = {x['image']: x for x in manifest['samples']}
    detail_hashes = {x['path']: x['sha256'] for x in history['sources']}
    keep_function, dists2map = geometry(project, pins)
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    max_bytes = 2 * 1024**3
    torch.cuda.set_per_process_memory_fraction(max_bytes / torch.cuda.get_device_properties(0).total_memory)
    norm = lambda x: torch.nn.functional.normalize(torch.from_numpy(x).cuda(), dim=1)
    all_rows, native, smoothed, keep_arrays, verified_maps = [], [], [], [], []
    reference_views = 0
    categories = tuple(p['cohort'] if categories is None else categories)
    assert categories and len(set(categories)) == len(categories) and set(categories) <= set(p['cohort'])
    for category in categories:
        configurations = [f'{p["config"]}_s{seed}' for seed in p['seeds']]
        reference_ids = [manifest['classes'][category]['references'][str(seed)]['4'] for seed in p['seeds']]
        assert all(len(x) == 4 and len(set(x)) == 4 for x in reference_ids)
        banks = {}
        for ref in sorted(set().union(*reference_ids)):
            assert manifest_samples[ref]['role'] == 'train'
            arrays = []
            for angle in range(0, 360, 45):
                name = key(f'{ref}|{angle}')
                meta = read(old / 'features/common448' / f'{name}.json')
                assert (meta['image'], meta['angle'], meta['identity_sha256']) == (ref, angle, pins['identity_sha256'])
                assert refs_receipt[name] == meta['array_sha256']
                data = checked(reference_root / f'{name}.npz', meta['array_sha256'])
                with np.load(io.BytesIO(data), allow_pickle=False) as z:
                    f = z['features']
                    assert tuple(z['grid']) == (32, 32) and f.shape == (1024, 384)
                    assert f.dtype == np.float32 and np.isfinite(f).all()
                    arrays.append(f)
                reference_views += 1
            banks[ref] = norm(np.concatenate(arrays))
        details = []
        for config in configurations:
            relative = f'metrics/{config}/{category}.json'
            source = read(old / relative, detail_hashes[relative])
            details.append(({x['image']: x for x in source['inputs']['inputs']},
                            {x['image']: x for x in source['predictions']}))
        queries = sorted((x for x in history['rows'] if x['label'] == label and x['category'] == category),
                         key=lambda x: x['image'])
        assert {x['image'] for x in queries} == {
            x['image'] for x in manifest['samples']
            if x['class_name'] == category and x['role'] == 'test' and x['label'] == label
        }
        for row in queries:
            assert time.monotonic() - start < 600
            image = row['image']
            item = qindex[image]
            original = read(old / 'features/common448' / f'{key(image + "|0")}.json')
            assert (original['image'], original['angle'], original['identity_sha256']) == (image, 0, pins['identity_sha256'])
            data = checked(qcache / item['file'], item['sha256'])
            with np.load(io.BytesIO(data), allow_pickle=False) as z:
                f = z['features']
            assert f.dtype == np.float32 and f.shape == (1024, 384) and np.isfinite(f).all()
            assert digest(npz_bytes(features=f, grid=np.asarray((32, 32)))) == original['array_sha256'], image
            np.random.seed(0)
            keep = keep_function(None, f, (32, 32), threshold=10, masking_type=True).reshape(32, 32)
            assert keep.dtype == np.bool_ and keep.sum() >= 10, image
            query = norm(f)
            with torch.inference_mode():
                distances = {ref: torch.cat([
                    (1 - (chunk @ bank.T).max(1).values).clamp_min(0) for chunk in query.split(512)
                ]).cpu().numpy() for ref, bank in banks.items()}
            case_native, case_smooth, case_hashes = [], [], []
            original_scores = {x['config']: x for x in row['observations']}
            for config, refs, (sources, predictions) in zip(configurations, reference_ids, details, strict=True):
                source, historical = sources[image], predictions[image]
                meta_path = old / 'predictions' / config / category / f'{key(image)}.json'
                meta = read(meta_path, source['meta_sha256'])
                assert (meta['image'], meta['class_name'], meta['role'], meta['configuration']) == (image, category, 'test', config)
                assert meta['identity_sha256'] == pins['identity_sha256']
                assert meta['extra']['reference_ids'] == historical['extra']['reference_ids'] == refs
                assert keep.mean() == meta['extra']['mask_kept_fraction']
                raw = np.min([distances[ref] for ref in refs], axis=0).reshape(32, 32)
                distance = np.where(keep, raw, 0).astype(np.float64)
                full = dists2map(distance, (448, 448, 3)).astype(np.float32)
                flat = distance.ravel()
                score = float(np.partition(flat, 1014)[-10:].mean())
                observed = original_scores[config]
                assert score == meta['score'] == historical['score'] == observed['score'], (image, config, score)
                assert (score > historical['threshold']) == bool(historical['prediction']) == observed['alert']
                native32 = distance.astype(np.float32)
                actual = digest(npz_bytes(map=full, native=native32))
                assert actual == source['map_sha256'] == meta['map_sha256'], (image, config, actual)
                case_native.append(native32)
                case_smooth.append(full.reshape(32, 14, 32, 14).max(axis=(1, 3)))
                case_hashes.append(actual)
            all_rows.append({'image': image, 'category': category,
                             'scores': [original_scores[c]['score'] for c in configurations],
                             'alerts': [original_scores[c]['alert'] for c in configurations]})
            native.append(case_native)
            smoothed.append(case_smooth)
            keep_arrays.append(keep)
            verified_maps.append(case_hashes)
        print(category, len(queries), 'original map SHA matched', flush=True)
    if label == 0 and categories == tuple(p['cohort']):
        assert len(all_rows) == 602 and reference_views == 576
    assert reference_views == 96 * len(categories)
    assert time.monotonic() - start < 600
    assert torch.cuda.max_memory_allocated() < max_bytes
    arrays = out / 'arrays.npz'
    np.savez_compressed(arrays, native=native, smoothed=smoothed, keep=keep_arrays)
    receipt = dict(
        status='EXACT_NORMAL_MAP_REPLAY' if label == 0 else 'EXACT_ANOMALY_MAP_REPLAY',
        protocol_sha256=digest(protocol.read_bytes()),
        replay_sha256=digest(Path(__file__).read_bytes()), arrays_sha256=digest(arrays.read_bytes()),
        n_queries=len(all_rows), n_reference_views=reference_views, n_maps=3 * len(all_rows),
        map_hashes_sha256=digest(json.dumps(verified_maps, separators=(',', ':')).encode()),
        encoder_forwards=0, training=0, gt_read=0, elapsed_seconds=time.monotonic() - start,
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(), device=torch.cuda.get_device_name(),
        rows=all_rows,
    )
    (out / 'replay.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol', type=Path)
    parser.add_argument('home', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--categories', nargs='+')
    parser.add_argument('--label', choices=(0, 1), type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    replay(args.protocol, args.home, args.out, args.categories, args.label)
