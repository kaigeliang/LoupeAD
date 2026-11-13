"""Recover original-six VisA common448 native maps and replay fixed C scores."""
import argparse
import csv
import gzip
import io
import json
import os
from pathlib import Path
import sys
import time

os.environ['XFORMERS_DISABLED'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '6'
os.environ['OMP_NUM_THREADS'] = '6'

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

from replay_visa_c_spatial import checked, digest, key, npz_bytes


def recover(protocol, hashes, project, visa12, cache, out):
    start = time.monotonic()
    p = json.loads(protocol.read_bytes())
    pins = p['pins']
    historical_features = json.loads(checked(hashes, pins['retired_feature_hashes']))
    old = project / 'runs/course_p1p2_v1'
    manifest = json.loads(checked(project / 'research/outputs/course_p1p2/manifest.json', pins['old_manifest']))
    full = json.loads(checked(visa12, pins['visa12_manifest']))
    full_index = {x['image']: x for x in full['samples']}
    material = json.loads(checked(project / 'data/visa_course/materialization.json', pins['materialization']))
    rgb_index = {x['path']: x for x in material['files']}
    source = json.loads(checked(project / 'research/course/source_snapshots.json', pins['source_snapshots']))
    for name in ('AnomalyDINO', 'dinov2'):
        for path, expected in source[name]['files'].items():
            if path.endswith('.py'):
                checked(project / 'third_party' / name / path, expected)
    checked(project / 'scripts/p1/run_diagnostic.py', pins['loader'])
    checked(project / 'weights/dinov2_vits14_pretrain.pth', pins['encoder'])
    scores = checked(project / 'research/outputs/course_p1p2/tables/per_image_predictions.csv.gz',
                     pins['historical_scores'])
    configs = [f'ad_common448_k4_s{seed}' for seed in p['seeds']]
    with gzip.open(io.BytesIO(scores), 'rt') as stream:
        history = {(r['configuration'], r['image']): r for r in csv.DictReader(stream)
                   if r['configuration'] in configs}
    assert len(history) == 2880
    assert torch.cuda.is_available()
    torch.set_num_threads(6)
    cv2.setNumThreads(2)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    budget = p['budget']
    torch.cuda.set_per_process_memory_fraction(budget['peak_allocated_bytes'] /
                                               torch.cuda.get_device_properties(0).total_memory)
    sys.path.insert(0, str(project / 'scripts/p1'))
    from run_diagnostic import load_frozen_model
    model = load_frozen_model('cuda:0', {'smaller_edge': 448})
    from src.utils import dists2map, rotate_image

    counters = dict(fresh=0, cached=0, map_sha_exact=0, map_sha_unmatched=0)
    query_rows, native, keep_arrays = [], [], []
    by_class = {}
    all_keys = set()
    norm = lambda array: torch.nn.functional.normalize(torch.from_numpy(array).cuda(), dim=1)

    def guard():
        assert time.monotonic() - start < budget['wall_seconds'], 'wall limit'
        assert torch.cuda.max_memory_allocated() < budget['peak_allocated_bytes'], 'memory limit'

    def extract(image, angle=0):
        guard()
        stem = key(f'{image}|{angle}')
        all_keys.add(stem)
        expected = historical_features[stem]
        for root in (old / 'features/common448', cache):
            path = root / f'{stem}.npz'
            if path.is_file():
                payload = path.read_bytes()
                if digest(payload) == expected:
                    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
                        f = z['features']
                        assert tuple(z['grid']) == (32, 32)
                    assert f.dtype == np.float32 and f.shape == (1024, 384) and np.isfinite(f).all()
                    counters['cached'] += 1
                    return f
        raw = checked(project / 'data/visa_course/raw' / image, rgb_index[image]['sha256'])
        assert digest(raw) == full_index[image]['image_audit']['sha256']
        with Image.open(io.BytesIO(raw)) as im:
            rgb = np.asarray(im.convert('RGB').resize((448, 448), Image.Resampling.BILINEAR)).copy()
        if angle:
            rgb = rotate_image(rgb, angle)
        tensor = TF.normalize(TF.to_tensor(rgb), (.485, .456, .406), (.229, .224, .225))
        assert counters['fresh'] < budget['forward_cap']
        counters['fresh'] += 1
        features = model.extract_features(tensor).astype(np.float32)
        grid = np.array([32, 32])
        payload = npz_bytes(features=features, grid=grid)
        if digest(payload) != expected:
            compressed = io.BytesIO()
            np.savez_compressed(compressed, features=features, grid=grid)
            assert digest(compressed.getvalue()) == expected, (image, angle, digest(payload), expected)
        return features

    for category, expected_count in zip(p['remaining_classes'], p['test_counts'], strict=True):
        initial = counters.copy()
        spec = manifest['classes'][category]
        refs = [spec['references'][str(seed)]['4'] for seed in p['seeds']]
        queries = sorted((s for s in manifest['samples'] if s['class_name'] == category and s['role'] == 'test'),
                         key=lambda s: s['image'])
        assert len(queries) == expected_count
        assert {x['image']: x['label'] for x in queries} == {
            x['image']: x['label'] for x in full['samples'] if x['class_name'] == category and x['role'] == 'test'}
        banks = {}
        for ref in sorted(set().union(*refs)):
            assert full_index[ref]['label'] == 0 and full_index[ref]['official_split'] == 'train'
            banks[ref] = norm(np.concatenate([extract(ref, a) for a in range(0, 360, 45)]))
        for sample in queries:
            image = sample['image']
            f = extract(image)
            np.random.seed(0)
            keep = model.compute_background_mask(f, (32, 32), threshold=10, masking_type=True).reshape(32, 32)
            assert keep.dtype == np.bool_ and keep.sum() >= 10
            query = norm(f)
            with torch.inference_mode():
                distances = {r: torch.cat([
                    (1 - (chunk @ bank.T).max(1).values).clamp_min(0) for chunk in query.split(512)
                ]).cpu().numpy() for r, bank in banks.items()}
            grids, scores, alerts, map_exact = [], [], [], []
            for config, bank_refs in zip(configs, refs, strict=True):
                row = history[config, image]
                meta = json.loads((old / 'predictions' / config / category / f'{key(image)}.json').read_bytes())
                assert meta['image'] == image and meta['configuration'] == config and meta['role'] == 'test'
                assert meta['extra']['reference_ids'] == bank_refs
                assert meta['extra']['mask_kept_fraction'] == keep.mean()
                assert int(row['label']) == sample['label'] and row['class_name'] == category
                raw = np.min([distances[r] for r in bank_refs], axis=0).reshape(32, 32)
                distance = np.where(keep, raw, 0).astype(np.float64)
                score = float(np.partition(distance.ravel(), 1014)[-10:].mean())
                assert score == meta['score'] == float(row['score']), (image, config, score, row['score'])
                alert = score > float(row['threshold'])
                assert alert == bool(int(row['prediction']))
                grid = distance.astype(np.float32)
                smooth = dists2map(distance, (448, 448, 3)).astype(np.float32)
                payload = npz_bytes(map=smooth, native=grid)
                exact = digest(payload) == meta['map_sha256']
                if not exact:
                    buffer = io.BytesIO()
                    np.savez_compressed(buffer, map=smooth, native=grid)
                    exact = digest(buffer.getvalue()) == meta['map_sha256']
                counters['map_sha_exact' if exact else 'map_sha_unmatched'] += 1
                grids.append(grid)
                scores.append(score)
                alerts.append(alert)
                map_exact.append(exact)
            native.append(grids)
            keep_arrays.append(keep)
            query_rows.append(dict(image=image, category=category, label=sample['label'],
                                   scores=scores, alerts=alerts, map_exact=map_exact))
        by_class[category] = {k: v - initial[k] for k, v in counters.items()}
        print(category, by_class[category], flush=True)
    guard()
    assert len(query_rows) == 960 and all_keys == historical_features.keys()
    assert counters['fresh'] + counters['cached'] == len(all_keys) == 1528
    arrays = out / 'arrays.npz'
    np.savez_compressed(arrays, native=native, keep=keep_arrays)
    receipt = dict(
        status='VISA_ORIGINAL_SIX_SCORE_REPLAY',
        protocol_sha256=pins['spatial_protocol'], recovery_protocol_sha256=digest(protocol.read_bytes()),
        replay_sha256=digest(Path(__file__).read_bytes()), arrays_sha256=digest(arrays.read_bytes()),
        n_queries=len(query_rows), n_maps=3 * len(query_rows), n_reference_views=568,
        encoder_forwards=counters['fresh'], training=0, gt_read=0, counters=counters, by_class=by_class,
        elapsed_seconds=time.monotonic() - start, torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        device=torch.cuda.get_device_name(), rows=query_rows,
    )
    (out / 'replay.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'hashes', 'project', 'visa12', 'cache', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    recover(args.protocol, args.hashes, args.project, args.visa12, args.cache, args.out)
