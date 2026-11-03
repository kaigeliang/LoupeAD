"""Reconstruct complete prespecified reference groups using sealed existing features.

No training, threshold fitting, new support selection, or historical writes.
The original normal feature caches and score/space scalars are parity controls.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def key(value):
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def run(args, out):
    start = time.monotonic()
    p = read(args.protocol)
    source, project = args.source_root, args.project_root
    assert sha(args.preflight) == p['preflight_sha256']
    preflight = read(args.preflight)
    available = {r['cache_key']: r for r in preflight['remote']['available_features']}
    missing = {r['cache_key'] for r in preflight['remote']['missing_feature_views']}
    assert sha(args.prior_root / 'case_bundle.json') == p['prior_bundle_sha256']
    prior = {r['key']: r for r in read(args.prior_root / 'case_bundle.json')['cases']}
    used_cache = {}
    prior_checks = []
    for relative, expected in p['input_sha256'].items():
        assert sha(source / relative) == expected, relative
    for relative, expected in p['implementation_sha256'].items():
        assert sha(source / relative) == expected, relative
    assert sha(Path(__file__)) == p['implementation_sha256']['scripts/research/reconstruct_reference_cohort.py']
    for relative, expected in p['original_source_sha256'].items():
        assert sha(project / relative) == expected, relative
    snapshots = read(source / 'research/course/source_snapshots.json')
    for name in ('AnomalyDINO', 'dinov2'):
        for relative, expected in snapshots[name]['files'].items():
            if relative.endswith('.py'):
                assert sha(project / 'third_party' / name / relative) == expected, (name, relative)
    assert sha(project / 'weights/dinov2_vits14_pretrain.pth') == p['weights_sha256']
    material = project / 'data/visa_course/materialization.json'
    assert sha(material) == p['materialization_sha256']
    material = {r['path']: r for r in read(material)['files']}
    data_root = project / 'data/visa_course/raw'
    for relative in p['data_files']:
        path = data_root / relative
        assert path.stat().st_size == material[relative]['bytes']
        assert sha(path) == material[relative]['sha256'], relative

    os.environ['XFORMERS_DISABLED'] = '1'
    os.environ['OMP_NUM_THREADS'] = '6'
    import cv2
    import numpy as np
    import PIL
    from PIL import Image
    import scipy
    import sklearn
    import torch
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    torch.set_num_threads(6)
    cv2.setNumThreads(2)
    torch.manual_seed(17)
    np.random.seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    assert args.device == 'cuda:0' and torch.cuda.is_available()
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(p['budget']['peak_allocated_bytes'] / total_memory, 0)
    torch.cuda.reset_peak_memory_stats()
    sys.path[:0] = [str(project / 'scripts/p1'), str(project / 'third_party/dinov2'), str(project / 'third_party/AnomalyDINO')]
    from run_diagnostic import load_frozen_model
    from src.utils import rotate_image, dists2map
    wrapper = load_frozen_model(args.device, {'smaller_edge': 448})
    manifest = read(source / 'research/outputs/course_p1p2/manifest.json')
    samples = {r['image']: r for r in manifest['samples']}
    with gzip.open(source / 'research/outputs/course_p1p2/tables/per_image_predictions.csv.gz', 'rt') as stream:
        historical = {(r['configuration'], r['image']): r for r in csv.DictReader(stream)}
    old_run = project / 'runs/course_p1p2_v1'
    for folder in ('features', 'cases'):
        (out / folder).mkdir()
    forward_count = 0
    array_bytes = 0
    input_bytes = sum(material[x]['bytes'] for x in p['data_files'])
    versions = dict(torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__, cv2=cv2.__version__, pillow=PIL.__version__)

    def budget():
        assert time.monotonic() - start <= p['budget']['wall_seconds'], 'wall budget exceeded'
        assert torch.cuda.max_memory_allocated() <= p['budget']['peak_allocated_bytes'], 'GPU memory cap exceeded'
        assert array_bytes <= p['budget']['output_disk_bytes_cap'], 'output array budget exceeded'

    def rgb(image):
        return np.asarray(Image.open(data_root / image).convert('RGB').resize((448, 448), Image.Resampling.BILINEAR)).copy()

    def extract(image, angle=0, force_fresh=False):
        nonlocal forward_count, array_bytes
        dest = out / 'features' / f'{key(image + "|" + str(angle))}.npz'
        if dest.exists():
            with np.load(dest) as z:
                return z['features']
        cache_key = key(image + '|' + str(angle))
        if not force_fresh and cache_key in available:
            record = available[cache_key]
            cached = args.prior_root / 'features' / (cache_key + '.npz')
            assert record['image'] == image and record['angle'] == angle
            if cache_key not in used_cache:
                assert sha(cached) == record['sha256'], ('cache hash', image, angle)
                used_cache[cache_key] = record['sha256']
            with np.load(cached, allow_pickle=False) as z:
                features = z['features']
                assert features.dtype == np.float32 and features.shape == (1024, 384)
                assert np.isfinite(features).all() and z['grid'].tolist() == [32, 32]
                return features
        assert force_fresh or cache_key in missing, ('undeclared forward', image, angle)
        budget()
        assert forward_count < p['budget']['max_forward_images']
        source_rgb = rgb(image)
        if angle:
            source_rgb = rotate_image(source_rgb, angle)
        tensor = TF.normalize(TF.to_tensor(source_rgb), (.485, .456, .406), (.229, .224, .225))
        forward_count += 1
        save(out / 'progress.json', dict(attempted_forward_images=forward_count, last_image=image, last_angle=angle, elapsed_seconds=time.monotonic()-start))
        features = wrapper.extract_features(tensor).astype(np.float32)
        assert features.shape == (1024, 384) and np.isfinite(features).all()
        np.savez(dest, features=features, grid=np.array([32, 32]))
        array_bytes += dest.stat().st_size
        return features

    parity = []
    for item in p['retained_parity']:
        old_path = old_run / 'features/common448' / (item['stem'] + '.npz')
        assert sha(old_path) == item['npz_sha256']
        assert sha(old_path.with_suffix('.json')) == item['json_sha256']
        old = np.load(old_path)['features']
        current = extract(item['image'], force_fresh=True)
        error = float(np.abs(current - old).max())
        assert error <= p['numerical']['feature_atol'], ('feature parity', item['image'], error)
        parity.append(dict(image=item['image'], max_abs=error, old_sha256=item['npz_sha256']))
    save(out / 'feature_parity.json', dict(status='PASS', comparisons=parity, versions=versions))
    print(json.dumps(dict(stage='feature_parity', comparisons=parity)), flush=True)
    all_cases, comparisons = [], []
    for cls in sorted({r['class_name'] for r in p['cases']}):
        cases = [r for r in p['cases'] if r['class_name'] == cls]
        refs = sorted({r for c in cases for r in manifest['classes'][cls]['references'][str(c['seed'])]['8']})
        banks = {r: F.normalize(torch.from_numpy(np.concatenate([extract(r, a) for a in p['angles']])).to(args.device), dim=1) for r in refs}
        for image in sorted({r['image'] for r in cases}):
            budget()
            features = extract(image)
            q = F.normalize(torch.from_numpy(features).to(args.device), dim=1)
            np.random.seed(0)
            keep = wrapper.compute_background_mask(features, (32, 32), threshold=10, masking_type=True).reshape(32, 32)
            per_ref, per_idx = {}, {}
            with torch.inference_mode():
                for reference, bank in banks.items():
                    scores, indices = [], []
                    for chunk in q.split(512):
                        best, where = (chunk @ bank.T).max(1)
                        scores.append((1 - best).clamp_min(0))
                        indices.append(where)
                    per_ref[reference] = torch.cat(scores).cpu().numpy()
                    per_idx[reference] = torch.cat(indices).cpu().numpy()
            mask = samples[image]['mask']
            if mask:
                native = np.asarray(Image.open(data_root / mask).convert('L')) > 0
                gt448 = np.asarray(Image.fromarray(native).resize((448, 448), Image.Resampling.NEAREST)) > 0
                frac = cv2.resize(native.astype(np.float64), (32, 32), interpolation=cv2.INTER_AREA)
            else:
                with Image.open(data_root / image) as im:
                    native = np.zeros((im.height, im.width), dtype=bool)
                gt448 = np.zeros((448, 448), dtype=bool)
                frac = np.zeros((32, 32), dtype=np.float64)
            for record in [r for r in cases if r['image'] == image]:
                seed = record['seed']
                chosen = manifest['classes'][cls]['references'][str(seed)]['8']
                assert chosen[:4] == manifest['classes'][cls]['references'][str(seed)]['4']
                distances = np.stack([per_ref[r] for r in chosen])
                indices = np.stack([per_idx[r] for r in chosen])
                arrays = dict(keep=keep, gt448=gt448, gt_native=native, gt_frac32=frac, rgb448=rgb(image), distances_by_ref=distances, indices_by_ref=indices)
                case_key = key(image + '|' + str(seed))
                metadata = dict(key=case_key, image=image, class_name=cls, seed=seed, label=record['label'], transition=record['transition'], npz=f'cases/{case_key}.npz', references=chosen, angles=p['angles'])
                for k in (4, 8):
                    d_pre = distances[:k].min(0).reshape(32, 32)
                    d = np.where(keep, d_pre, 0).astype(np.float64)
                    score = float(np.partition(d.ravel(), 1014)[-10:].mean())
                    amap = dists2map(d, (448, 448, 3)).astype(np.float32)
                    cid = f'ad_common448_k{k}_s{seed}'
                    old = historical[cid, image]
                    old_meta_path = old_run / 'predictions' / cid / cls / f'{key(image)}.json'
                    old_meta = read(old_meta_path)
                    assert old_meta['image'] == image and old_meta['configuration'] == cid
                    assert old_meta['extra']['reference_ids'] == chosen[:k]
                    assert abs(old_meta['extra']['mask_kept_fraction'] - float(keep.mean())) == 0, ('keep', image)
                    score_error = abs(score - float(old['score']))
                    assert score_error <= p['numerical']['score_atol'], ('score parity', image, cid, score_error)
                    assert (score > float(old['threshold'])) == bool(int(old['prediction']))
                    mt = float(old['map_threshold'])
                    old_count = round(float(old['thresholded_pixel_fraction']) * 448 * 448)
                    new_count = int((amap > mt).sum())
                    near = int((np.abs(amap - mt) <= p['numerical']['score_atol']).sum())
                    assert abs(new_count - old_count) <= near, ('pixel count parity', image, cid, new_count, old_count, near)
                    comparisons.append(dict(image=image, seed=seed, k=k, score_error=score_error, old_pixel_count=old_count, new_pixel_count=new_count, near_threshold_pixels=near, old_sidecar_sha256=sha(old_meta_path), old_map_sha256=old_meta['map_sha256']))
                    arrays.update({f'd{k}_pre': d_pre, f'd{k}': d, f'map{k}': amap, f'winner{k}': distances[:k].argmin(0).reshape(32, 32)})
                    metadata.update({f'threshold{k}': float(old['threshold']), f'map_threshold{k}': mt, f'score{k}_historical': float(old['score'])})
                assert float((arrays['d8_pre'] - arrays['d4_pre']).max()) <= p['numerical']['score_atol']
                if case_key in prior:
                    old_case = prior[case_key]
                    old_array = args.prior_root / old_case['npz']
                    assert sha(old_array) == old_case['npz_sha256']
                    with np.load(old_array, allow_pickle=False) as z:
                        distance_error = float(np.abs(arrays['distances_by_ref'] - z['distances_by_ref']).max())
                        assert distance_error <= p['numerical']['score_atol'], ('prior distance', case_key)
                        for name in ('indices_by_ref', 'keep', 'gt448', 'gt_native'):
                            assert np.array_equal(arrays[name], z[name]), ('prior discrete', case_key, name)
                    prior_checks.append(dict(key=case_key, per_reference_distance_maxabs=distance_error, discrete_equal=True))
                dest = out / metadata['npz']
                np.savez_compressed(dest, **arrays)
                array_bytes += dest.stat().st_size
                metadata['npz_sha256'] = sha(dest)
                all_cases.append(metadata)
            print(json.dumps(dict(stage='query_done', class_name=cls, image=image, cases=len(all_cases), forwards=forward_count, elapsed=time.monotonic()-start)), flush=True)
        del banks, q
        torch.cuda.empty_cache()
    assert len(all_cases) == len(p['cases']) == p['counts']['records']
    assert len(used_cache) == len(available) == 316
    assert len(prior_checks) == p['counts']['prior_exact_records']
    assert forward_count == p['budget']['max_forward_images'] == 453
    budget()
    assert sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) < p['budget']['output_disk_bytes_cap']
    save(out / 'case_bundle.json', dict(status='PASS', cases=all_cases, protocol_sha256=sha(args.protocol), prior_bundle_sha256=p['prior_bundle_sha256'], preflight_sha256=sha(args.preflight), reused_features=used_cache, prior_case_checks=prior_checks, features_sha256={f.name:sha(f) for f in sorted((out/'features').glob('*.npz'))}, versions=versions, comparisons=comparisons, feature_parity=parity, forward_images=forward_count, elapsed_seconds=time.monotonic()-start, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(), input_files=len(p['data_files']), input_bytes=input_bytes, array_bytes=array_bytes, original_maps_available=False, old_keep_pixelwise_available=False, scope='original-pipeline reconstruction with legacy feature, score, keep-fraction and pixel-count checks; not old-map or pixelwise old-keep recovery'))

    assert sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) < p['budget']['output_disk_bytes_cap'], 'final output disk cap'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--preflight', type=Path, required=True)
    parser.add_argument('--prior-root', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    for protected in (args.project_root.resolve(), args.source_root.resolve(), args.prior_root.resolve()):
        if out == protected or protected in out.parents or out in protected.parents:
            raise ValueError('Output must be separate from original project and frozen source snapshot')
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        run(args, args.output)
    except Exception as exc:
        progress = read(args.output / 'progress.json') if (args.output / 'progress.json').exists() else dict(attempted_forward_images=0)
        save(args.output / 'failure.json', dict(status='FAILED', exception=repr(exc), traceback=traceback.format_exc(), progress=progress))
        raise


if __name__ == '__main__':
    main()
