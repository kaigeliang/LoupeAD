"""D037: freeze, score cached maps, and export before separate label evaluation."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from research.course.p3_readout import CONFIGS, ARMS, fit_scale, scores, normal_threshold
from research.course.p3_hotspot import fit_hotspot, transform_map

BASE = ROOT / 'research/outputs/course_p1p2'
OLD = ROOT / 'research/outputs/course_p3_readout_v1'
OUT = ROOT / 'research/outputs/course_p3_hotspot_v1'
RUN = ROOT / 'runs/course_p3_hotspot_v1'
RAW = ROOT / 'runs/course_p1p2_v1/predictions'
SPATIAL_SPLITS = ('primary', '00', '01', '02', '03')
NEW_ARMS = (*ARMS, 'C', 'H')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temp, path)


def gzwrite(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    # Empty gzip filename and fixed mtime make copies reproducible.
    with temp.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False).encode())
    os.replace(temp, path)


def gzread(path):
    with gzip.open(path, 'rt') as f:
        return json.load(f)


def signature(path):
    s = Path(path).stat()
    return [s.st_size, s.st_mtime_ns, s.st_ctime_ns, s.st_ino]


def key(image):
    return hashlib.sha256(image.encode()).hexdigest()[:20]


def log(message):
    print(message, flush=True)


def check_frozen():
    protocol = read(OUT / 'execution_protocol.json')
    for name, expected in protocol['source_sha256'].items():
        assert sha(ROOT / name) == expected, ('Frozen source changed', name)
    return protocol


def freeze():
    if (OUT / 'execution_protocol.json').exists():
        check_frozen()
        log('Existing protocol verified; unchanged experiment resumed')
        return
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    manifest = read(BASE / 'manifest.json')
    old_split = read(ROOT / 'research/outputs/p3_design_20261022/normal_split_design.json')
    assert old_split['source_manifest_sha256'] == sha(BASE / 'manifest.json')
    splits = {'primary': old_split['classes']}
    for split_id in (f'{i:02}' for i in range(16)):
        splits[split_id] = {}
        for cls, spec in manifest['classes'].items():
            ids = sorted(spec['calibration'], key=lambda x: hashlib.sha256(
                ('p3-calibration-stability-v1|' + split_id + '|' + x).encode()).hexdigest())
            assert len(ids) == len(set(ids)) == 100
            splits[split_id][cls] = {'normal_fit': ids[:50], 'normal_threshold': ids[50:]}
    write(OUT / 'normal_splits.json', splits)
    source_paths = [
        'docs/P3_NEXT_STEP_PLAN.md', 'research/course/p3_hotspot.py',
        'research/course/p3_readout.py', 'research/course/metrics.py',
        'scripts/course/run_p3_hotspot.py', 'scripts/course/evaluate_p3_hotspot_images.py',
        'scripts/course/evaluate_p3_hotspot_pixels.py',
        'scripts/diagnostics/analyze_ad_upsampling.py',
        'research/course/protocol.json', 'research/outputs/course_p1p2/manifest.json',
        'research/outputs/course_p1p2/metrics_by_class.json',
        'research/outputs/course_p3_readout_v1/scalar_features.json.gz',
        'research/outputs/course_p3_readout_v1/scores.json.gz',
        'research/outputs/course_p3_readout_v1/parameters.json',
        'research/outputs/course_p3_readout_v1/source_inventory.json.gz',
        'research/outputs/p3_design_20261022/normal_split_design.json',
        'research/outputs/course_p3_hotspot_v1/normal_splits.json',
    ]
    inventory = gzread(OLD / 'source_inventory.json.gz')
    for path, expected in inventory.items():
        assert signature(ROOT / path) == expected['stat'], ('Baseline cache changed', path)
    write(OUT / 'execution_protocol.json', {
        'version': 'p3-hotspot-v1', 'decision': 'D037', 'configs': list(CONFIGS),
        'classes': list(manifest['classes']), 'arms': list(NEW_ARMS),
        'scalar_splits': [f'{i:02}' for i in range(16)],
        'spatial_splits': list(SPATIAL_SPLITS), 'normal_fit': 50, 'normal_threshold': 50,
        'alpha': .05, 'threshold_rank': 49, 'bootstrap_repetitions': 2000,
        'bootstrap_seed': 20261022, 'source_sha256': {p: sha(ROOT / p) for p in source_paths},
        'derived_map_dtype': 'float64', 'derived_maps': 'primary only, C/H, separate uncompressed NPZ',
        'source_cache_initial_stat_checks': len(inventory),
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runtime': {'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
                    'cpu_threads': os.environ.get('OPENBLAS_NUM_THREADS'), 'gpu_used': False},
        'scope': 'Fixed D036 matrix; cached CPU scoring; exposed development benchmark; no model forward or training',
        'score_freeze_policy': 'Each complete split exported and hashed before its separate evaluation',
    })
    log('D037 protocol, normal splits and source hashes frozen')


def baseline_block(block, group):
    byid = {r['image']: r for r in block}
    fit_rows = [byid[x] for x in group['normal_fit']]
    assert all(r['role'] == 'calibration' for r in fit_rows)
    fit = {'global': fit_scale([r['global_score'] for r in fit_rows]),
           'local': fit_scale([r['local_max'] for r in fit_rows])}
    sc, zg, zl = scores([r['global_score'] for r in block], [r['local_max'] for r in block],
                        [r['top1'] for r in block], fit)
    cal_ids = set(group['normal_threshold'])
    cal = np.array([r['image'] in cal_ids for r in block])
    allcal = np.array([r['role'] == 'calibration' for r in block])
    assert cal.sum() == 50 and allcal.sum() == 100
    thresholds = {arm: normal_threshold(sc[arm][allcal if arm == 'B0' else cal]) for arm in ARMS}
    return fit, sc, zg, zl, thresholds, cal


def stability():
    protocol = check_frozen()
    receipt_path = OUT / 'stability/score_receipt.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
        for split_id in protocol['scalar_splits']:
            assert sha(OUT / f'stability/scores/{split_id}.json.gz') == receipt['scores_sha256'][split_id]
            assert sha(OUT / f'stability/parameters/{split_id}.json') == receipt['parameters_sha256'][split_id]
        log('Existing stability scores verified')
        return
    features = gzread(OLD / 'scalar_features.json.gz')
    splits = read(OUT / 'normal_splits.json')
    shas, pshas = {}, {}
    for split_id in protocol['scalar_splits']:
        result, parameters = [], {}
        for cid in CONFIGS:
            parameters[cid] = {}
            for cls, group in splits[split_id].items():
                block = [r for r in features if r['configuration'] == cid and r['class_name'] == cls]
                fit, sc, zg, zl, thresholds, _ = baseline_block(block, group)
                parameters[cid][cls] = {'fit': fit, 'thresholds': thresholds}
                for i, r in enumerate(block):
                    result.append(dict(r, z_global=float(zg[i]), z_local=float(zl[i]),
                                       scores={a: float(sc[a][i]) for a in ARMS},
                                       decisions={a: int(sc[a][i] > thresholds[a]) for a in ARMS}))
        assert len(result) == 6240
        score_path = OUT / f'stability/scores/{split_id}.json.gz'
        parameter_path = OUT / f'stability/parameters/{split_id}.json'
        gzwrite(score_path, result)
        write(parameter_path, parameters)
        shas[split_id], pshas[split_id] = sha(score_path), sha(parameter_path)
        log(f'stability split {split_id}: all 6240 scores frozen')
    write(receipt_path, {'status': 'SCORES_FROZEN_BEFORE_EVALUATION', 'records_per_split': 6240,
                        'splits': protocol['scalar_splits'], 'scores_sha256': shas,
                        'parameters_sha256': pshas, 'labels_used_for_fit_or_threshold': False,
                        'gt_masks_read': 0, 'new_model_forward': 0})


def load_source(row, inventory, full_hash):
    path = RAW / row['configuration'] / row['class_name'] / (key(row['image']) + '.npz')
    rel = str(path.relative_to(ROOT))
    assert signature(path) == inventory[rel]['stat'], rel
    if full_hash:
        payload = path.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == inventory[rel]['sha256'] == row['map_sha256']
        meta_path = path.with_suffix('.json')
        meta_rel = str(meta_path.relative_to(ROOT))
        assert signature(meta_path) == inventory[meta_rel]['stat']
        meta_bytes = meta_path.read_bytes()
        assert hashlib.sha256(meta_bytes).hexdigest() == inventory[meta_rel]['sha256']
        meta = json.loads(meta_bytes)
        assert all(meta[k] == row[k] for k in ('image', 'class_name', 'configuration', 'role'))
        assert float(meta['score']) == row['global_score']
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            amap = z['map'].astype(np.float64)
    else:
        with np.load(path, allow_pickle=False) as z:
            amap = z['map'].astype(np.float64)
    assert amap.shape == (448, 448) and np.isfinite(amap).all()
    return amap


def score_configuration(split_id, cid):
    check_frozen()
    assert split_id in SPATIAL_SPLITS and cid in CONFIGS
    part_path = RUN / f'scoring_parts/{split_id}/{cid}.json.gz'
    if part_path.exists():
        part = gzread(part_path)
        assert part['protocol_sha256'] == sha(OUT / 'execution_protocol.json')
        for path, expected in part['derived_inventory'].items():
            assert signature(ROOT / path) == expected['stat'], path
        for par in part['parameters'].values():
            assert sha(ROOT / par['fit_map_path']) == par['fit_map_sha256']
        log(f'score {split_id}/{cid}: completed part verified')
        return
    features = [r for r in gzread(OLD / 'scalar_features.json.gz') if r['configuration'] == cid]
    inventory = gzread(OLD / 'source_inventory.json.gz')
    split = read(OUT / 'normal_splits.json')[split_id]
    result, parameters, derived_inventory, timing = [], {}, {}, []
    start = time.perf_counter()
    for cls, group in split.items():
        block = [r for r in features if r['class_name'] == cls]
        byid = {r['image']: r for r in block}
        normal_maps = np.stack([load_source(byid[x], inventory, full_hash=False) for x in group['normal_fit']])
        t = time.perf_counter()
        spatial_fit = fit_hotspot(normal_maps)
        fit_seconds = time.perf_counter() - t
        del normal_maps
        fit_path = RUN / f'fits/{split_id}/{cid}/{cls}.npz'
        fit_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(fit_path, **spatial_fit)
        local = {'C': [], 'H': []}
        local_seconds, io_seconds, save_seconds = [], [], []
        for row in block:
            t = time.perf_counter()
            amap = load_source(row, inventory, full_hash=split_id == 'primary')
            io_seconds.append(time.perf_counter() - t)
            t = time.perf_counter()
            maps = transform_map(amap, spatial_fit)
            for arm in ('C', 'H'):
                local[arm].append(float(maps[arm].max()))
            local_seconds.append(time.perf_counter() - t)
            if split_id == 'primary':
                t = time.perf_counter()
                derived = RUN / f'maps/{cid}/{cls}/{key(row["image"])}.npz'
                derived.parent.mkdir(parents=True, exist_ok=True)
                np.savez(derived, **maps)
                derived_inventory[str(derived.relative_to(ROOT))] = {'sha256': sha(derived), 'stat': signature(derived)}
                save_seconds.append(time.perf_counter() - t)
        fit, sc, zg, zl, thresholds, cal = baseline_block(block, group)
        fit_mask = np.array([r['image'] in set(group['normal_fit']) for r in block])
        for arm in ('C', 'H'):
            local[arm] = np.asarray(local[arm])
            fit[arm] = fit_scale(local[arm][fit_mask])
            znew = (local[arm] - fit[arm]['median']) / fit[arm]['scale']
            sc[arm] = np.maximum(zg, znew)
            thresholds[arm] = normal_threshold(sc[arm][cal])
        map_thresholds = {'M': normal_threshold(np.array([r['local_max'] for r in block])[cal])}
        map_thresholds.update({arm: normal_threshold(local[arm][cal]) for arm in ('C', 'H')})
        parameters[cls] = {'fit': fit, 'thresholds': thresholds, 'map_thresholds': map_thresholds,
                           'fit_map_path': str(fit_path.relative_to(ROOT)), 'fit_map_sha256': sha(fit_path),
                           'spatial': {'epsilon': spatial_fit['epsilon'], 'shared_floor': spatial_fit['shared_floor'],
                                       'shared_floor_trigger_fraction': float((spatial_fit['v'] < spatial_fit['shared_floor']).mean()),
                                       'v_below_epsilon_fraction': float((spatial_fit['v'] < spatial_fit['epsilon']).mean()),
                                       'effective_epsilon_floor_fraction': float((spatial_fit['v'] < spatial_fit['epsilon']).mean()) if spatial_fit['epsilon'] >= spatial_fit['shared_floor'] else 0.,
                                       'd_min': float(spatial_fit['d'].min()), 'd_median': float(np.median(spatial_fit['d'])),
                                       'd_max': float(spatial_fit['d'].max())}}
        for i, row in enumerate(block):
            result.append(dict(row, local_C=float(local['C'][i]), local_H=float(local['H'][i]),
                               z_global=float(zg[i]), z_local=float(zl[i]),
                               scores={a: float(sc[a][i]) for a in NEW_ARMS},
                               decisions={a: int(sc[a][i] > thresholds[a]) for a in NEW_ARMS}))
        bench = []
        if split_id == 'primary':
            tests = [r for r in block if r['role'] == 'test']
            selected = [tests[i] for i in np.linspace(0, len(tests) - 1, 8, dtype=int)]
            for row in selected:
                amap = load_source(row, inventory, full_hash=False)
                def candidate():
                    local_h = float(transform_map(amap, spatial_fit)['H'].max())
                    return max((row['global_score'] - fit['global']['median']) / fit['global']['scale'],
                               (local_h - fit['H']['median']) / fit['H']['scale']) > thresholds['H']
                for _ in range(3):
                    candidate()
                for _ in range(20):
                    t = time.perf_counter()
                    candidate()
                    bench.append((time.perf_counter() - t) * 1000)
        timing.append({'class_name': cls, 'fit_seconds': fit_seconds, 'load_hash_seconds': sum(io_seconds),
                       'spatial_readout_seconds': sum(local_seconds), 'save_hash_seconds': sum(save_seconds),
                       'candidate_only_cpu_ms': bench})
        log(f'score {split_id}/{cid}/{cls}: {len(block)} maps; fit {fit_seconds:.2f}s')
    assert len(result) == 1560
    gzwrite(part_path, {'status': 'SCORED_NO_LABEL_EVALUATION', 'protocol_sha256': sha(OUT / 'execution_protocol.json'),
                        'split_id': split_id, 'configuration': cid, 'records': result, 'parameters': parameters,
                        'derived_inventory': derived_inventory, 'timing': timing,
                        'wall_seconds': time.perf_counter() - start,
                        'max_rss_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    log(f'complete {split_id}/{cid}: 1560 frozen scalar records')


def assemble(split_id):
    check_frozen()
    assert split_id in SPATIAL_SPLITS
    receipt_path = OUT / f'score_receipts/{split_id}.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
        assert sha(OUT / f'scores/{split_id}.json.gz') == receipt['scores_sha256']
        assert sha(OUT / f'parameters/{split_id}.json') == receipt['parameters_sha256']
        if split_id == 'primary':
            assert sha(OUT / 'derived_inventory.json.gz') == receipt['derived_inventory_sha256']
        log(f'{split_id}: existing assembled score receipt verified')
        return
    records, parameters, inventory, cost, part_hashes = [], {}, {}, {}, {}
    for cid in CONFIGS:
        path = RUN / f'scoring_parts/{split_id}/{cid}.json.gz'
        part = gzread(path)
        assert part['protocol_sha256'] == sha(OUT / 'execution_protocol.json')
        records.extend(part['records'])
        parameters[cid] = part['parameters']
        inventory.update(part['derived_inventory'])
        cost[cid] = {k: part[k] for k in ('timing', 'wall_seconds', 'max_rss_kib_linux')}
        part_hashes[str(path.relative_to(ROOT))] = sha(path)
    assert len(records) == 6240 and len({(r['configuration'], r['image']) for r in records}) == 6240
    if split_id == 'primary':
        old = {(r['configuration'], r['image']): r for r in gzread(OLD / 'scores.json.gz')}
        old_params = read(OLD / 'parameters.json')
        for row in records:
            previous = old[row['configuration'], row['image']]
            for arm in ARMS:
                assert row['scores'][arm] == previous['scores'][arm]
                assert row['decisions'][arm] == previous['decisions'][arm]
        for cid in CONFIGS:
            for cls, par in parameters[cid].items():
                for arm in ARMS:
                    assert par['thresholds'][arm] == old_params[cid][cls]['thresholds'][arm]
        assert len(inventory) == 6240
        gzwrite(OUT / 'derived_inventory.json.gz', inventory)
    else:
        baseline = {(r['configuration'], r['image']): r for r in gzread(OUT / f'stability/scores/{split_id}.json.gz')}
        for row in records:
            for arm in ARMS:
                assert row['scores'][arm] == baseline[row['configuration'], row['image']]['scores'][arm]
    gzwrite(OUT / f'scores/{split_id}.json.gz', records)
    write(OUT / f'parameters/{split_id}.json', parameters)
    write(OUT / f'cost/{split_id}.json', cost)
    write(receipt_path, {'status': 'SCORES_FROZEN_BEFORE_EVALUATION', 'split_id': split_id, 'records': 6240,
                         'scores_sha256': sha(OUT / f'scores/{split_id}.json.gz'),
                         'parameters_sha256': sha(OUT / f'parameters/{split_id}.json'),
                         'derived_inventory_sha256': sha(OUT / 'derived_inventory.json.gz') if split_id == 'primary' else None,
                         'parts_sha256': part_hashes, 'original_arms_exact_reproduction': 'PASS',
                         'labels_used_for_fit_or_threshold': False, 'gt_masks_read': 0,
                         'new_model_forward': 0, 'training_steps': 0})
    log(f'{split_id}: 6240 scores/parameters frozen; original arms exactly reproduced')


def verify():
    protocol = check_frozen()
    stability_receipt = read(OUT / 'stability/score_receipt.json')
    for split_id in protocol['scalar_splits']:
        assert sha(OUT / f'stability/scores/{split_id}.json.gz') == stability_receipt['scores_sha256'][split_id]
        assert sha(OUT / f'stability/parameters/{split_id}.json') == stability_receipt['parameters_sha256'][split_id]
    source = gzread(OLD / 'source_inventory.json.gz')
    for path, expected in source.items():
        assert signature(ROOT / path) == expected['stat'], path
    assert sha(OUT / 'derived_inventory.json.gz') == read(OUT / 'score_receipts/primary.json')['derived_inventory_sha256']
    derived = gzread(OUT / 'derived_inventory.json.gz')
    for path, expected in derived.items():
        assert signature(ROOT / path) == expected['stat'], path
    for split_id in SPATIAL_SPLITS:
        receipt = read(OUT / f'score_receipts/{split_id}.json')
        assert sha(OUT / f'scores/{split_id}.json.gz') == receipt['scores_sha256']
        assert sha(OUT / f'parameters/{split_id}.json') == receipt['parameters_sha256']
        for path, expected in receipt['parts_sha256'].items():
            assert sha(ROOT / path) == expected
        for by_class in read(OUT / f'parameters/{split_id}.json').values():
            for par in by_class.values():
                assert sha(ROOT / par['fit_map_path']) == par['fit_map_sha256']
    write(OUT / 'source_verification.json', {'status': 'PASS', 'source_files_stat_unchanged': len(source),
                                           'source_map_hashes_reverified_primary': 6240,
                                           'derived_map_files_stat_unchanged': len(derived),
                                           'derived_map_bytes': sum(v['stat'][0] for v in derived.values()),
                                           'spatial_splits': list(SPATIAL_SPLITS), 'fit_arrays_hashes_verified': 120,
                                           'source_sha256': protocol['source_sha256'],
                                           'gpu_used': False, 'new_model_forward': 0, 'training_steps': 0})
    log('Source protection and all frozen spatial exports verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['freeze', 'stability', 'score', 'assemble', 'verify'])
    parser.add_argument('--split', choices=SPATIAL_SPLITS, default='primary')
    parser.add_argument('--configuration', choices=CONFIGS)
    args = parser.parse_args()
    if args.stage == 'score':
        if args.configuration is None:
            parser.error('score requires --configuration')
        score_configuration(args.split, args.configuration)
    elif args.stage == 'assemble':
        assemble(args.split)
    else:
        globals()[args.stage]()
