#!/usr/bin/env python3
"""Read-only CPU extraction from sealed crop6 maps into a NEW output directory.

Only existing maps, native readouts, metadata and GT masks are read. No encoder,
GPU, new score rule or threshold selection is involved. The original six score
rules and normal-only thresholds are independently replayed before success.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zipfile
import numpy as np
import scipy
from scipy.ndimage import label

CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
SEEDS = (17, 29, 43)
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')
MAPS = ('W', 'H', 'L', 'HF', 'LF')
ARM_MAP = dict(zip(('W_same_readout', 'HiCrop', 'LoCrop', 'HiFusion', 'LoFusion'), MAPS))
ALL_ARMS = ('AD_P',) + tuple(ARM_MAP)
TOP_COUNT = 2007
SMALL_AREA = 196
PROTOCOL_SHA256 = '96660bab601e032789687640d3297985189dc800b9e02e3e9e74aa68afb36017'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def safe_file(root, name):
    p = (root / name).resolve()
    require(p.is_relative_to(root.resolve()) and p.is_file(), 'Invalid source path: ' + name)
    return p


def verify_files(root, bindings, verified):
    for name, expected in bindings.items():
        p = safe_file(root, name)
        got = sha(p)
        require(got == expected, 'Source hash mismatch: ' + str(p))
        verified[str(p)] = got


def readout(values, count=TOP_COUNT):
    a = np.asarray(values, dtype=np.float64).ravel()
    require(a.size >= count > 0 and np.isfinite(a).all(), 'Invalid finite map/top count')
    return float(np.partition(a, a.size - count)[-count:].mean()), float(a.max())


def robust_fit(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.shape == (50,) and np.isfinite(a).all(), 'Need 50 finite fit normals')
    q1, med, q3 = np.quantile(a, [.25, .5, .75])
    iqr = float(q3 - q1)
    require(iqr > 1e-6 * max(1., float(np.abs(a).max())), 'Degenerate fit IQR')
    return {'median': float(med), 'iqr': iqr}


def rank49(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.shape == (50,) and np.isfinite(a).all(), 'Need 50 finite threshold normals')
    return float(np.sort(a)[48])


def make_maps(raw, scales):
    w, h, low = [np.asarray(raw[j], dtype=np.float32) for j in range(3)]
    return {'W': w, 'H': h, 'L': low,
            'HF': (.5 * w / scales['W']['iqr'] + .5 * h / scales['H']['iqr']).astype(np.float32),
            'LF': (.5 * w / scales['W']['iqr'] + .5 * low / scales['L']['iqr']).astype(np.float32)}


def component_rows(gt, maps, thresholds):
    require(gt.ndim == 2 and np.isin(gt, [0, 1]).all(), 'Mask must be binary 2D')
    cc, number = label(gt.astype(bool), np.ones((3, 3), dtype=np.uint8))
    area = np.bincount(cc.ravel(), minlength=number + 1)
    hits = {}
    for arm, values in maps.items():
        require(values.shape == gt.shape and np.isfinite(values).all(), 'Map/mask mismatch')
        hits[arm] = np.bincount(cc[(values > thresholds[arm]) & (cc > 0)], minlength=number + 1)
    return [dict(component_id=i, area=int(area[i]), small=bool(area[i] <= SMALL_AREA),
                 hits={arm: int(v[i]) for arm, v in hits.items()},
                 coverage={arm: float(v[i] / area[i]) for arm, v in hits.items()})
            for i in range(1, number + 1)]


class JsonArray:
    def __init__(self, path):
        self.file = gzip.open(path, 'wt', encoding='utf-8')
        self.file.write('[')
        self.count = 0

    def add(self, value):
        self.file.write((',' if self.count else '') + '\n' + json.dumps(value, ensure_ascii=False, allow_nan=False))
        self.count += 1

    def close(self):
        self.file.write('\n]\n')
        self.file.close()


def validate_protocol(path, expected, root):
    require(sha(path) == expected, 'Analysis protocol hash mismatch')
    plan = read(path)
    require(plan['version'] == 'rank-error-bridge-v1', 'Wrong analysis protocol')
    scope = plan['scope']
    require(tuple(scope['classes']) == CLASSES and tuple(scope['seeds']) == SEEDS and
            tuple(scope['conditions']) == CONDITIONS and scope['unique_test_images'] == 960 and
            scope['normal_fit_per_class'] == scope['normal_threshold_per_class'] == 50 and
            scope['K'] == 4, 'Analysis scope mismatch')
    compute = plan['compute']
    require(compute['device'] == 'CPU only' and compute['threads'] == 1 and
            compute['new_gpu_jobs'] == 0 and Path(compute['source_root']).resolve() == root and
            0 < compute['max_wall_seconds'] <= 7200, 'Compute scope mismatch')
    return plan


def run(root, out, expected_receipt, protocol_path, expected_protocol):
    started = time.perf_counter()
    root = root.resolve()
    plan = validate_protocol(protocol_path, expected_protocol, root)
    def guard():
        require(time.perf_counter() - started < plan['compute']['max_wall_seconds'], 'Frozen wall-time budget exceeded')
    require(not out.exists(), 'Never overwrite output directory')
    require(not out.resolve().is_relative_to(root), 'Keep extraction outside frozen source root')
    require(sha(root / 'score_receipt.json') == expected_receipt, 'Root receipt differs from frozen input')
    out.mkdir(parents=True)
    verified = {str(root / 'score_receipt.json'): expected_receipt}
    protocol_sha256 = sha(protocol_path)
    streams = []
    try:
        prefix = 'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/'
        require(all(k.startswith(prefix) for k in plan['input_sha256']), 'Unexpected protocol input root')
        verify_files(root, {k[len(prefix):]:v for k,v in plan['input_sha256'].items()}, verified)
        receipt = read(root / 'score_receipt.json')
        require(receipt['status'] in ('SCORES_SEALED', 'COMPLETE_SEALED', 'COMPLETE_VERIFIED'), 'Root scores not sealed')
        verify_files(root, receipt['artifacts'], verified)
        verify_files(root, receipt['source_sha256'], verified)
        protocol = read(root / 'protocol.json')
        require(tuple(protocol['classes']) == CLASSES and tuple(protocol['seeds']) == SEEDS and
                tuple(protocol['conditions']) == CONDITIONS and protocol['K'] == 4, 'Unexpected source protocol')
        manifest = read(root / 'assets/manifest.json')
        seal = read(root / 'evaluationinput_seal.json')
        verify_files(root, seal['artifacts'], verified)
        eval_index = read(root / 'evaluation/index.json')
        require(len(eval_index) == 3840, 'Wrong evaluation image count')
        eval_lookup = {(x['class_name'], x['condition'], x['image']): (i, x) for i, x in enumerate(eval_index)}
        require(len(eval_lookup) == len(eval_index), 'Duplicate evaluation key')
        expected_groups = {f'{c}_s{s}' for c in CLASSES for s in SEEDS}
        require(set(receipt['groups']) == expected_groups, 'Need exact 18 groups')
        # A compressed npz cannot be memory-mapped. Stream its single trusted NPY
        # member to new temporary storage, then map it without a 770 MB allocation.
        mask_temp = out / '_masks.npy'
        with zipfile.ZipFile(root / 'evaluation/masks.npz') as z:
            require(z.namelist() == ['masks.npy'], 'Unexpected mask archive members')
            require(z.getinfo('masks.npy').file_size < (1 << 30), 'Unexpected mask archive size')
            with z.open('masks.npy') as src, mask_temp.open('xb') as dst:
                shutil.copyfileobj(src, dst, 8 << 20)
        masks = np.load(mask_temp, mmap_mode='r', allow_pickle=False)
        require(masks.shape == (3840, 448, 448) and masks.dtype == np.uint8, 'Wrong mask geometry/dtype')
        outputs = JsonArray(out / 'readouts.json.gz')
        components = JsonArray(out / 'components.json.gz')
        streams = [outputs, components]
        groups = {}
        empty_positive = []
        total_decision_checks = 0
        for cls in CLASSES:
            spec = manifest['classes'][cls]
            fit_ids, threshold_ids, test_ids = map(set, (spec['normal_fit'], spec['normal_threshold'], spec['test']))
            require(len(fit_ids) == len(threshold_ids) == 50 and not fit_ids & threshold_ids and
                    not (fit_ids | threshold_ids) & test_ids, 'Invalid role split')
            for seed in SEEDS:
                name = f'{cls}_s{seed}'
                guard()
                started_group = time.perf_counter()
                binding = receipt['groups'][name]
                group_receipt_path = safe_file(root, binding['receipt'])
                require(group_receipt_path == (root / 'groups' / name / 'score_receipt.json'), 'Wrong group receipt location')
                verify_files(root, {binding['receipt']: binding['sha256']}, verified)
                group_receipt = read(group_receipt_path)
                require(group_receipt['status'] == 'SCORES_SEALED', 'Group not sealed')
                directory = group_receipt_path.parent
                verify_files(directory, group_receipt['artifacts'], verified)
                require(group_receipt['protocol_sha256'] == verified[str(root / 'protocol.json')], 'Group protocol mismatch')
                require(group_receipt['source_sha256'] == receipt['source_sha256'], 'Group source mismatch')
                index, scores, params = [read(directory / f'{k}.json') for k in ('index', 'scores', 'parameters')]
                count = 100 + 4 * len(test_ids)
                require(len(index) == len(scores) == group_receipt['records'] == count, 'Record count mismatch')
                actual_keys = set()
                fi, ti, test = [], [], []
                for i, (row, score) in enumerate(zip(index, scores)):
                    require(row['class_name'] == cls and row['seed'] == seed, 'Wrong group identity')
                    require(all(score[k] == v for k, v in row.items()) and score['index'] == i, 'Score/index identity mismatch')
                    key = row['group'], row['condition'], row['image']
                    require(key not in actual_keys, 'Duplicate group identity')
                    actual_keys.add(key)
                    if row['group'] == 'normal_fit': fi.append(i)
                    elif row['group'] == 'normal_threshold': ti.append(i)
                    elif row['group'] == 'test': test.append(i)
                    else: raise ValueError('Unknown group role')
                expected_keys = {('normal_fit', 'clean', x) for x in fit_ids} | {('normal_threshold', 'clean', x) for x in threshold_ids} | {('test', c, x) for c in CONDITIONS for x in test_ids}
                require(actual_keys == expected_keys, 'Missing or extra role/image/condition')
                raw = np.load(directory / 'rawmaps.npy', mmap_mode='r', allow_pickle=False)
                native = np.load(directory / 'native_top.npy', allow_pickle=False)
                require(raw.shape == (count, 3, 448, 448) and raw.dtype == np.float32, 'Wrong raw map layout')
                require(native.shape == (count,) and native.dtype == np.float64 and np.isfinite(native).all(), 'Invalid native readout')
                normal_top = np.array([[readout(raw[i, j])[0] for j in range(3)] for i in fi])
                scales = {arm: robust_fit(normal_top[:, j]) for j, arm in enumerate(('W', 'H', 'L'))}
                for arm in ('W', 'H', 'L'):
                    for k in ('median', 'iqr'):
                        require(np.isclose(scales[arm][k], params['scales'][arm][k], rtol=1e-6, atol=1e-8), 'Map scale parity failed')
                values = {arm: np.empty((count, 2), dtype=np.float64) for arm in MAPS}
                for i in fi + ti:
                    for arm, array in make_maps(raw[i], scales).items(): values[arm][i] = readout(array)
                pixel_thresholds = {arm: rank49(values[arm][ti, 1]) for arm in MAPS}
                component_count = 0
                for i in test:
                    guard()
                    row = index[i]
                    eval_i, er = eval_lookup[(cls, row['condition'], row['image'])]
                    require(er['label'] in (0, 1) and er['label'] == int('/Anomaly/' in row['image']), 'Label mismatch')
                    maps = make_maps(raw[i], scales)
                    for arm, array in maps.items(): values[arm][i] = readout(array)
                    gt = masks[eval_i]
                    require(np.isin(gt, [0, 1]).all() and int(gt.sum()) == er['mask448_pixels'], 'Mask pixel count mismatch')
                    require(er['label'] or not gt.any(), 'Normal image has a positive mask')
                    if er['label']:
                        rows = component_rows(gt, maps, pixel_thresholds)
                        identity = dict(class_name=cls, seed=seed, image=row['image'], condition=row['condition'])
                        if not rows: empty_positive.append(identity)
                        for comp in rows:
                            components.add(dict(**identity, **comp))
                        component_count += len(rows)
                parity = {}
                for arm in ALL_ARMS:
                    map_arm = 'W' if arm == 'AD_P' else ARM_MAP[arm]
                    top = native if arm == 'AD_P' else values[map_arm][:, 0]
                    maximum = values[map_arm][:, 1]
                    tp, mp = robust_fit(top[fi]), robust_fit(maximum[fi])
                    rebuilt = np.maximum((top - tp['median']) / tp['iqr'], (maximum - mp['median']) / mp['iqr'])
                    producer = np.array([r['scores'][arm] for r in scores], dtype=np.float64)
                    require(np.isfinite(producer).all(), 'Nonfinite stored score')
                    error = float(np.max(np.abs(rebuilt - producer)))
                    require(np.allclose(rebuilt, producer, rtol=2e-5, atol=2e-5), 'Scalar parity failed: ' + name + '/' + arm)
                    threshold = rank49(rebuilt[ti])
                    require(np.isclose(threshold, params['arms'][arm]['threshold'], rtol=2e-5, atol=2e-5), 'Threshold parity failed')
                    require(np.array_equal(rebuilt > threshold, producer > params['arms'][arm]['threshold']), 'Strict decision parity failed')
                    for feature, fit in (('top', tp), ('max', mp)):
                        for k, v in fit.items():
                            require(np.isclose(v, params['arms'][arm][feature][k], rtol=2e-5, atol=2e-5), 'Score fit parity failed')
                    parity[arm] = dict(max_abs_error=error, threshold=threshold, decisions_checked=count)
                    total_decision_checks += count
                for i, row in enumerate(index):
                    outputs.add(dict(**row, label=int('/Anomaly/' in row['image']), native_top=float(native[i]),
                                     maps={a: dict(top=float(values[a][i, 0]), max=float(values[a][i, 1])) for a in MAPS}))
                groups[name] = dict(records=count, test_records=len(test), components=component_count,
                                    pixel_thresholds=pixel_thresholds, parity=parity, elapsed_seconds=time.perf_counter()-started_group)
                del raw
                print(json.dumps(dict(stage='GROUP_COMPLETE', group=name, **groups[name])), flush=True)
        outputs.close(); components.close(); streams = []
        require(outputs.count == 13320 and total_decision_checks == 79920, 'Final coverage mismatch')
        del masks
        mask_temp.unlink()
        result = dict(status='PASS_FROZEN_MAP_EXTRACTION', root=str(root), source_receipt_sha256=expected_receipt,
                      extractor_sha256=sha(__file__), protocol_sha256=protocol_sha256, normal_development_only=False,
                      scope='Previously exposed six-class development test and original clean fit/threshold; no independent confirmation',
                      schema='rank-error-map-extraction-v1', readout_rows=outputs.count, component_rows=components.count,
                      small_component_definition='8-connected binary GT at448, area<=196 pixels',
                      strict_pixel_threshold='clean threshold50 max scores, order statistic49, strict greater',
                      strict_image_decision_checks=total_decision_checks, empty_positive_images=empty_positive,
                      source_sha256=verified, groups=groups, output_sha256={f:sha(out/f) for f in ('readouts.json.gz','components.json.gz')},
                      new_gpu_work=False, encoder_forwards=0, elapsed_seconds=time.perf_counter()-started,
                      runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, threads=1))
        guard()
        write(out / 'receipt.json', result)
        print(json.dumps({k: result[k] for k in ('status','readout_rows','component_rows','strict_image_decision_checks','elapsed_seconds')}), flush=True)
    except Exception as exc:
        for stream in streams:
            try: stream.close()
            except Exception: pass
        write(out / 'failure.json', dict(status='FAILED_NO_AUTO_RETRY', error=repr(exc), source_sha256=verified, protocol_sha256=protocol_sha256,
                                        elapsed_seconds=time.perf_counter()-started, extractor_sha256=sha(__file__)))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--expected-root-receipt-sha256', required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--expected-protocol-sha256', default=PROTOCOL_SHA256)
    args = p.parse_args()
    run(args.root, args.out, args.expected_root_receipt_sha256, args.protocol, args.expected_protocol_sha256)


if __name__ == '__main__':
    main()
