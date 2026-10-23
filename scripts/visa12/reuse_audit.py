"""Read-only CPU certification of the frozen six-class P1/P2 reuse boundary.

One pass over all 45,240 prediction NPZs checks bytes, identity and finite arrays;
image metrics and both normal-only thresholds are independently recomputed.
By default pixel metrics are NOT recomputed; their Git-pinned lineage is checked.
--recompute-pixels additionally replays the pinned histogram metric kernel on all
current test maps/official GT, and compares to the frozen old result. This can
certify numerical reuse if historical file-stat continuity is unavailable.
Outputs must be outside --legacy-root. Never imports the legacy runner (which
would create progress files), torch, or GPU libraries. No sampling shortcut.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = Path('research/outputs/course_p1p2')
RUN = Path('runs/course_p1p2_v1')
NEW = Path('research/course/visa12_v1')
WEIGHTS = {
    'weights/dinov2_vits14_pretrain.pth': 'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9',
    'weights/ViT-L-14-336px.pt': '3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02',
    'third_party/AnomalyCLIP/checkpoints/9_12_4_multiscale_visa/epoch_15.pth': '415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4',
}
NAMES = ['image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap',
         'aupro_005', 'aupro_030', 'fpr', 'recall']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def git_bytes(root, relative, revision='HEAD'):
    return subprocess.check_output(['git', '-C', str(root), 'show', f'{revision}:{relative}'])


def key(image):
    return hashlib.sha256(image.encode()).hexdigest()[:20]


def configs(protocol):
    return (['template_common448', 'template_noalign_common448', 'ae_common448',
             'ac_common448', 'ac_native_ac518'] +
            [f'ad_{track}_k{k}_s{seed}' for track in ['common448', 'native_ad448']
             for k in protocol['shots'] for seed in protocol['seeds']])


def independent_image_metrics(labels, scores, normals, maxima):
    """Exact tied-score ROC/AP without importing the original metric kernel."""
    y = np.asarray(labels, dtype=bool)
    s = np.asarray(scores, dtype=float)
    require(len(normals) == len(maxima) == 100, '100 normal calibration images required')
    threshold = sorted(normals)[95]  # ceil(101 * .95) == 96, 1-based
    map_threshold = sorted(maxima)[95]
    nn, na = int((~y).sum()), int(y.sum())
    require(nn > 0 and na > 0, 'Both test labels required for ranking metrics')
    # Group equal scores before integration; partial ordering within ties is irrelevant.
    order = np.argsort(-s, kind='stable')
    ss, yy = s[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    tp = np.cumsum(yy)[ends].astype(float)
    fp = (ends + 1) - tp
    roc = float(np.sum(np.diff(np.r_[0., fp / nn]) *
                       (np.r_[0., tp / na][:-1] + tp / na) / 2))
    ap = float(np.sum(np.diff(np.r_[0., tp]) / na * tp / (tp + fp)))
    decisions = s > threshold
    fpos = int(decisions[~y].sum())
    tpos = int(decisions[y].sum())
    p, z = fpos / nn, 1.959963984540054
    denominator = 1 + z * z / nn
    center = (p + z * z / (2 * nn)) / denominator
    radius = z * math.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn)) / denominator
    return dict(image_auroc=roc, image_ap=ap, threshold=threshold,
                map_threshold=map_threshold, fpr=p, recall=tpos / na,
                fpr_wilson95=[max(0, center - radius), min(1, center + radius)],
                normal_images=nn, anomaly_images=na, false_positive_images=fpos,
                true_positive_images=tpos, false_negative_images=na - tpos,
                calibration_normals=100, target_calibration_alpha=.05)


def stat_digest(root, paths):
    digest = hashlib.sha256()
    for rel in paths:
        stat = (root / rel).stat()
        digest.update(f'{rel}\0{stat.st_size}\0{stat.st_mtime_ns}\0{stat.st_ctime_ns}\0{stat.st_ino}\n'.encode())
    return dict(files=len(paths), stat_sha256=digest.hexdigest())


def original_inventory_paths(manifest, config_ids):
    """Exact ordering/fields of research/course/audit_inventory.py:inventory()."""
    queries = sorted((s for s in manifest['samples'] if s['role'] in ['calibration', 'test']),
                     key=lambda s: s['image'])
    paths = []
    for cid in sorted(config_ids):
        for s in queries:
            base = RUN / 'predictions' / cid / s['class_name'] / key(s['image'])
            paths.extend([base.with_suffix('.json'), base.with_suffix('.npz')])
    for cls in sorted(manifest['classes']):
        paths.extend(RUN / 'ae' / cls / name for name in ['best.pth', 'learning_curve.json', 'training_complete.json'])
    paths.extend(RUN / name for name in ['ad_common448_parity.json', 'ad_native_ad448_parity.json',
                                        'ac_common448_parity.json', 'ac_native_ac518_parity.json'])
    paths.extend(OLD / name for name in ['summary.json', 'metrics_by_class.json', 'evaluation_receipt.json'])
    paths.extend([Path('research/course/protocol.json'), OLD / 'manifest.json',
                  Path('scripts/course/evaluate.py'), Path('research/course/metrics.py'),
                  Path('research/course/operating.py')])
    return paths


def audit(legacy, out, result, recompute_pixels=False):
    start = time.monotonic()
    protected = {}

    def pin(relative, expected=None, git=True, legacy_copy=True):
        relative = Path(relative)
        path = ROOT / relative
        value = sha(path)
        if git:
            require(hashlib.sha256(git_bytes(ROOT, relative)).hexdigest() == value,
                    f'Uncommitted audit input: {relative}')
        if expected:
            require(value == expected, f'Frozen hash mismatch: {relative}')
        if legacy_copy:
            require(sha(legacy / relative) == value, f'Legacy/tracked mismatch: {relative}')
            protected[str(legacy / relative)] = value
        protected[str(path)] = value
        return value

    result['stage'] = 'frozen_receipt_and_source_lineage'
    protocol_hash = pin('research/course/protocol.json')
    manifest_hash = pin(OLD / 'manifest.json')
    p, m = read(ROOT / 'research/course/protocol.json'), read(ROOT / OLD / 'manifest.json')
    require(p['shots'] == [1, 2, 4, 8] and p['seeds'] == [17, 29, 43], 'Unexpected AD matrix')
    require(p['target_fpr'] == .05, 'Unexpected calibration alpha')
    require(m['protocol_sha256'] == protocol_hash and len(m['classes']) == 6, 'Legacy protocol mismatch')
    cids = configs(p)
    pin(OLD / 'artifact_manifest.json')
    artifacts = read(ROOT / OLD / 'artifact_manifest.json')['files']
    # Frozen numerical receipts/tables/source copies; prose navigation may have
    # deliberately changed since completion and is not needed for metric lineage.
    machine_files = [name for name in artifacts if name.endswith(('.json', '.csv', '.gz', '.py'))]
    for name in machine_files:
        pin(OLD / name, artifacts[name]['sha256'])
    pin(OLD / 'completion_receipt.json')
    complete = read(ROOT / OLD / 'completion_receipt.json')
    verification = read(ROOT / OLD / 'verification_receipt.json')
    evaluation = read(ROOT / OLD / 'evaluation_receipt.json')
    oracle = read(ROOT / OLD / 'pixel_oracle_validation.json')
    require(complete['status'] == 'COMPLETE_VERIFIED', 'Legacy completion not verified')
    require(complete['verification_receipt_sha256'] == sha(ROOT / OLD / 'verification_receipt.json'), 'Verification receipt lineage')
    require(verification['prediction_records_and_arrays_verified'] == 45240, 'Legacy verification coverage')
    require(verification['nested_bank_map_and_score_checks'] == 28080, 'Legacy nested-reference coverage')
    for receipt in [verification, evaluation, oracle]:
        require(receipt['protocol_sha256'] == protocol_hash, 'Receipt protocol mismatch')
    require(verification['manifest_sha256'] == evaluation['manifest_sha256'] == manifest_hash,
            'Receipt manifest mismatch')
    require(evaluation['status'] == 'ALL_CONFIGURATIONS_EVALUATED' and
            evaluation['complete_macro_configurations'] == 29 and
            not evaluation['missing_class_configurations'] and not evaluation['binning_review_required'],
            'Legacy evaluation incomplete')
    require(oracle['status'] == 'PASS' and len(oracle['checks']) == 42 and
            oracle['max_abs_error'] <= oracle['tolerance'] == .001, 'Legacy pixel oracle not passed')
    pin('scripts/course/evaluate.py', evaluation['evaluator_sha256'])
    pin('research/course/metrics.py', evaluation['metric_kernel_sha256'])
    pin('scripts/diagnostics/analyze_ad_upsampling.py', oracle['oracle_sha256'])
    pin('scripts/course/pixel_oracle.py')
    require(oracle['metric_module_sha256'] == evaluation['metric_kernel_sha256'], 'Oracle metric kernel mismatch')
    pin('research/course/p1_operating_mask_protocol.json', evaluation['operating_mask_protocol_sha256'])
    execution = read(ROOT / OLD / 'execution/receipt.json')
    for rel, expected in execution['files'].items():
        require(sha(legacy / RUN / rel) == expected, f'Legacy execution artifact changed: {rel}')
        protected[str(legacy / RUN / rel)] = expected
    source_hashes = {}
    for name in machine_files:
        if name.startswith('execution/execution_'):
            receipt = read(ROOT / OLD / name)
            for rel, expected in receipt['source_hashes'].items():
                pin(rel, expected)
                source_hashes[rel] = expected
            pin('scripts/course/run_baselines.py', receipt['runner_sha256'])
    source_snapshot_hash = pin('research/course/source_snapshots.json')
    source_count = 0
    for name, snapshot in read(ROOT / 'research/course/source_snapshots.json').items():
        for rel, expected in snapshot['files'].items():
            path = legacy / 'third_party' / name / rel
            require(sha(path) == expected, f'Official source pin changed: {name}/{rel}')
            protected[str(path)] = expected
            source_count += 1
    weights = {}
    for rel, expected in WEIGHTS.items():
        path = legacy / rel
        require(sha(path) == expected, f'Weight hash mismatch: {rel}')
        weights[rel] = expected
        protected[str(path)] = expected
    for cls, spec in m['classes'].items():
        training = read(legacy / RUN / 'ae' / cls / 'training_complete.json')
        curve = read(legacy / RUN / 'ae' / cls / 'learning_curve.json')
        require(training == verification['ae_training'][cls], f'AE receipt mismatch: {cls}')
        require(training['status'] == 'COMPLETE' and 30 <= len(curve) <= 150 and
                training['training_images'] == len(spec['train']) and training['validation_images'] == 64,
                f'AE normal-only training coverage: {cls}')
        require(abs(training['best_normal_validation_mse'] - min(r['validation_normal_mse'] for r in curve)) < 1e-12,
                f'AE validation selection mismatch: {cls}')
        require(sha(legacy / RUN / 'ae' / cls / 'best.pth') == training['checkpoint_sha256'], f'AE weight mismatch: {cls}')
        weights[str(RUN / 'ae' / cls / 'best.pth')] = training['checkpoint_sha256']
        protected[str(legacy / RUN / 'ae' / cls / 'best.pth')] = training['checkpoint_sha256']
    for track in ['common448', 'native_ad448']:
        parity = read(legacy / RUN / f'ad_{track}_parity.json')
        require({r['class_name'] for r in parity} == set(m['classes']) and
                all(r['faiss_vs_torch_max_abs'] < 2e-5 for r in parity), f'AD parity invalid: {track}')
    for track in ['common448', 'native_ac518']:
        parity = read(legacy / RUN / f'ac_{track}_parity.json')
        require(set(parity) == set(m['classes']) and
                all(max(r['errors'].values()) < 2e-5 for r in parity.values()), f'AC parity invalid: {track}')
    result['source_lineage'] = dict(git_commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                                    machine_artifacts_checked=len(machine_files), wrapper_hashes=source_hashes,
                                    official_source_files_checked=source_count, source_snapshot_sha256=source_snapshot_hash,
                                    weights=weights)

    result['stage'] = 'data_and_protocol_reuse'
    new_hash = pin(NEW / 'manifest.json', legacy_copy=False)
    pin(NEW / 'protocol.json', legacy_copy=False)
    pin(NEW / 'audit.json', legacy_copy=False)
    new, newp, data_audit = [read(ROOT / NEW / f'{name}.json') for name in ['manifest', 'protocol', 'audit']]
    require(data_audit['verification_status'] == 'VERIFIED' and not data_audit['errors'], 'Data audit not passed')
    require(new['old_manifest_sha256'] == manifest_hash == data_audit['source_sha256']['old_manifest'], 'New/old manifest lineage')
    require(new_hash == data_audit['manifest_sha256'], 'New manifest audit mismatch')
    require(new['protocol_sha256'] == sha(ROOT / NEW / 'protocol.json'), 'New protocol identity')
    for field in ['shots', 'seeds', 'reference_sampling', 'normal_calibration_per_class',
                  'normal_validation_per_class', 'target_fpr', 'geometry', 'tracks', 'ad', 'ac',
                  'template', 'ae', 'evaluation', 'source_pins']:
        require(p[field] == newp[field], f'New/old protocol scientific mismatch: {field}')
    by_image = {s['image']: s for s in new['samples']}
    data_bytes, files = 0, 0
    for cls, spec in m['classes'].items():
        require(spec == new['classes'][cls], f'Class spec differs: {cls}')
    for old_sample in m['samples']:
        s = by_image[old_sample['image']]
        require(all(s[field] == value for field, value in old_sample.items()), f'Old sample identity differs: {s["image"]}')
        for field, audit_field in [('image', 'image_audit'), ('mask', 'mask_audit')]:
            if s[field]:
                path = legacy / 'data/visa_course/raw' / s[field]
                info = s[audit_field]
                require(path.stat().st_size == info['bytes'] and sha(path) == info['sha256'], f'Raw data mismatch: {s[field]}')
                data_bytes += info['bytes']
                files += 1
    require(files == 4805, 'Unexpected old-six data coverage')
    result['data_reuse'] = dict(old_manifest_sha256=manifest_hash, visa12_manifest_sha256=new_hash,
                               files_sha256_checked=files, bytes_checked=data_bytes,
                               old_six_specs_and_sample_identities_exact=True,
                               decoder_checks='Inherited reviewed VisA12 audit; this invocation checks encoded byte hashes')

    pixel_class = None
    if recompute_pixels:
        from PIL import Image
        metric_spec = importlib.util.spec_from_file_location('frozen_course_pixel_metrics', ROOT / 'research/course/metrics.py')
        metric_module = importlib.util.module_from_spec(metric_spec)
        metric_spec.loader.exec_module(metric_module)
        pixel_class = metric_module.PixelHistogram
    result['stage'] = 'prediction_bytes_and_independent_image_metrics'
    metrics, summary = read(ROOT / OLD / 'metrics_by_class.json'), read(ROOT / OLD / 'summary.json')
    require(set(metrics) == set(summary) == set(cids), 'Configuration coverage differs')
    with gzip.open(ROOT / OLD / 'tables/per_image_predictions.csv.gz', 'rt', newline='') as exported:
        frozen_predictions = {(r['configuration'], r['image']): r for r in csv.DictReader(exported)}
    require(len(frozen_predictions) == 27840, 'Frozen test scalar export coverage')
    inv_paths = original_inventory_paths(m, cids)
    before = stat_digest(legacy, inv_paths)
    historical = verification['unchanged_base_inputs']['inventory']
    historical_stat_equal = before['stat_sha256'] == historical['stat_sha256']
    result['historical_inventory'] = dict(current=before, recorded=historical,
                                        matches=historical_stat_equal,
                                        note='Historical stat equality is required to inherit old pixel verification without a fresh CPU pixel evaluation. A mismatch is not evidence of corruption, but blocks automatic pixel reuse.')
    hash_file = out / 'prediction_hashes.jsonl.gz'
    count = 0
    prediction_bytes = 0
    max_error = 0.
    pixel_max_error = 0.
    pixel_rows = []
    row_results = []
    gt_cache = {}
    with gzip.open(hash_file, 'wt', encoding='utf-8') as hash_log:
        for cid in cids:
            require(set(metrics[cid]) == set(m['classes']), f'Class coverage differs: {cid}')
            for cls in m['classes']:
                samples = [s for s in m['samples'] if s['class_name'] == cls and s['role'] in ['calibration', 'test']]
                expected_keys = {key(s['image']) for s in samples}
                folder = legacy / RUN / 'predictions' / cid / cls
                for suffix in ['.json', '.npz']:
                    require({f.stem for f in folder.glob('*' + suffix)} == expected_keys, f'Prediction file set differs: {cid}/{cls}/{suffix}')
                normals, maxima, scores, labels = [], [], [], []
                pixel_maps, pixel_gt = [], []
                test_metadata = {}
                for s in samples:
                    base = folder / key(s['image'])
                    meta_bytes = base.with_suffix('.json').read_bytes()
                    metadata = json.loads(meta_bytes)
                    for field, expected in dict(configuration=cid, class_name=cls, image=s['image'], role=s['role']).items():
                        require(metadata[field] == expected, f'Prediction identity mismatch: {base}/{field}')
                    require(math.isfinite(metadata['score']), f'Nonfinite image score: {base}')
                    require(not {'gt', 'label', 'anomaly_mask'} & set(metadata['extra']), f'Annotation in scoring metadata: {base}')
                    payload = base.with_suffix('.npz').read_bytes()
                    payload_hash = hashlib.sha256(payload).hexdigest()
                    require(payload_hash == metadata['map_sha256'], f'Prediction hash mismatch: {base}')
                    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                        require('map' in data.files and set(data.files) <= {'map', 'native'}, f'Unexpected NPZ keys: {base}')
                        amap = data['map']
                        require(amap.shape == (448, 448) and amap.dtype == np.float32 and np.isfinite(amap).all(), f'Map shape/dtype/finite failure: {base}')
                        for name in set(data.files) - {'map'}:
                            require(np.isfinite(data[name]).all(), f'Nonfinite NPZ payload: {base}/{name}')
                        maximum = float(amap.max())
                    if s['role'] == 'calibration':
                        require(s['label'] == 0, f'Anomalous calibration image: {s["image"]}')
                        normals.append(metadata['score'])
                        maxima.append(maximum)
                    else:
                        scores.append(metadata['score'])
                        labels.append(s['label'])
                        test_metadata[s['image']] = dict(score=metadata['score'], label=s['label'])
                        frozen = frozen_predictions.pop((cid, s['image']))
                        require(float(frozen['score']) == metadata['score'] and int(frozen['label']) == s['label'],
                                f'Frozen per-image scalar mismatch: {cid}/{s["image"]}')
                        if recompute_pixels:
                            pixel_maps.append(amap)
                            if s['image'] not in gt_cache:
                                if s['mask']:
                                    with Image.open(legacy / 'data/visa_course/raw' / s['mask']) as mask:
                                        gt_cache[s['image']] = np.asarray(mask.convert('L').resize((448, 448), Image.Resampling.NEAREST)) > 0
                                else:
                                    gt_cache[s['image']] = np.zeros((448, 448), dtype=bool)
                            pixel_gt.append(gt_cache[s['image']])
                    hash_log.write(json.dumps(dict(configuration=cid, class_name=cls, sample_id=key(s['image']),
                                                   image=s['image'], role=s['role'], npz_sha256=payload_hash,
                                                   meta_sha256=hashlib.sha256(meta_bytes).hexdigest()), separators=(',', ':')) + '\n')
                    count += 1
                    prediction_bytes += len(payload) + len(meta_bytes)
                independent = independent_image_metrics(labels, scores, normals, maxima)
                row = metrics[cid][cls]
                for field, expected in independent.items():
                    delta = float(np.max(np.abs(np.asarray(row[field]) - expected)))
                    max_error = max(max_error, delta)
                    require(delta < 1e-12, f'Independent metric mismatch: {cid}/{cls}/{field}: {delta}')
                require(row['approximation_status'] == 'BIN_DOUBLING_DELTA_LE_0.001' and
                        max(row['bin_doubling_abs_delta'].values()) <= .001, f'Pixel bin sensitivity unresolved: {cid}/{cls}')
                require(all(-1e-9 <= row[n] <= 1 + 1e-9 for n in NAMES), f'Metric bounds: {cid}/{cls}')
                require(row['regions'] > 0 and row['anomaly_pixels'] > 0 and row['normal_pixels'] > 0, f'Pixel support invalid: {cid}/{cls}')
                if recompute_pixels:
                    lo = min(float(a.min()) for a in pixel_maps)
                    hi = max(float(a.max()) for a in pixel_maps)
                    hist, fine = pixel_class(lo, hi, 65536), pixel_class(lo, hi, 131072)
                    for amap, gt in zip(pixel_maps, pixel_gt):
                        hist.add(amap, gt)
                        fine.add(amap, gt)
                    coarse, finer = hist.result(), fine.result()
                    pixel_names = ['pixel_auroc', 'pixel_ap', 'aupro_005', 'aupro_030']
                    deltas = {name: abs(coarse[name] - finer[name]) for name in pixel_names}
                    require(max(deltas.values()) <= .001, f'Current pixel bin sensitivity unresolved: {cid}/{cls}')
                    for field in pixel_names + ['regions', 'anomaly_pixels', 'normal_pixels', 'histogram_bins', 'score_bin_width']:
                        error = abs(coarse[field] - row[field])
                        pixel_max_error = max(pixel_max_error, error)
                        require(error < 1e-12, f'Current pixel result differs: {cid}/{cls}/{field}: {error}')
                    for field in pixel_names:
                        require(abs(deltas[field] - row['bin_doubling_abs_delta'][field]) < 1e-12, f'Current pixel bin delta differs: {cid}/{cls}/{field}')
                    pixel_rows.append(dict(configuration=cid, class_name=cls, metrics=coarse, bin_doubling_abs_delta=deltas))
                    del pixel_maps, pixel_gt
                    print(json.dumps(dict(stage='pixel_replay', configuration=cid, class_name=cls, checked_rows=len(pixel_rows), elapsed_seconds=time.monotonic() - start)), flush=True)
                raw_metrics = read(legacy / RUN / 'metrics' / cid / f'{cls}.json')
                require(raw_metrics['metrics'] == row and raw_metrics['protocol_sha256'] == protocol_hash and
                        raw_metrics['evaluator_sha256'] == evaluation['evaluator_sha256'] and
                        raw_metrics['metric_kernel_sha256'] == evaluation['metric_kernel_sha256'], f'RUN metric lineage: {cid}/{cls}')
                require(len(raw_metrics['predictions']) == len(test_metadata), f'RUN prediction count: {cid}/{cls}')
                for prediction in raw_metrics['predictions']:
                    source = test_metadata.pop(prediction['image'])
                    require(prediction['score'] == source['score'] and prediction['label'] == source['label'] and
                            prediction['threshold'] == independent['threshold'] and prediction['map_threshold'] == independent['map_threshold'],
                            f'RUN scalar prediction mismatch: {cid}/{cls}/{prediction["image"]}')
                require(not test_metadata, f'RUN missing predictions: {cid}/{cls}')
                row_results.append(dict(configuration=cid, class_name=cls, **independent))
            for name in NAMES:
                require(abs(summary[cid][name] - np.mean([metrics[cid][c][name] for c in m['classes']])) < 1e-12,
                        f'Macro mismatch: {cid}/{name}')
            print(json.dumps(dict(stage='reuse_audit', configuration=cid, checked=count,
                                  elapsed_seconds=time.monotonic() - start)), flush=True)
    require(count == 45240 and len(row_results) == 174 and not frozen_predictions, 'Incomplete prediction/metric audit')
    after = stat_digest(legacy, inv_paths)
    require(before == after, 'Audited inputs changed during audit')
    for path, expected in protected.items():
        require(sha(path) == expected, f'Pinned source/receipt changed during audit: {path}')
    result['prediction_audit'] = dict(prediction_records_and_arrays_verified=count, bytes_read=prediction_bytes,
                                     class_configurations=len(row_results), image_metric_max_abs_error=max_error,
                                     no_gpu_import_or_inference=True, unchanged_during_audit=True,
                                     hashes_path=str(hash_file), hashes_sha256=sha(hash_file))
    save(out / 'independent_image_metrics.json', row_results)
    if recompute_pixels:
        require(len(pixel_rows) == 174, 'Incomplete full-test pixel replay')
        save(out / 'pixel_metric_replay.json', pixel_rows)
    result['artifacts'] = {name: dict(path=str(OLD / filename), sha256=sha(ROOT / OLD / filename))
                           for name, filename in [('metrics_by_class', 'metrics_by_class.json'), ('summary', 'summary.json'),
                                                  ('evaluation_receipt', 'evaluation_receipt.json'),
                                                  ('verification_receipt', 'verification_receipt.json'),
                                                  ('pixel_oracle_validation', 'pixel_oracle_validation.json')]}
    result['pixel_metrics_recomputed'] = recompute_pixels
    result['pixel_lineage'] = dict(pixel_metrics_recomputed=recompute_pixels, historical_receipts_and_kernel_verified=True,
                                  current_test_histogram_rows_recomputed=len(pixel_rows), pixel_metric_max_abs_error=pixel_max_error if recompute_pixels else None,
                                  historical_oracle_subsets=42, historical_oracle_max_abs_error=oracle['max_abs_error'],
                                  note=('Current full-test pixel histogram metrics and bin-doubling checks were recomputed with the Git-pinned historical metric kernel. The existing 42-subset exact-oracle qualification is inherited, not rerun. Historical per-file byte continuity is UNKNOWN if stat inventory differs; present numerical equivalence is checked. No new model inference.' if recompute_pixels else 'Existing full-test histogram metrics + bin-doubling checks and 42 fixed exact-oracle subsets are historical lineage only. This run checks current byte/identity/finite + independent image metrics/thresholds, not new pixel evaluation or backbone inference.'))
    reusable = historical_stat_equal or recompute_pixels
    result['image_reusable_configurations'] = cids
    result['image_reusable_classes'] = list(m['classes'])
    result['image_verification_status'] = 'VERIFIED'
    result['reusable_configurations'] = cids if reusable else []
    result['reusable_classes'] = list(m['classes']) if reusable else []
    result['reuse_boundary'] = ['Only exact P1/P2 scientific configuration and old-six sample roles/references/hashes.',
                                'No P3 50-normal threshold reuse; no claim that exposed test samples are independent confirmation.',
                                'Legacy timing remains historical A6000 measurements, not fresh latency measurements.',
                                'No map-based readout change, new threshold selection or hyperparameter selection from test labels.']
    result['status'] = 'PASS' if reusable else 'CURRENT_BYTES_AND_IMAGE_VERIFIED_PIXEL_REUSE_BLOCKED'
    result['verification_status'] = 'VERIFIED' if reusable else 'BLOCKED'
    result['pixel_lineage']['verification_status'] = result['verification_status']
    if not reusable:
        result['blocker'] = ('Historical full-audit stat inventory differs. Current maps match their current metadata, but there is no independently frozen per-map hash list for all configurations. Preserve old pixel metrics as historical only; run a fresh CPU pixel evaluation into new outputs before verified twelve-class aggregation.')
    result['stage'] = 'complete'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--recompute-pixels', action='store_true', help='CPU replay all old-six test histogram metrics to certify numerical reuse despite changed historical stat inventory')
    args = parser.parse_args()
    legacy, out = args.legacy_root.resolve(), args.out.resolve()
    require(legacy.exists(), 'Legacy repository does not exist')
    require(not out.is_relative_to(legacy), 'Output must not be inside the protected legacy repository')
    require(not out.exists(), 'Output directory already exists; choose a fresh audit directory')
    out.mkdir(parents=True)
    start = time.monotonic()
    result = dict(schema='visa12-legacy-reuse-audit-v1', evidence_id='V12-REUSE-001',
                  evidence_type='OUR_EXPERIMENT', verification_status='BLOCKED', status='RUNNING',
                  started_utc=datetime.now(timezone.utc).isoformat(), legacy_root=str(legacy),
                  auditor_sha256=sha(Path(__file__)), output_root=str(out),
                  invocation=['--legacy-root', str(legacy), '--out', str(out)] + (['--recompute-pixels'] if args.recompute_pixels else []),
                  cpu_only=True, pixel_metrics_recomputed=False)
    save(out / 'reuse_receipt.json', result)
    try:
        audit(legacy, out, result, args.recompute_pixels)
    except Exception as exc:
        result['status'] = 'FAILED'
        result['verification_status'] = 'BLOCKED'
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        result['elapsed_seconds'] = time.monotonic() - start
        save(out / 'reuse_receipt.json', result)
    if result['verification_status'] != 'VERIFIED':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
