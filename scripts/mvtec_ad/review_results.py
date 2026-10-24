"""Independent CPU result audit of the frozen classic MVTec AD baseline.

No model/evaluator import or forward. All 58,725 existing prediction files are
hashed and decoded once, in bounded memory. Image metrics use independent tied
rank formulas. A fixed 21 x 8-image pixel oracle compares exact ranking/PRO with
the frozen histogram kernel using each FULL class/configuration's score range.
This qualifies selected numerical subsets, not full-dataset exact pixel metrics.

Formula provenance (copied/adapted, never execute these legacy entrypoints):
scripts/visa12/reuse_audit.py::independent_image_metrics, SHA256
6c32ccc0e55fbc696f06e37fb07bfca7d778a748b1844dafa60b3ad710605f7f;
scripts/diagnostics/analyze_ad_upsampling.py::pixel_curve, SHA256
d552b5ad1568ec7f56c2a8c0895922a679c2eaa625677520d09c37ed5eb9f5bb.
Normal budget is explicitly adapted from 100/rank96 to 20/rank20 (maximum).
Only the PixelHistogram comparison imports the frozen metric module under audit.
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path, PurePosixPath
import platform
import sys
import time
import zipfile

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION
from scipy.ndimage import label


CLASSES = ('bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather',
           'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper')
PIXEL_IDS = ['template_common448', 'template_noalign_common448', 'ae_common448',
             'ad_common448_k4_s17', 'ad_native_ad448_k4_s17', 'ac_common448', 'ac_native_ac518']
CONFIGS = PIXEL_IDS[:3] + PIXEL_IDS[-2:] + [
    'ad_%s_k%d_s%d' % (track, k, seed) for track in ('common448', 'native_ad448')
    for k in (1, 2, 4, 8) for seed in (17, 29, 43)]
PLAN = {
    'full_image_groups': 435, 'full_prediction_records': 58725,
    'pixel_classes': ['bottle', 'carpet', 'toothbrush'], 'pixel_configurations': PIXEL_IDS,
    'pixel_test_selection': 'For each fixed class, first4 normal and first4 anomalous official test paths in ascending lexical order; no model-score selection.',
    'pixel_subset_groups': 21, 'pixel_images_per_group': 8,
    'selection_freeze': 'Before first MVTec model execution; labels used only to balance numerical metric oracle, never select model settings.',
}
METRICS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_005', 'aupro_030', 'fpr', 'recall')
PIXEL_METRICS = ('pixel_auroc', 'pixel_ap', 'aupro_005', 'aupro_030')
IMAGE_TOLERANCE = 1e-12
PIXEL_TOLERANCE = .001
MAX_PREDICTION_BYTES = 64 * 1024 ** 2
RUN_REL = 'runs/course_p1p2_mvtec_ad_v1'
OUT_REL = 'research/outputs/course_p1p2_mvtec_ad_v1'
DATA_REL = 'data/mvtec_ad/raw'
PROTOCOL_REL = 'research/course/mvtec_ad_baselines/protocol.json'
MANIFEST_REL = 'research/course/mvtec_ad_v1/manifest.json'
DATA_PROTOCOL_REL = 'research/course/mvtec_ad_v1/protocol.json'
DATA_REVIEW_REL = 'research/course/mvtec_ad_v1/review_receipt.json'
KERNEL_SHA = 'df29bf41201763d13f33488f5e8682554206cf449a8e1ad04d1b45238980e5bd'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def read(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: ' + x)))


def json_new(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')


def relative(root, value):
    require(isinstance(value, str) and '\\' not in value and '\x00' not in value,
            'Invalid relative path')
    p = PurePosixPath(value)
    require(not p.is_absolute() and '..' not in p.parts and p.parts and p.as_posix() == value,
            'Unsafe/noncanonical relative path: ' + value)
    return root / value


def key(image):
    return sha_bytes(image.encode())[:20]


def config_fields(cid):
    require(cid in CONFIGS, 'Unknown configuration')
    if cid.startswith('ad_'):
        base, k, seed = cid.rsplit('_', 2)
        return dict(method='ad', track=base[3:], shot=k[1:], seed=seed[1:])
    method = 'template_noalign' if cid.startswith('template_noalign_') else cid.split('_')[0]
    track = cid[len(method)+1:]
    return dict(method=method, track=track, shot='4' if method.startswith('template') else '0',
                seed='17' if method.startswith('template') or method == 'ae' else '')


def close(actual, expected, context):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), 'Nonfinite/shape: ' + context)
    delta = float(np.max(np.abs(a - b))) if a.size else 0.
    require(delta <= IMAGE_TOLERANCE, 'Numeric mismatch: %s (%.17g)' % (context, delta))
    return delta


def independent_image_metrics(labels, scores, normals, maxima):
    """Tie-grouped ROC/AP; explicit normal maximum and strict alarms."""
    y, s = np.asarray(labels, dtype=bool), np.asarray(scores, dtype=float)
    require(s.ndim == y.ndim == 1 and len(s) == len(y) and len(s) > 0, 'Image vector shape mismatch')
    require(len(normals) == len(maxima) == 20 and np.isfinite(normals).all()
            and np.isfinite(maxima).all() and np.isfinite(s).all(), 'Exactly 20 finite calibration values required')
    nn, na = int((~y).sum()), int(y.sum())
    require(nn and na, 'Both test labels required')
    threshold, map_threshold = float(max(normals)), float(max(maxima))
    order = np.argsort(-s, kind='stable')
    ss, yy = s[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]
    tp = np.cumsum(yy)[ends].astype(float)
    fp = ends + 1 - tp
    tpr = np.r_[0., tp / na]
    roc = float(np.sum(np.diff(np.r_[0., fp / nn]) * (tpr[:-1] + tpr[1:]) / 2))
    ap = float(np.sum(np.diff(np.r_[0., tp]) / na * tp / (tp + fp)))
    decisions = s > threshold
    fpos, tpos = int(decisions[~y].sum()), int(decisions[y].sum())
    p, z = fpos / nn, 1.959963984540054
    den = 1 + z * z / nn
    center = (p + z * z / (2 * nn)) / den
    radius = z * math.sqrt(p * (1 - p) / nn + z * z / (4 * nn * nn)) / den
    return dict(image_auroc=roc, image_ap=ap, threshold=threshold, map_threshold=map_threshold,
                fpr=p, recall=tpos / na, fpr_wilson95=[max(0., center-radius), min(1., center+radius)],
                normal_images=nn, anomaly_images=na, false_positive_images=fpos,
                true_positive_images=tpos, false_negative_images=na-tpos,
                calibration_normals=20, target_calibration_alpha=.05)


def exact_pixel_curve(maps, gts):
    """Independent exact tied-score ROC/AP/equal-8-connected-region PRO."""
    require(maps and len(maps) == len(gts), 'Pixel input lengths differ')
    masses, regions = [], 0
    for a, gt in zip(maps, gts):
        require(a.shape == gt.shape and np.isfinite(a).all(), 'Invalid pixel oracle input')
        cc, n = label(gt, np.ones((3, 3), dtype=bool))
        mass = np.zeros(gt.shape, dtype=np.float64)
        for i in range(1, n + 1):
            region = cc == i
            mass[region] = 1. / int(region.sum())
        masses.append(mass.reshape(-1))
        regions += n
    scores = np.concatenate([a.reshape(-1) for a in maps])
    ys = np.concatenate([g.reshape(-1) for g in gts]).astype(bool)
    npos, nneg = int(ys.sum()), int((~ys).sum())
    require(npos and nneg and regions, 'Oracle subset lacks positive/negative pixel support; do not replace selected images')
    mass = np.concatenate(masses)
    order = np.argsort(-scores, kind='stable')
    s, y = scores[order], ys[order]
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    tp = np.cumsum(y, dtype=np.int64)[ends]
    fp = ends + 1 - tp
    pro = np.r_[0., np.cumsum(mass[order], dtype=np.float64)[ends] / regions]
    fpr, tpr = np.r_[0., fp / nneg], np.r_[0., tp / npos]
    def area(limit):
        x0, x1, y0, y1 = fpr[:-1], fpr[1:], pro[:-1], pro[1:]
        keep = (x1 > x0) & (x0 < limit)
        stop = np.minimum(x1[keep], limit)
        end = y0[keep] + (y1[keep]-y0[keep]) * (stop-x0[keep]) / (x1[keep]-x0[keep])
        return float(np.sum((stop-x0[keep]) * (y0[keep]+end) * .5) / limit)
    return dict(pixel_auroc=float(np.sum(np.diff(fpr)*(tpr[:-1]+tpr[1:])*.5)),
                pixel_ap=float(np.sum(np.diff(np.r_[0, tp])/npos * tp/(tp+fp))),
                aupro_005=area(.05), aupro_030=area(.30), regions=regions,
                positive_pixels=npos, normal_pixels=nneg)


def fixed_pixel_samples(samples, cls):
    tests = sorted((s for s in samples if s['class_name'] == cls and s['role'] == 'test'), key=lambda s: s['image'])
    chosen = [s for s in tests if s['label'] == 0][:4] + [s for s in tests if s['label'] == 1][:4]
    require(len(chosen) == 8 and sum(s['label'] for s in chosen) == 4, 'Fixed pixel subset unavailable: ' + cls)
    return chosen


def prediction_array(path, expected_sha, cid):
    require(not path.is_symlink() and 0 < path.stat().st_size <= MAX_PREDICTION_BYTES, 'Invalid prediction file: ' + str(path))
    payload = path.read_bytes()
    require(sha_bytes(payload) == expected_sha, 'Prediction hash mismatch: ' + str(path))
    expected_keys = {'map', 'native'} if cid.startswith(('ad_', 'ac_')) else {'map'}
    # Check declared NPY shapes BEFORE NumPy allocates an array, even for a
    # corrupt header or unusually compressible archive.
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = archive.infolist()
        require({x.filename for x in members} == {k+'.npy' for k in expected_keys}
                and len(members) == len(expected_keys), 'Unexpected NPZ members')
        require(sum(x.file_size for x in members) <= MAX_PREDICTION_BYTES, 'Expanded prediction exceeds memory budget')
        for member in members:
            with archive.open(member) as source:
                version = np.lib.format.read_magic(source)
                require(version in ((1, 0), (2, 0)), 'Unsupported NPY header version')
                reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _, dtype = reader(source)
                require(dtype == np.float32 and len(shape) == 2 and all(0 < n <= 16384 for n in shape), 'Invalid declared array dtype/shape')
                require(member.filename != 'map.npy' or shape == (448, 448), 'Invalid declared map shape')
                require(source.tell() + math.prod(shape)*dtype.itemsize == member.file_size,
                        'Declared array size differs from payload')
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        require(set(z.files) == expected_keys and len(z.files) == len(expected_keys), 'Unexpected NPZ members: ' + str(path))
        array = z['map']
        require(array.shape == (448, 448) and array.dtype == np.float32 and np.isfinite(array).all(), 'Invalid map array: ' + str(path))
        if 'native' in z:
            native = z['native']
            require(native.ndim == 2 and native.size and native.dtype == np.float32 and np.isfinite(native).all(), 'Invalid native array')
        return array, len(payload)


def expected_layout(manifest):
    require(set(manifest['classes']) == set(CLASSES) and manifest.get('fixture_only') is False
            and manifest['audit_status'] in ('PASS', 'VERIFIED'), 'Formal 15-class manifest required')
    samples = manifest['samples']
    require(len(samples) == len({s['image'] for s in samples}) == 5354, 'Manifest sample count/uniqueness mismatch')
    queries = [s for s in samples if s['role'] in ('calibration', 'test')]
    require(sum(s['role'] == 'calibration' for s in queries) == 300
            and sum(s['role'] == 'test' for s in queries) == 1725, 'Query role counts differ')
    expected = {}
    for cls in CLASSES:
        cal = [s for s in samples if s['class_name'] == cls and s['role'] == 'calibration']
        require(len(cal) == 20 and all(s['label'] == 0 and s['mask'] is None for s in cal), 'Invalid calibration: ' + cls)
        for s in (s for s in queries if s['class_name'] == cls):
            require(type(s['label']) is int and s['label'] in (0, 1), 'Invalid label')
            require(s['sample_id'] == key(s['image']), 'Sample ID mismatch')
            for cid in CONFIGS:
                path = 'predictions/%s/%s/%s.json' % (cid, cls, key(s['image']))
                require(path not in expected, 'Prediction key collision')
                expected[path] = (cid, s)
    require(len(expected) == 58725, 'Prediction matrix differs from frozen count')
    return expected


def authenticate(root):
    """Bind actual files; no GPU import and no test RGB decode."""
    run, out = root / RUN_REL, root / OUT_REL
    p, m = read(root / PROTOCOL_REL), read(root / MANIFEST_REL)
    require(p['result_audit_plan'] == PLAN, 'Frozen result audit plan changed')
    require(p['shots'] == [1, 2, 4, 8] and p['seeds'] == [17, 29, 43]
            and p['target_fpr'] == .05 and p['expected_class_configurations'] == 435
            and p['expected_prediction_records'] == 58725, 'Baseline matrix/budget changed')
    ph, mh = sha(root / PROTOCOL_REL), sha(root / MANIFEST_REL)
    require(p['accepted_data_manifest'] == MANIFEST_REL and p['accepted_data_manifest_sha256'] == mh,
            'Manifest binding mismatch')
    require(p['data_protocol_sha256'] == m['protocol_sha256'] == sha(root / DATA_PROTOCOL_REL), 'Data protocol binding mismatch')
    require(p['accepted_review'] == DATA_REVIEW_REL and p['accepted_review_sha256'] == sha(root / DATA_REVIEW_REL), 'Data review binding mismatch')
    review = read(root / DATA_REVIEW_REL)
    require(review['verification_status'] == 'VERIFIED' and review['manifest_sha256'] == mh, 'Data review not verified')
    ident = read(run / 'run_identity.json')
    require(digest({k: v for k, v in ident.items() if k != 'identity_sha256'}) == ident['identity_sha256'], 'Run identity digest mismatch')
    pins = read(root / p['source_pins'])
    for path, expected in ident['input_code_weight_sha256'].items():
        if path.startswith('official_source_tree/'):
            repo = path.split('/', 1)[1]
            hashes = {rel: sha(relative(root / 'third_party' / repo, rel)) for rel in pins[repo]['files']}
            require(hashes == pins[repo]['files'] and digest(hashes) == expected, 'Official source changed: ' + repo)
        else:
            require(sha(relative(root, path)) == expected, 'Run source/input/weight changed: ' + path)
    required = {PROTOCOL_REL, MANIFEST_REL, DATA_PROTOCOL_REL, DATA_REVIEW_REL,
                'scripts/mvtec_ad/prepare_dataset.py', 'scripts/mvtec_ad/run_baselines.py',
                'scripts/mvtec_ad/evaluate.py', 'scripts/mvtec_ad/run_pipeline.py',
                'research/course/mvtec_ad_baselines/common.py', 'research/course/mvtec_ad_baselines/models.py',
                'research/course/metrics.py', p['source_pins']} | set(p['weights']) | {'official_source_tree/' + repo for repo in pins}
    require(required <= set(ident['input_code_weight_sha256']), 'Run identity omitted required source/assets')
    require(all(ident['input_code_weight_sha256'][k] == v for k, v in p['weights'].items()), 'Weight binding mismatch')
    freeze, evaluation, execution = (read(run / 'score_freeze.json'), read(out / 'evaluation_receipt.json'), read(out / 'execution_receipt.json'))
    identity_sha = sha(run / 'run_identity.json')
    require(execution['status'] == 'BASELINE_MATRIX_EVALUATED' and execution['verification_status'] == 'VERIFIED'
            and execution['evaluation_receipt_sha256'] == sha(out / 'evaluation_receipt.json'), 'Pipeline not complete or evaluation changed')
    for name, receipt in (('execution', execution), ('evaluation', evaluation), ('score freeze', freeze)):
        require(receipt['protocol_sha256'] == ph and receipt['manifest_sha256'] == mh, name + ' input identity mismatch')
    require(freeze['status'] == 'ALL_SCORES_EXPORTED' and freeze['identity_sha256'] == ident['identity_sha256'], 'Score freeze incomplete')
    expected_counts = dict(class_configurations=435, prediction_records=58725,
                           query_images=2025, calibration_images=300, test_images=1725)
    require(freeze['expected_counts'] == execution['expected_counts'] == expected_counts, 'Frozen count declarations differ')
    require(evaluation['status'] == 'FIFTEEN_CLASSES_EVALUATED' and evaluation['run_identity_sha256'] == identity_sha
            and evaluation['evaluated_class_configurations'] == 435 and evaluation['complete_macro_configurations'] == 29,
            'Evaluation matrix incomplete')
    require(not evaluation['binning_review_required'], 'Production histogram precision requires review; do not suppress failed groups')
    expected = expected_layout(m)
    require(set(freeze['metadata_sha256']) == set(expected), 'Frozen prediction identity set differs')
    actual_files = set()
    for path in (run / 'predictions').rglob('*'):
        require(not path.is_symlink(), 'Prediction symlink forbidden')
        if path.is_file(): actual_files.add(path.relative_to(run).as_posix())
    require(actual_files == set(expected) | {x[:-5] + '.npz' for x in expected}, 'Actual prediction set is not exact/complete')
    for rel, expected_sha in evaluation['output_sha256'].items():
        require(sha(relative(out, rel)) == expected_sha, 'Aggregate output hash mismatch: ' + rel)
    for rel, expected_sha in evaluation['metric_row_sha256'].items():
        require(sha(relative(root, rel)) == expected_sha, 'Metric row hash mismatch: ' + rel)
    required_rows = {OUT_REL + '/metrics/%s/%s.json' % (cid, cls) for cid in CONFIGS for cls in CLASSES}
    require(set(evaluation['metric_row_sha256']) == required_rows, 'Metric-row identity set differs')
    for rel, expected_sha in evaluation['source_sha256'].items():
        require(sha(relative(root, rel)) == expected_sha, 'Evaluator source changed: ' + rel)
    require(sha(root / 'research/course/metrics.py') == KERNEL_SHA, 'Frozen histogram kernel changed')
    # GT byte identities are checked globally; only the fixed subsets are decoded.
    gt_hashes = {}
    for sample in m['samples']:
        if sample['mask']:
            path = relative(root / DATA_REL, sample['mask'])
            gt_hashes[sample['mask']] = sha(path)
            require(gt_hashes[sample['mask']] == sample['mask_audit']['sha256'], 'GT mask bytes changed')
    require(len(gt_hashes) == 1258, 'GT identity count differs')
    return p, m, ident, freeze, evaluation, gt_hashes


def verified_group(root, cid, cls, samples, ident, freeze, evaluation, metric):
    """One group: read each map once; return small summaries plus selected maps."""
    run, out = root / RUN_REL, root / OUT_REL
    cal = sorted((s for s in samples if s['class_name'] == cls and s['role'] == 'calibration'), key=lambda s: s['image'])
    test = sorted((s for s in samples if s['class_name'] == cls and s['role'] == 'test'), key=lambda s: s['image'])
    selected = fixed_pixel_samples(samples, cls) if cls in PLAN['pixel_classes'] and cid in PIXEL_IDS else []
    selected_ids = {s['image'] for s in selected}
    compact = read(out / 'metrics' / cid / (cls + '.json'))
    detail_path = run / 'metrics' / cid / (cls + '.json')
    require(compact['detail_path'] == detail_path.relative_to(root).as_posix()
            and sha(detail_path) == compact['detail_sha256'], 'Metric detail binding mismatch')
    detail = read(detail_path)
    require(compact['metrics'] == detail['metrics'] == metric, 'Metrics differ between exports')
    require(digest(detail['inputs']) == compact['input_signature_sha256'] == detail['input_signature_sha256'], 'Metric input signature differs')
    require(compact['source_sha256'] == evaluation['source_sha256'] == detail['source_sha256'], 'Metric source binding mismatch')
    for row in (compact, detail):
        require(row['configuration'] == cid and row['class_name'] == cls and row['status'] == 'EVALUATED'
                and row['protocol_sha256'] == freeze['protocol_sha256'] and row['manifest_sha256'] == freeze['manifest_sha256']
                and row['run_identity_sha256'] == sha(run / 'run_identity.json'), 'Metric group identity differs')
    require(detail['inputs']['configuration'] == cid
            and detail['inputs']['protocol_sha256'] == freeze['protocol_sha256']
            and detail['inputs']['manifest_sha256'] == freeze['manifest_sha256']
            and detail['inputs']['source_sha256'] == evaluation['source_sha256']
            and detail['inputs']['run_identity_sha256'] == sha(run / 'run_identity.json')
            and detail['inputs']['metric_environment'] == detail['metric_environment'] == compact['metric_environment'],
            'Metric input-signature lineage differs')
    inputs = detail['inputs']['inputs']
    require([r['image'] for r in inputs] == [s['image'] for s in cal + test], 'Detailed input identities/order differ')
    normals, maxima, scores, meta_rows, chosen_maps = [], [], [], {}, {}
    lo, hi, byte_count = float('inf'), -float('inf'), 0
    for sample, source in zip(cal + test, inputs):
        rel = 'predictions/%s/%s/%s.json' % (cid, cls, key(sample['image']))
        path = run / rel
        meta_sha = sha(path)
        require(meta_sha == freeze['metadata_sha256'][rel] == source['meta_sha256'], 'Prediction metadata differs from frozen exports')
        meta = read(path)
        for name, value in {'configuration': cid, 'class_name': cls, 'image': sample['image'], 'role': sample['role'],
                            'protocol_sha256': freeze['protocol_sha256'], 'manifest_sha256': freeze['manifest_sha256'],
                            'identity_sha256': ident['identity_sha256']}.items():
            require(meta.get(name) == value, 'Prediction identity mismatch: ' + name)
        require(source['role'] == sample['role'] and source['label'] == sample['label'] and source['mask'] == sample['mask']
                and source['mask_sha256'] == (sample.get('mask_audit') or {}).get('sha256')
                and source['map_sha256'] == meta['map_sha256'], 'Metric source declaration differs')
        array, size = prediction_array(path.with_suffix('.npz'), meta['map_sha256'], cid)
        byte_count += size
        require(np.isfinite(meta['score']), 'Nonfinite score')
        if sample['role'] == 'calibration':
            normals.append(meta['score']); maxima.append(float(array.max()))
        else:
            scores.append(meta['score']); lo = min(lo, float(array.min())); hi = max(hi, float(array.max()))
        meta_rows[sample['image']] = meta
        if sample['image'] in selected_ids: chosen_maps[sample['image']] = array
    recomputed = independent_image_metrics([s['label'] for s in test], scores, normals, maxima)
    max_error = max(close(metric[name], value, cid + '/' + cls + '/' + name) for name, value in recomputed.items())
    require(metric['threshold'] == max(normals) and metric['map_threshold'] == max(maxima), 'Threshold is not exact normal maximum')
    require(metric['metric_resolution'] == [448, 448] and metric['histogram_bins'] in (65536, 131072), 'Unexpected pixel geometry/bins')
    for name in PIXEL_METRICS:
        require(np.isfinite(metric[name]) and 0 <= metric[name] <= 1 + 1e-9, 'Invalid pixel metric')
    close(metric['score_bin_width'], (hi-lo)/(metric['histogram_bins']-1), 'Full group histogram range')
    predicted_rows = detail['predictions']
    require(len(predicted_rows) == len(test) and {r['image'] for r in predicted_rows} == {s['image'] for s in test}, 'Detailed test predictions incomplete')
    by_image = {r['image']: r for r in predicted_rows}
    errors = []
    for sample in test:
        score = meta_rows[sample['image']]['score']; prediction = int(score > recomputed['threshold'])
        result = ('TP' if prediction else 'FN') if sample['label'] else ('FP' if prediction else 'TN')
        expected = dict(configuration=cid, class_name=cls, image=sample['image'], label=sample['label'],
                        score=score, threshold=recomputed['threshold'], map_threshold=recomputed['map_threshold'],
                        prediction=prediction, result=result, mask=sample['mask'])
        require(all(by_image[sample['image']].get(k) == v for k, v in expected.items()), 'Detailed FP/FN decision mismatch')
        if result in ('FP', 'FN'): errors.append(dict(expected, review_status='NOT_VISUALLY_REVIEWED'))
    row = dict(configuration=cid, class_name=cls, **recomputed,
               true_negative_images=recomputed['normal_images']-recomputed['false_positive_images'],
               calibration_ties_at_threshold=sum(v == recomputed['threshold'] for v in normals),
               test_ties_at_threshold=sum(v == recomputed['threshold'] for v in scores))
    return row, errors, selected, chosen_maps, (lo, hi), byte_count, max_error


def pixel_check(root, cid, cls, selected, maps_by_image, score_range, histogram_class):
    maps, gts = [], []
    for sample in selected:
        maps.append(maps_by_image[sample['image']])
        if sample['mask'] is None:
            gts.append(np.zeros((448, 448), dtype=bool))
        else:
            path = relative(root / DATA_REL, sample['mask'])
            require(sha(path) == sample['mask_audit']['sha256'], 'Selected mask changed before decode')
            with Image.open(path) as image:
                raw = np.asarray(image.convert('L'))
                require(np.isin(raw, [0, 255]).all() and raw.any(), 'Selected mask not nonempty binary')
                gt = np.asarray(image.convert('L').resize((448, 448), Image.Resampling.NEAREST)) > 0
            require(gt.any(), 'Fixed selected anomaly vanished at 448; do not replace its identity')
            gts.append(gt)
    exact = exact_pixel_curve(maps, gts)
    comparisons = []
    for bins in (65536, 131072):
        hist = histogram_class(*score_range, bins)
        for a, gt in zip(maps, gts): hist.add(a, gt)
        approx = hist.result()
        delta = {name: abs(exact[name] - approx[name]) for name in PIXEL_METRICS}
        comparisons.append(dict(bins=bins, metrics={k: approx[k] for k in PIXEL_METRICS}, abs_delta=delta))
    passed = all(v <= PIXEL_TOLERANCE for result in comparisons for v in result['abs_delta'].values())
    return dict(configuration=cid, class_name=cls, status='PASS' if passed else 'FAIL_REVIEW_PRECISION',
                images=[s['image'] for s in selected], pixels=sum(a.size for a in maps),
                full_class_score_range=list(score_range), exact=exact, histograms=comparisons,
                tolerance=PIXEL_TOLERANCE)


def verify_aggregates(root, metrics):
    out = root / OUT_REL
    summary = read(out / 'summary.json')
    require(set(summary) == {'mvtec_ad15'} and set(summary['mvtec_ad15']) == set(CONFIGS), 'Summary identities differ')
    error = 0.
    for cid in CONFIGS:
        for name in METRICS:
            error = max(error, close(summary['mvtec_ad15'][cid][name],
                                    sum(metrics[cid][c][name] for c in CLASSES)/15, 'Equal-class macro'))
    def rows(name):
        with (out / 'tables' / name).open(newline='') as handle: return list(csv.DictReader(handle))
    per_class = rows('per_class_all_configurations.csv')
    require(len(per_class) == 435 and {(r['configuration'], r['class_name']) for r in per_class}
            == {(cid, cls) for cid in CONFIGS for cls in CLASSES}, 'Per-class CSV identities differ')
    for row in per_class:
        v = metrics[row['configuration']][row['class_name']]
        require(all(row.get(k) == value for k, value in config_fields(row['configuration']).items()), 'Per-class CSV configuration fields differ')
        for name in METRICS: error = max(error, close(float(row[name]), v[name], 'Per-class CSV metric'))
        for column, name in [('image_threshold', 'threshold'), ('map_threshold', 'map_threshold'),
                             ('normal_images', 'normal_images'), ('anomaly_images', 'anomaly_images'), ('calibration_normals', 'calibration_normals')]:
            error = max(error, close(float(row[column]), v[name], 'Per-class CSV count/threshold'))
    macro, seeds = rows('macro_mean_std.csv'), rows('ad_per_class_mean_std.csv')
    require(len(macro) == 13 and len(seeds) == 120, 'Mean/std table counts differ')
    expected_ad = {(track, str(k)) for track in ('common448', 'native_ad448') for k in (1, 2, 4, 8)}
    require({(r['track'], r['shot']) for r in macro if r['method'] == 'ad'} == expected_ad, 'Macro AD identities differ')
    require({(r['class_name'], r['track'], r['shot']) for r in seeds}
            == {(c, t, k) for c in CLASSES for t, k in expected_ad}, 'Per-class seed identities differ')
    non_ad = [r for r in macro if r['method'] != 'ad']
    require({r['method'] + '_' + r['track'] for r in non_ad} == set(CONFIGS[:5]), 'Macro non-AD identities differ')
    for row in macro + seeds:
        require(row['cohort'] == 'mvtec_ad15', 'Unexpected aggregation cohort')
        is_ad = row['method'] == 'ad'
        require(int(row['reference_seed_runs']) == (3 if is_ad else 1), 'Wrong seed count')
        cids = ['ad_%s_k%s_s%d' % (row['track'], row['shot'], s) for s in (17, 29, 43)] if is_ad else [row['method'] + '_' + row['track']]
        require(row['shot'] == config_fields(cids[0])['shot'], 'Macro shot declaration differs')
        if 'class_name' in row: require(is_ad, 'Non-AD row in per-class seed table')
        for name in METRICS:
            values = [metrics[cid][row['class_name']][name] if 'class_name' in row else
                      sum(metrics[cid][c][name] for c in CLASSES)/15 for cid in cids]
            mean = sum(values)/len(values)
            error = max(error, close(float(row[name+'_mean']), mean, 'Seed mean'))
            if is_ad:
                std = math.sqrt(sum((v-mean)**2 for v in values)/2)
                error = max(error, close(float(row[name+'_std']), std, 'Seed sample std ddof1'))
            else: require(row[name+'_std'] == '', 'Single-run std must be absent')
    return error


def audit(root, destination):
    root, destination = Path(root).resolve(), Path(destination).absolute()
    require(not destination.is_symlink(), 'Audit destination is a symlink')
    destination = destination.parent.resolve() / destination.name
    require(destination != root and destination not in root.parents
            and all(destination != p.resolve() and p.resolve() not in destination.parents for p in
                    (root / RUN_REL, root / DATA_REL, root / OUT_REL / 'metrics', root / 'research/course')),
            'Audit output must be separate from input runs/data')
    destination.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    receipt = dict(schema='mvtec-ad-independent-result-audit-v1', status='FAILED',
                   source_sha256=sha(Path(__file__)), root=str(root), plan=PLAN,
                   runtime=dict(python=platform.python_version(), numpy=np.__version__, pillow=PILLOW_VERSION),
                   model_forwards=0, raw_rgb_images_decoded=0, human_review=False,
                   image_metric_tolerance=IMAGE_TOLERANCE, pixel_tolerance=PIXEL_TOLERANCE)
    stage = 'authenticate'
    try:
        p, m, ident, freeze, evaluation, gt_hashes = authenticate(root)
        input_paths = [PROTOCOL_REL, MANIFEST_REL, DATA_PROTOCOL_REL, DATA_REVIEW_REL,
                       RUN_REL+'/run_identity.json', RUN_REL+'/score_freeze.json',
                       OUT_REL+'/evaluation_receipt.json', OUT_REL+'/execution_receipt.json']
        pins = {rel: sha(root / rel) for rel in input_paths}
        metric = read(root / OUT_REL / 'metrics_by_class.json')
        require(set(metric) == set(CONFIGS) and all(set(v) == set(CLASSES) for v in metric.values()), 'Metric matrix identities differ')
        spec = importlib.util.spec_from_file_location('audited_frozen_histogram', root / 'research/course/metrics.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        pixel_rows, groups, count, byte_count, maximum = [], 0, 0, 0, 0.
        independent = {cid: {} for cid in CONFIGS}
        with (destination / 'image_metrics.csv').open('x', newline='') as image_file, (destination / 'fp_fn_index.csv').open('x', newline='') as error_file:
            image_writer = None
            error_fields = ['configuration', 'class_name', 'image', 'label', 'score', 'threshold', 'map_threshold', 'prediction', 'result', 'mask', 'review_status']
            error_writer = csv.DictWriter(error_file, fieldnames=error_fields); error_writer.writeheader()
            error_count, unique_errors = 0, set()
            for cid in CONFIGS:
                for cls in CLASSES:
                    stage = cid + '/' + cls
                    row, errors, selected, maps, score_range, size, delta = verified_group(root, cid, cls, m['samples'], ident, freeze, evaluation, metric[cid][cls])
                    if image_writer is None:
                        image_writer = csv.DictWriter(image_file, fieldnames=list(row)); image_writer.writeheader()
                    row['fpr_wilson95'] = json.dumps(row['fpr_wilson95']); image_writer.writerow(row)
                    error_writer.writerows(errors)
                    error_count += len(errors); unique_errors.update(r['image'] for r in errors)
                    independent[cid][cls] = dict(metric[cid][cls], **{k: row[k] for k in ('image_auroc', 'image_ap', 'fpr', 'recall')})
                    if selected: pixel_rows.append(pixel_check(root, cid, cls, selected, maps, score_range, module.PixelHistogram))
                    groups += 1; count += 20 + row['normal_images'] + row['anomaly_images']; byte_count += size; maximum = max(maximum, delta)
                print(json.dumps(dict(stage='groups', groups=groups, prediction_files=count)), flush=True)
        require(groups == 435 and count == 58725, 'Audited matrix incomplete')
        require(len(pixel_rows) == 21 and all(len(r['images']) == 8 for r in pixel_rows), 'Pixel subset matrix incomplete')
        json_new(destination / 'pixel_oracle.json', dict(plan=PLAN, checks=pixel_rows,
                 scope='Exact subset metrics versus histogram at full-class score bounds; not full-dataset exact pixel evaluation'))
        require(all(r['status'] == 'PASS' for r in pixel_rows), 'Fixed pixel oracle failed; preserve all failed cells, no replacement/tuning')
        stage = 'aggregate'
        aggregate_error = verify_aggregates(root, independent)
        require(all(sha(root / rel) == value for rel, value in pins.items()), 'Frozen inputs changed during audit')
        receipt.update(status='PASS', input_sha256=pins, image_groups=groups, prediction_records=count,
                       test_prediction_records=50025, calibration_prediction_records=8700,
                       prediction_array_bytes_read=byte_count, image_metric_max_abs_error=maximum,
                       aggregation_max_abs_error=aggregate_error, pixel_oracle_groups=21,
                       pixel_map_instances=168, unique_pixel_images=24, unique_gt_masks_decoded=12,
                       gt_mask_byte_hashes_verified=len(gt_hashes), fp_fn_records=error_count,
                       unique_test_images_with_any_error=len(unique_errors),
                       scope='Complete current prediction bytes/identities and independent image metrics; all aggregate arithmetic; fixed pixel numerical subsets.',
                       limitations=['Image decisions use frozen 20-normal maxima with strict >; no 95%-confidence FPR<=5% guarantee.',
                                    'Pixel aggregates use reported full-class metrics; exact pixel recomputation is only for 21 fixed subsets.',
                                    'FP/FN index counts image-configuration records; 1725 unique test images are reused across 29 configurations.',
                                    'No new model inference, independent end-to-end model reproduction, visual QA or isolated efficiency measurement.'])
    except Exception as exc:
        receipt['failure'] = dict(stage=stage, type=type(exc).__name__, message=str(exc))
        raise
    finally:
        receipt['elapsed_seconds'] = time.monotonic() - started
        receipt['output_sha256'] = {p.name: sha(p) for p in destination.iterdir() if p.is_file()}
        json_new(destination / 'review.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.root, args.out)
    except Exception as exc:
        print(json.dumps(dict(status='FAILED', error=str(exc))), file=sys.stderr)
        return 1
    print(json.dumps({k: result[k] for k in ('status', 'image_groups', 'prediction_records', 'pixel_oracle_groups', 'elapsed_seconds')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
