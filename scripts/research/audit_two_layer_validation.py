"""Independent audit of fixed-threshold, pilot-disjoint two-layer validation.

No producer/evaluator imports and no encoder execution. Numerical retrieval is
checked on a deterministic, label-independent FP64 full-bank token sample.
GT is read only after prediction-seal identity checks, for descriptive geometry.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
import numpy as np
from scipy.spatial.distance import cdist

CLASSES = ['capsules', 'cashew']
SEEDS = [0, 1, 2]
ARMS = ['official', 'raw_two_layer']
SCALAR_TOL = 1e-12
NN_TOL = 2e-5
AREA_TOL = 1e-6


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def require(condition, description):
    if not condition:
        raise AssertionError(description)


class Audit:
    def __init__(self, seconds):
        self.start = time.monotonic()
        self.seconds = seconds
        self.checks = 0
        self.numeric = 0
        self.max_scalar_error = 0.0
        self.hashes = {}

    def check(self, condition, description):
        self.checks += 1
        require(bool(condition), description)
        require(time.monotonic() - self.start < self.seconds, 'audit wall-clock budget')

    def equal(self, actual, expected, description, tol=SCALAR_TOL):
        if isinstance(expected, dict):
            self.check(isinstance(actual, dict) and set(actual) == set(expected), description + ':keys')
            for key in expected:
                self.equal(actual[key], expected[key], description + ':' + str(key), tol)
        elif isinstance(expected, (list, tuple)):
            self.check(isinstance(actual, (list, tuple)) and len(actual) == len(expected), description + ':length')
            for i, value in enumerate(expected):
                self.equal(actual[i], value, description + ':' + str(i), tol)
        elif isinstance(expected, (bool, np.bool_)):
            self.check(isinstance(actual, (bool, np.bool_)) and bool(actual) == bool(expected), description)
        elif isinstance(expected, (int, np.integer)):
            self.check(isinstance(actual, (int, np.integer)) and not isinstance(actual, bool)
                       and int(actual) == int(expected), description)
        elif isinstance(expected, (float, np.floating)):
            self.check(isinstance(actual, (int, float, np.integer, np.floating)), description + ':number')
            error = abs(float(actual) - float(expected))
            self.numeric += 1
            if tol == SCALAR_TOL:
                self.max_scalar_error = max(self.max_scalar_error, error)
            self.check(math.isfinite(float(actual)) and math.isfinite(float(expected)) and error <= tol,
                       description + ':numeric')
        else:
            self.check(actual == expected, description)

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        digest = sha(path)
        if expected is not None:
            self.check(digest == expected, 'hash:' + str(path))
        if str(path) in self.hashes:
            self.check(digest == self.hashes[str(path)], 'changed before read:' + str(path))
        self.hashes[str(path)] = digest
        return digest

    def finish(self):
        for path, digest in self.hashes.items():
            self.check(sha(path) == digest, 'input mutated:' + path)


def map_scores(deep, independent_mean, keep):
    """Independent scalar readout from saved grids, including zero mask cells."""
    d = np.asarray(deep, dtype=np.float64)
    mean = np.asarray(independent_mean, dtype=np.float64)
    require(d.ndim == 2 and d.shape == mean.shape and min(d.shape) > 0,
            'deep/mean geometry')
    require(np.asarray(keep).dtype == np.bool_ and np.asarray(keep).size == d.size,
            'keep bool/shape')
    require(np.isfinite(d).all() and np.isfinite(mean).all() and d.min() >= 0,
            'finite nonnegative deep')
    middle = mean * 2.0 - d
    require(middle.min() >= -1e-12, 'middle reconstruction domain')
    middle[middle < 0] = 0
    eligible = np.asarray(keep).reshape(d.shape)
    require(not np.any(d[~eligible]) and not np.any(mean[~eligible]), 'non-kept maps zero')
    joint = np.sqrt(d * middle)
    count = max(1, d.size // 100)
    official = float(np.sum(np.sort(d.ravel())[-count:], dtype=np.float64) / count)
    maximum = float(np.max(joint))
    witness = int(np.flatnonzero(joint.ravel() == maximum)[0])
    return official, maximum, witness, joint, middle


def fractional_grid_area(mask, grid_hw):
    """Exact fractional native-pixel integration, not cv2.INTER_AREA."""
    mask = np.asarray(mask, dtype=np.float64)
    require(mask.ndim == 2 and min(mask.shape) > 0 and len(grid_hw) == 2,
            'GT geometry')
    require(np.isfinite(mask).all() and np.all((mask >= 0) & (mask <= 1)), 'GT range')
    h, w = mask.shape
    gh, gw = map(int, grid_hw)
    require(gh > 0 and gw > 0, 'grid geometry')
    integral = np.pad(np.cumsum(np.cumsum(mask, axis=0), axis=1), ((1, 0), (1, 0)))
    ys, xs = np.linspace(0, h, gh + 1), np.linspace(0, w, gw + 1)
    yl, xl = np.floor(ys).astype(int), np.floor(xs).astype(int)
    yh, xh = np.minimum(yl + 1, h), np.minimum(xl + 1, w)
    fy, fx = ys - yl, xs - xl
    v = ((1 - fy)[:, None] * (1 - fx)[None, :] * integral[yl[:, None], xl[None, :]]
         + (1 - fy)[:, None] * fx[None, :] * integral[yl[:, None], xh[None, :]]
         + fy[:, None] * (1 - fx)[None, :] * integral[yh[:, None], xl[None, :]]
         + fy[:, None] * fx[None, :] * integral[yh[:, None], xh[None, :]])
    return (v[1:, 1:] - v[:-1, 1:] - v[1:, :-1] + v[:-1, :-1]) / ((h / gh) * (w / gw))


def fixed_token_sample(feature_rows, count=32):
    """Uniform ordinal positions over sorted-ID concatenated kept tokens."""
    sequence = []
    for ident, keep in sorted(feature_rows, key=lambda x: x[0]):
        sequence.extend((ident, int(i)) for i in np.flatnonzero(np.asarray(keep).ravel()))
    require(len(sequence) >= count, 'enough kept tokens for fixed sample')
    positions = np.linspace(0, len(sequence) - 1, count, dtype=int)
    return [sequence[int(i)] for i in positions]


def fp64_nearest(query, bank):
    require(np.ndim(query) == 2 and np.ndim(bank) == 2 and query.shape[1] == bank.shape[1]
            and len(bank) > 0 and np.isfinite(query).all() and np.isfinite(bank).all(), 'NN inputs')
    return cdist(np.asarray(query, dtype=np.float64), np.asarray(bank, dtype=np.float64),
                 metric='sqeuclidean').min(axis=1) / 2.0


def linear_quantile(values, probability):
    values = sorted(float(v) for v in values)
    require(values and 0 <= probability <= 1, 'quantile inputs')
    position = (len(values) - 1) * probability
    lo, hi = int(math.floor(position)), int(math.ceil(position))
    return values[lo] + (position - lo) * (values[hi] - values[lo])


def positive_grid_overlap(mask, shape):
    """Integer integral support avoids cancellation around exactly-zero areas."""
    h, w = mask.shape
    gh, gw = shape
    s = np.pad(np.asarray(mask, np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    yl = np.arange(gh) * h // gh
    yh = ((np.arange(gh) + 1) * h + gh - 1) // gh
    xl = np.arange(gw) * w // gw
    xh = ((np.arange(gw) + 1) * w + gw - 1) // gw
    return (s[yh[:, None], xh] - s[yl[:, None], xh]
            - s[yh[:, None], xl] + s[yl[:, None], xl]) > 0


def aggregate_area_tolerance(support_count):
    """Triangle bound for a sum of independently checked cell areas."""
    return AREA_TOL * max(1, int(support_count))


def bootstrap(rows, samples, draws=2000):
    """Sample source indices, retaining all three reference-seed judgments."""
    effects = {q['id']: [0, 0] for q in samples}
    for r in rows:
        effects[r['id']][0 if r['label'] else 1] += int(r['changed'])
    strata = [sorted(q['id'] for q in samples if q['class_name'] == c and q['label'] == y)
              for c in CLASSES for y in (0, 1)]
    denom = np.array([sum(r['label'] for r in rows), sum(not r['label'] for r in rows)])
    require(np.all(denom > 0), 'bootstrap label denominators')
    rng = np.random.default_rng(20261103)
    output = np.zeros((draws, 2))
    for i in range(draws):
        total = np.zeros(2, dtype=np.int64)
        for ids in strata:
            values = np.asarray([effects[k] for k in ids], dtype=np.int64)
            total += values[rng.integers(0, len(ids), size=len(ids))].sum(axis=0)
        output[i] = total / denom
    return [[linear_quantile(output[:, j], q) for j in range(2)] for q in (.025, .975)]


def csv_value(value, expected):
    if isinstance(expected, bool):
        require(value in ('True', 'False'), 'CSV boolean')
        return value == 'True'
    if isinstance(expected, int):
        return int(value)
    if isinstance(expected, float):
        return float(value)
    return value


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def audit(protocol, run, output, seconds):
    a = Audit(seconds)
    pdigest = a.bind(protocol)
    p = read(protocol)
    a.check(p['status'] == 'FROZEN' and p['classes'] == CLASSES and p['seeds'] == SEEDS,
            'frozen fixed design')
    a.check(p['arms'] == ['official', 'raw_two_layer_rescue'], 'two fixed arms')
    a.check(p['planned_forwards'] == 186 and p['forward_cap'] == 190, 'fixed forward budget')
    a.check(p['parity_tolerance'] == NN_TOL, 'fixed numerical tolerance')
    source = Path(p['source_run'])
    production = run.parent / 'source'
    a.bind(production / 'validate_two_layer_rescue.py', p['script_sha256'])
    a.bind(production / 'evaluate_two_layer_validation.py', p['evaluator_sha256'])
    for rel, digest in p['parent_sha256'].items():
        a.bind(source / rel, digest)
    oldseal = read(source / 'prediction_seal.json')
    for rel, key in [('protocol.json', 'protocol_sha256'), ('cohort.json', 'cohort_sha256'),
                     ('feature_manifest.json', 'feature_manifest_sha256'), ('bank_manifest.json', 'bank_manifest_sha256'),
                     ('predictions/manifest.json', 'manifest_sha256')]:
        a.bind(source / rel, oldseal[key])
    a.check(oldseal['gt_masks_decoded'] == 0, 'parent prediction seal pre-GT')
    bp = read(source / 'protocol.json')
    data = Path(bp['data_root'])
    for rel, digest in bp['asset_sha256'].items():
        a.bind(Path(bp['asset_root']) / rel, digest)
    a.bind(bp['split_csv'], bp['split_sha256'])
    a.bind(p['threshold_path'], p['threshold_sha256'])
    threshold_rows = [r for r in read(p['threshold_path']) if r['arm'] in ARMS]
    taus = {(r['class_name'], r['seed'], r['arm']): r['threshold'] for r in threshold_rows}
    a.check(len(threshold_rows) == len(taus) == 12 and set(taus) ==
            {(c, s, arm) for c in CLASSES for s in SEEDS for arm in ARMS}, 'twelve inherited thresholds')
    seal_digest = a.bind(run / 'prediction_seal.json')
    seal = read(run / 'prediction_seal.json')
    a.check(seal['status'] == 'SEALED_PRE_GT' and seal['GT_decodes'] == 0
            and seal['training_updates'] == 0 and seal['protocol_sha256'] == pdigest,
            'sealed predictions with no GT or fit')
    a.check(seal['threshold_sha256'] == p['threshold_sha256'], 'same original thresholds')
    for rel, key in [('cohort.json', 'cohort_sha256'), ('predictions/manifest.json', 'manifest_sha256'),
                     ('feature_manifest.json', 'feature_manifest_sha256'), ('parity.json', 'parity_sha256'),
                     ('forward_ledger.jsonl', 'forward_ledger_sha256')]:
        a.bind(run / rel, seal[key])
    for name, digest in seal['input_sha256'].items():
        a.bind(name, digest)
    co, oldco = read(run / 'cohort.json'), read(source / 'cohort.json')
    samples, anchors = co['samples'], co['anchors']
    lookup = {q['id']: q for q in samples}
    a.check(len(samples) == len(lookup) == 182 and len(anchors) == 4, '182 sources plus four anchors')
    a.equal(co['protocol_sha256'], pdigest, 'cohort bound')
    a.equal(co['references'], oldco['references'], 'same K4 references')
    a.check(co['GT_decodes'] == 0 and co['file_and_RGB_exact_overlap'] == 0, 'selection no GT or exact overlap')
    excluded = {r['image'] for r in oldco['samples']}
    with open(bp['split_csv'], newline='') as f:
        expected = [r for r in sorted(csv.DictReader(f), key=lambda r: r['image'])
                    if r['object'] in CLASSES and r['split'] == 'test' and r['image'] not in excluded]
    a.equal([q['id'] for q in samples], [q['image'] for q in expected], 'all disjoint remainder, in fixed order')
    oldhash = {q['sha256'] for q in oldco['identities'].values()}
    oldrgb = {q['rgb_sha256'] for q in oldco['identities'].values()}
    a.check(len({q['rgb_sha256'] for q in samples}) == 182, 'within-cohort RGB identity unique')
    counts = {}
    for q, e in zip(samples, expected):
        a.check(q['image'] == e['image'] and q['class_name'] == e['object']
                and q['label'] == int(e['label'] == 'anomaly') and q['mask'] == (e['mask'] or None), 'cohort split identity')
        a.check(q['sha256'] not in oldhash and q['rgb_sha256'] not in oldrgb, 'exact-content disjointness')
        a.bind(data / q['image'], q['sha256'])
        key = q['class_name'] + '/' + ('anomaly' if q['label'] else 'normal')
        counts[key] = counts.get(key, 0) + 1
    a.equal(counts, p['expected_counts'], 'class label counts')
    a.equal(co['counts'], counts, 'cohort reported counts')
    expected_anchors = [r for c in CLASSES for r in sorted(
        [r for r in oldco['samples'] if r['class_name'] == c and r['role'] == 'cal'],
        key=lambda r: r['image'])[:2]]
    a.equal(anchors, expected_anchors, 'preselected old calibration anchors')
    ledger = [json.loads(line) for line in (run / 'forward_ledger.jsonl').read_text().splitlines()]
    order = [r['id'] for c in CLASSES for rs in (anchors, samples) for r in rs if r['class_name'] == c]
    a.equal(ledger, [{'number': i + 1, 'id': ident} for i, ident in enumerate(order)], 'exact 186-call order')
    a.equal(seal['forward_count'], 186, 'forward count')
    a.check(seal['elapsed_seconds'] < p['gpu_seconds'] and seal['peak_GPU_bytes'] < p['gpu_bytes'], 'production resource budget')
    features = read(run / 'feature_manifest.json')
    fmap = {r['id']: r for r in features}
    a.check(len(features) == len(fmap) == 186 and set(fmap) == set(order), 'feature identity set')
    a.check(len({r['file'] for r in features}) == 186, 'unique feature files')
    for r in features:
        a.bind(run / r['file'], r['sha256'])
    records = read(run / 'predictions/manifest.json')
    pred = {(r['id'], r['seed']): r for r in records}
    a.check(len(records) == len(pred) == 546 and set(pred) == {(k, s) for k in lookup for s in SEEDS}, 'complete 546 predictions')
    a.check(len({r['file'] for r in records}) == 546, 'unique prediction files')
    # Every prediction and native GT mask is bound before any mask is decoded.
    for r in records:
        a.bind(run / 'predictions' / r['file'], r['sha256'])
        a.check(r['class_name'] == lookup[r['id']]['class_name'] and r['feature_file'] == fmap[r['id']]['file'], 'prediction metadata')
    for q in samples:
        if q['label']:
            a.bind(data / q['mask'], q['mask_sha256'])
    before_GT_checks = a.checks
    banks = read(source / 'bank_manifest.json')
    a.check(len(banks) == 6 and {(b['class_name'], b['seed']) for b in banks} == {(c, s) for c in CLASSES for s in SEEDS}, 'six inherited banks')
    for b in banks:
        a.bind(source / b['file'], b['sha256'])
    oldfeatures = {r['file']: r for r in read(source / 'feature_manifest.json')}
    oldpred = {(r['id'], r['seed']): r for r in read(source / 'predictions/manifest.json')}
    for b in banks:
        a.check(len(b['blocks']) == 32, 'K4 times eight rotation bank blocks')
        a.equal([(v['image'], v['angle']) for v in b['blocks']],
                [(ident, angle) for ident in co['references'][b['class_name']][str(b['seed'])]
                 for angle in range(0, 360, 45)], 'original four references and rotation order')
        for block in b['blocks']:
            f = oldfeatures[block['feature_file']]
            a.bind(source / f['file'], f['sha256'])
            a.equal(f['reason'], 'reference|' + block['image'] + '|' + str(block['angle']),
                    'reference feature provenance')
    keeps = {}
    for q in samples + anchors:
        z = load_npz(run / fmap[q['id']]['file'])
        ghw = tuple(int(v) for v in z['grid_hw'])
        n = math.prod(ghw)
        a.check(z['keep'].dtype == np.bool_ and z['keep'].shape == (n,) and z['keep'].any(), 'feature keep')
        a.check(tuple(z['native_hw']) == tuple(q['native_hw']), 'feature native geometry')
        for key in ('mid', 'deep', 'raw_deep'):
            a.check(z[key].shape == (n, 384) and z[key].dtype == np.float32 and np.isfinite(z[key]).all(), 'feature finite FP32')
        for key in ('mid', 'deep'):
            a.check(np.max(np.abs(np.linalg.norm(z[key].astype(np.float64), axis=1) - 1)) < 2e-6, 'unit feature')
        keeps[q['id']] = z['keep']
    parity = read(run / 'parity.json')
    a.check(len(parity) == 12 and {(r['id'], r['seed']) for r in parity} == {(q['id'], s) for q in anchors for s in SEEDS}, 'twelve anchor grids')
    anchor_max = 0.0
    for r in parity:
        current = load_npz(run / fmap[r['id']]['file'])
        old = oldpred[r['id'], r['seed']]
        fr = oldfeatures[old['feature_file']]
        a.bind(source / fr['file'], fr['sha256'])
        original = load_npz(source / fr['file'])
        errors = {k: float(np.max(np.abs(current[k] - original[k]))) for k in ('mid', 'deep', 'raw_deep')}
        a.equal(r['feature_errors'], errors, 'anchor reported feature parity')
        a.check(max(errors.values()) <= NN_TOL, 'anchor feature tolerance')
        a.bind(run / r['fresh_grid_file'], r['fresh_grid_sha256'])
        a.bind(source / 'predictions' / old['file'], old['sha256'])
        fresh, prior = load_npz(run / r['fresh_grid_file']), load_npz(source / 'predictions' / old['file'])
        a.check(np.array_equal(fresh['keep'], prior['keep']) and np.array_equal(current['keep'], prior['keep']), 'anchor mask parity')
        err = max(float(np.max(np.abs(fresh[k] - prior['grid_scores'][j]))) for j, k in enumerate(('deep', 'independent_mean')))
        anchor_max = max(anchor_max, err)
        a.equal(r['grid_max_error'], err, 'anchor reported grid parity')
        a.check(err <= NN_TOL, 'anchor grids numerical tolerance')
        fs = map_scores(fresh['deep'], fresh['independent_mean'], fresh['keep'])
        ps = map_scores(prior['grid_scores'][0], prior['grid_scores'][1], prior['keep'])
        cls = next(q['class_name'] for q in anchors if q['id'] == r['id'])
        for j, arm in enumerate(ARMS):
            a.check((fs[j] > taus[cls, r['seed'], arm]) == (ps[j] > taus[cls, r['seed'], arm]), 'anchor fixed-threshold decision parity')
    nn_samples, nn_max = {}, 0.0
    for cls in CLASSES:
        chosen = fixed_token_sample([(q['id'], keeps[q['id']]) for q in samples if q['class_name'] == cls])
        nn_samples[cls] = [{'id': ident, 'token': index} for ident, index in chosen]
        qs = {k: [] for k in ('deep', 'mid')}
        for ident, index in chosen:
            z = load_npz(run / fmap[ident]['file'])
            for k in qs:
                qs[k].append(z[k][index])
        for b in [b for b in banks if b['class_name'] == cls]:
            bank = load_npz(source / b['file'])
            expected_dist = {k: fp64_nearest(np.asarray(qs[k]), bank[k]) for k in qs}
            for i, (ident, index) in enumerate(chosen):
                z = load_npz(run / 'predictions' / pred[ident, b['seed']]['file'])
                d = float(z['deep'].flat[index])
                m = float(2 * z['independent_mean'].flat[index] - d)
                for value, k in ((d, 'deep'), (m, 'mid')):
                    err = abs(value - expected_dist[k][i])
                    nn_max = max(nn_max, err)
                    a.check(err <= NN_TOL, 'independent full-bank FP64 NN')
    print(json.dumps({'phase': 'prediction_and_NN_checks_pass', 'checks': a.checks, 'NN_max_error': nn_max}), flush=True)
    evaluation = run / 'evaluation'
    receipt = read(evaluation / 'receipt.json')
    a.bind(evaluation / 'receipt.json')
    a.check(receipt['status'] == 'COMPLETE' and receipt['protocol_sha256'] == pdigest
            and receipt['prediction_seal_sha256'] == seal_digest
            and receipt['evaluator_sha256'] == p['evaluator_sha256'], 'evaluation identity')
    a.equal(receipt['GT_decodes'], sum(q['label'] for q in samples), 'evaluation native GT count')
    a.equal(receipt['new_encoder_forwards'], 0, 'evaluation no encoder')
    for name, digest in receipt['input_sha256'].items():
        a.bind(name, digest)
    for rel, digest in receipt['output_sha256'].items():
        a.bind(evaluation / rel, digest)
    with (evaluation / 'per_image.csv').open(newline='') as f:
        saved_rows = list(csv.DictReader(f))
    saved = {(r['id'], int(r['seed'])): r for r in saved_rows}
    a.check(len(saved_rows) == len(saved) == 546 and set(saved) == set(pred), 'evaluation source-seed pairing')
    spatial = read(evaluation / 'spatial.json')
    spatial_lookup = {(r['id'], r['seed']): r for r in spatial}
    a.check(len(spatial) == len(spatial_lookup), 'unique spatial evidence')
    from PIL import Image
    import cv2
    rows, gt_decodes, area_max, changed_keys = [], 0, 0.0, set()
    max_cell_area_error = 0.0
    support_cells_checked = 0
    for q in samples:
        if q['label']:
            with Image.open(data / q['mask']) as im:
                native = np.asarray(im.convert('L')) > 0
            gt_decodes += 1
        else:
            native = np.zeros(q['native_hw'], dtype=bool)
        a.check(native.shape == tuple(q['native_hw']), 'native mask geometry')
        for seed in SEEDS:
            r = pred[q['id'], seed]
            z = load_npz(run / 'predictions' / r['file'])
            a.check(tuple(z['grid_hw']) == z['deep'].shape and tuple(z['native_hw']) == native.shape
                    and np.array_equal(z['keep'], keeps[q['id']]), 'saved geometry and mask')
            official, maximum, witness, joint, middle = map_scores(z['deep'], z['independent_mean'], z['keep'])
            for key, value in [('official_score', official), ('rescue_score', maximum), ('witness_index', witness)]:
                a.equal(r[key], value, 'all saved prediction scores', 0.)
            tau, base_tau = taus[q['class_name'], seed, 'raw_two_layer'], taus[q['class_name'], seed, 'official']
            active = joint > tau
            frac = fractional_grid_area(native, joint.shape)
            support = positive_grid_overlap(native, joint.shape)
            frac[~support] = 0.0
            # Reproduce the stored finite-precision geometry, while separately
            # checking every cell against independent native integration/support.
            replay_fraction = cv2.resize(native.astype(np.float64),
                                         (joint.shape[1], joint.shape[0]), interpolation=cv2.INTER_AREA)
            cell_error = float(np.max(np.abs(replay_fraction - frac)))
            max_cell_area_error = max(max_cell_area_error, cell_error)
            a.check(cell_error <= AREA_TOL, 'every cell independent native area agreement')
            a.check(np.array_equal(replay_fraction > 0, support), 'every grid cell positive-GT support exact')
            support_cells_checked += joint.size
            gy, gx = divmod(witness, joint.shape[1])
            py = (2 * gy + 1) * native.shape[0] // (2 * joint.shape[0])
            px = (2 * gx + 1) * native.shape[1] // (2 * joint.shape[1])
            base, trigger = official > base_tau, maximum > tau
            touched = int(np.count_nonzero(active & support))
            result = dict(id=q['id'], class_name=q['class_name'], seed=seed, label=q['label'],
                official_score=official, rescue_score=maximum, official_threshold=base_tau, rescue_threshold=tau,
                official_alarm=base, rescue_trigger=trigger, candidate_alarm=base or trigger, changed=(not base and trigger),
                active_cells=int(active.sum()), active_gt_cells=touched, active_gt_area_cells=float(frac[active].sum()),
                max_GT_overlapping_cell_score=float(joint[support].max()) if support.any() else 0.,
                witness_index=witness, witness_gt_fraction=float(frac.flat[witness]), witness_center_in_GT=bool(native[py, px]),
                witness_native_y=py, witness_native_x=px,
                location_status='GT_GRID_SUPPORTED' if touched else 'NO_GT_OVERLAP_REQUIRES_VISUAL',
                joint_margin=max(official - base_tau, maximum - tau))
            sr = saved[q['id'], seed]
            a.check(set(sr) == set(result), 'per-image schema')
            a.equal(float(sr['active_gt_area_cells']), float(replay_fraction[active].sum()),
                    'saved area sum exactly matches finite-precision geometry', 0.)
            a.equal(float(sr['witness_gt_fraction']), float(replay_fraction.flat[witness]),
                    'saved witness area exactly matches finite-precision geometry', 0.)
            for key, value in result.items():
                actual = csv_value(sr[key], value)
                tol = AREA_TOL if key in ('active_gt_area_cells', 'witness_gt_fraction') else SCALAR_TOL
                if key == 'active_gt_area_cells':
                    tol = aggregate_area_tolerance(touched)
                if key in ('official_threshold', 'rescue_threshold', 'official_score', 'rescue_score'):
                    tol = 0.
                if key in ('active_gt_area_cells', 'witness_gt_fraction'):
                    area_max = max(area_max, abs(actual - value))
                a.equal(actual, value, 'all per-image values:' + key, tol)
            a.check(not base or result['candidate_alarm'], 'OR cannot lose TP')
            rows.append(result)
            if result['changed']:
                changed_keys.add((q['id'], seed))
                detail = spatial_lookup[q['id'], seed]
                a.equal(detail['active_gt_area_cells'], float(replay_fraction[active].sum()),
                        'spatial area sum exact finite-precision replay', 0.)
                a.equal(detail['active_GT_fractions'], replay_fraction[active].tolist(),
                        'all saved active cell areas exact finite-precision replay', 0.)
                for key, value in result.items():
                    a.equal(detail[key], value, 'spatial shared values:' + key,
                            aggregate_area_tolerance(touched) if key == 'active_gt_area_cells' else
                            AREA_TOL if key == 'witness_gt_fraction' else SCALAR_TOL)
                for key, value in dict(grid_hw=list(joint.shape), active_indices=np.flatnonzero(active).tolist(),
                    active_GT_fractions=frac[active].tolist(), active_deep=z['deep'][active].tolist(),
                    active_middle=(2 * z['independent_mean'] - z['deep'])[active].tolist(), native_GT_pixels=int(native.sum()),
                    source_RGB_sha256=q['sha256'], source_mask_sha256=q['mask_sha256'],
                    background_class='PENDING_VISUAL_REVIEW' if not touched else 'NOT_ASSUMED').items():
                    a.equal(detail[key], value, 'all active spatial cells:' + key,
                            AREA_TOL if key == 'active_GT_fractions' else SCALAR_TOL)
                a.check(detail['file'] in receipt['output_sha256'], 'card bound by evaluator receipt')
    a.check(set(spatial_lookup) == changed_keys, 'all and only changed cases in spatial evidence')
    groups = []
    for cls in CLASSES:
        for seed in SEEDS:
            rs = [r for r in rows if r['class_name'] == cls and r['seed'] == seed]
            groups.append(dict(class_name=cls, seed=seed, normal=sum(not r['label'] for r in rs), anomaly=sum(r['label'] for r in rs),
                baseline_FP=sum(r['official_alarm'] and not r['label'] for r in rs),
                baseline_FN=sum(not r['official_alarm'] and r['label'] for r in rs),
                candidate_FP=sum(r['candidate_alarm'] and not r['label'] for r in rs),
                candidate_FN=sum(not r['candidate_alarm'] and r['label'] for r in rs),
                rescued_FN=sum(r['changed'] and r['label'] for r in rs), new_FP=sum(r['changed'] and not r['label'] for r in rs),
                rescued_GT_supported=sum(r['changed'] and r['label'] and r['active_gt_cells'] > 0 for r in rs),
                rescued_no_GT=sum(r['changed'] and r['label'] and r['active_gt_cells'] == 0 for r in rs)))
    totals = {k: sum(g[k] for g in groups) for k in groups[0] if k not in ('class_name', 'seed')}
    summary = read(evaluation / 'summary.json')
    checks = dict(groups=groups, totals=totals, unique_normal=sum(not q['label'] for q in samples),
                  unique_anomaly=sum(q['label'] for q in samples),
                  unique_rescued_ids=sorted({r['id'] for r in rows if r['changed'] and r['label']}),
                  unique_new_FP_ids=sorted({r['id'] for r in rows if r['changed'] and not r['label']}),
                  empirical_gate='PASS_BINARY_COUNTS_ONLY' if totals['rescued_FN'] > 0 and totals['new_FP'] == 0 else 'FAIL_NO_GO',
                  new_FN=0, threshold_refit=False,
                  paired_source_bootstrap95_recall_gain_FPR_increase=bootstrap(rows, samples))
    for key, value in checks.items():
        a.equal(summary[key], value, 'summary:' + key)
    a.equal(summary['scope'], p['scope'], 'historical exposure scope')
    a.finish()
    result = dict(status='PASS', auditor_sha256=sha(__file__), protocol_sha256=pdigest,
        prediction_seal_sha256=seal_digest, evaluator_receipt_sha256=sha(evaluation / 'receipt.json'),
        checks=a.checks, numeric_comparisons=a.numeric, max_scalar_error=a.max_scalar_error,
        max_area_disagreement=area_max, area_tolerance=AREA_TOL, NN_max_error=nn_max, NN_tolerance=NN_TOL,
        max_per_cell_area_error=max_cell_area_error, positive_support_cells_checked=support_cells_checked,
        positive_support_flips=0, area_sum_tolerance='1e-6 times max(1, GT-supported active cells), by triangle inequality',
        saved_area_replay='All saved sums/witnesses and changed-case fractions exactly match cv2 INTER_AREA replay; every grid cell independently checked against native integral and integer positive support',
        prior_audit_failure='Initial auditor incorrectly applied per-cell 1e-6 bound to summed areas; original failure and diagnostic preserved in sibling audit directory',
        NN_sample_tokens_per_class=32, NN_layer_distances=384, NN_samples=nn_samples,
        anchors=4, anchor_grids=12, anchor_max_grid_error=anchor_max, forward_count=186,
        query_sources=182, prediction_rows=546, independently_decoded_native_masks=gt_decodes,
        GT_checks_only_after_identity_checks=before_GT_checks, new_encoder_forwards=0, GPU_calls=0,
        threshold_refit=False, groups=groups, totals=totals, summary_checks=checks,
        changed_case_witnesses=[{k: r[k] for k in ('id', 'seed', 'label', 'active_cells', 'active_gt_cells',
                               'witness_index', 'witness_gt_fraction', 'witness_center_in_GT')} for r in rows if r['changed']],
        semantic_background_review='NOT_PERFORMED: GT-external cells are not automatically background',
        retrieval_scope='FP64 independent full-bank NN on fixed samples; no fresh encoder or independent PCA recomputation',
        geometry='Independent native fractional pixel integration and exact integer positive-support rectangles; display cells, not receptive fields',
        scope=p['scope'], input_sha256=a.hashes, seconds=time.monotonic() - a.start)
    write(output / 'receipt.json', result)
    print(json.dumps({k: result[k] for k in ('status', 'checks', 'NN_max_error', 'totals', 'seconds')}), flush=True)
    return result


def selftest():
    a = Audit(60)
    d = np.array([[.25, 1., .01]])
    m = np.array([[1., .25, 1.]])
    keep = np.ones(3, bool)
    official, peak, witness, joint, _ = map_scores(d, (d + m) / 2, keep)
    a.equal(official, 1., 'full-grid top1 fallback')
    a.equal(peak, .5, 'geometric mean')
    a.equal(witness, 0, 'rowmajor first tie is index zero')
    a.equal(np.flatnonzero(joint > .3).tolist(), [0, 1], 'all active cells, not only witness')
    gt = np.array([[False, True, False]])
    a.check(not gt.flat[witness] and (gt & (joint > .3)).any(), 'non-GT peak does not imply no GT support')
    a.check(not (peak > peak), 'strict threshold tie')
    a.equal(aggregate_area_tolerance(0), 1e-6, 'empty area sum bound')
    a.equal(aggregate_area_tolerance(4), 4e-6, 'sum error propagates per cell')
    a.check(4 * 4e-7 > AREA_TOL and 4 * 4e-7 <= aggregate_area_tolerance(4),
            'valid accumulated cell roundoff exceeds single-cell bound')
    for h, w, gh, gw in [(5, 7, 3, 4), (6, 8, 2, 4), (2, 3, 4, 5)]:
        mask = np.zeros((h, w), bool); mask[0, 0] = True; mask[-1, -1] = True
        area = fractional_grid_area(mask, (gh, gw))
        a.equal(float(area.sum() * h * w / (gh * gw)), float(mask.sum()), 'fractional area conservation')
        support = positive_grid_overlap(mask, (gh, gw))
        a.check(np.array_equal(support, area > 1e-12), 'independent positive support')
    a.equal(fp64_nearest(np.array([[1., 0.], [0., 1.]]), np.array([[1., 0.]])).tolist(), [0., 1.], 'independent full-bank NN')
    a.equal(fixed_token_sample([('z', np.array([1, 1], bool)), ('a', np.array([0, 1], bool))], 2), [('a', 1), ('z', 1)], 'fixed sorted ordinal sample')
    a.equal(linear_quantile([0, 1, 2, 3], .95), 2.85, 'linear quantile interpolation')
    a.check(all((x or y) >= x for x in (False, True) for y in (False, True)), 'OR never loses TP')
    for bad_d, bad_mean, bad_keep in [(d, np.zeros_like(d), keep),
                                    (d, (d + m) / 2, np.array([1, 1, 1])),
                                    (d, (d + m) / 2, np.array([0, 1, 1], bool)),
                                    (np.array([[np.nan]]), np.ones((1, 1)), np.ones(1, bool)),
                                    (-d, (d + m) / 2, keep)]:
        try:
            map_scores(bad_d, bad_mean, bad_keep)
        except AssertionError:
            a.check(True, 'malformed grid rejected')
        else:
            raise AssertionError('malformed grid accepted')
    qs, rows = [], []
    for c in CLASSES:
        for y, n in ((0, 2), (1, 3)):
            for i in range(n):
                ident = c + str(y) + str(i); qs.append(dict(id=ident, class_name=c, label=y))
                for s in SEEDS:
                    rows.append(dict(id=ident, class_name=c, seed=s, label=y, changed=bool(y)))
    a.equal(bootstrap(rows, qs, 10), [[1., 0.], [1., 0.]], 'source-paired unbalanced denominators')
    print(json.dumps(dict(status='PASS', checks=a.checks, numeric=a.numeric, rejects=5)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--protocol', type=Path)
    ap.add_argument('--run', type=Path, help='results directory')
    ap.add_argument('--output', type=Path, help='fresh audit directory, sibling of results')
    ap.add_argument('--seconds', type=int, default=900)
    args = ap.parse_args()
    if args.selftest:
        selftest()
    else:
        require(args.protocol is not None and args.run is not None and args.output is not None,
                'protocol/run/output required')
        require(0 < args.seconds <= 1200, 'CPU audit budget at most 1200 seconds')
        require(not args.output.exists(), 'audit output must be fresh')
        args.output.mkdir(parents=True)
        shutil.copyfile(__file__, args.output / 'audit_source.py')
        try:
            audit(args.protocol, args.run, args.output, args.seconds)
        except Exception as exc:
            write(args.output / 'failure.json', dict(status='FAIL', auditor_sha256=sha(__file__),
                  error=str(exc), traceback=traceback.format_exc(), new_encoder_forwards=0))
            raise
