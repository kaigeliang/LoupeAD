"""Independent CPU audit of the frozen C2PR screen, without producer imports.

Ring maxima use explicit shifted arrays. The top-hat control deliberately uses
the same declared SciPy primitive; this is disclosed in the receipt. Only saved
prediction maps and post-seal display-grid GT fractions are read: no encoder,
nearest-neighbor search, RGB, or native GT-mask decoding occurs.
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

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
import numpy as np
import scipy
from scipy.ndimage import white_tophat

ARMS = ['official', 'c2pr', 'deep_closed', 'deep_max', 'raw_two_layer',
        'shifted_closed', 'deep_tophat']
CLASSES = ['capsules', 'cashew']
SEEDS = [0, 1, 2]
PARENTS = {'analysis_maps/per_image.csv', 'analysis_maps/receipt.json',
           'cohort.json', 'evaluation/per_image.csv', 'evaluation/receipt.json',
           'prediction_seal.json', 'predictions/manifest.json', 'protocol.json'}
RING = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)
        if max(abs(dy), abs(dx)) == 2]
TOL = 1e-12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def require(ok, message):
    if not ok:
        raise AssertionError(message)


class Audit:
    def __init__(self, seconds=900):
        self.started = time.monotonic()
        self.seconds = seconds
        self.checks = 0
        self.numbers = 0
        self.max_error = 0.0
        self.max_error_field = None
        self.hashes = {}

    def check(self, ok, message):
        self.checks += 1
        require(bool(ok), message)
        require(time.monotonic() - self.started < self.seconds, 'audit CPU wall cap')

    def equal(self, got, want, field):
        if isinstance(want, dict):
            self.check(isinstance(got, dict) and set(got) == set(want), field + ':keys')
            for k in want:
                self.equal(got[k], want[k], field + ':' + str(k))
        elif isinstance(want, (list, tuple)):
            self.check(isinstance(got, (list, tuple)) and len(got) == len(want), field + ':length')
            for i, value in enumerate(want):
                self.equal(got[i], value, field + ':' + str(i))
        elif isinstance(want, (bool, np.bool_)):
            self.check(isinstance(got, (bool, np.bool_)) and bool(got) == bool(want), field)
        elif isinstance(want, (int, np.integer)):
            self.check(isinstance(got, (int, np.integer)) and not isinstance(got, bool)
                       and int(got) == int(want), field)
        elif isinstance(want, (float, np.floating)):
            self.check(isinstance(got, (int, float, np.integer, np.floating)), field + ':number')
            error = abs(float(got) - float(want))
            self.numbers += 1
            if error > self.max_error:
                self.max_error, self.max_error_field = error, field
            self.check(math.isfinite(float(got)) and math.isfinite(float(want))
                       and error <= TOL, field + ':numeric')
        else:
            self.check(got == want, field)

    def bind(self, path, expected=None):
        path = Path(path).resolve()
        h = sha(path)
        if expected is not None:
            self.check(h == expected, 'hash:' + str(path))
        if str(path) in self.hashes:
            self.check(self.hashes[str(path)] == h, 'changed before reread:' + str(path))
        self.hashes[str(path)] = h
        return h

    def finish_hashes(self):
        for path, h in self.hashes.items():
            self.check(sha(path) == h, 'input mutated:' + path)


def ring_maximum(values):
    """Each output reads exactly 16 offsets, with +inf outside the image."""
    h, w = values.shape
    padded = np.pad(values, 2, mode='constant', constant_values=np.inf)
    maximum = np.full((h, w), -np.inf, dtype=np.float64)
    for dy, dx in RING:
        maximum = np.maximum(maximum, padded[2 + dy:2 + dy + h,
                                             2 + dx:2 + dx + w])
    return maximum


def independent_statistics(grids, keep):
    require(isinstance(grids, np.ndarray) and grids.ndim == 3
            and grids.shape[0] == 5 and min(grids.shape[1:]) > 0
            and np.isfinite(grids).all(), 'map shape/finite')
    require(np.asarray(keep).dtype == np.bool_ and np.asarray(keep).size == grids[0].size,
            'keep bool/geometry')
    d = np.array(grids[0], dtype=np.float64)
    m = np.array(grids[1], dtype=np.float64) * 2.0 - d
    require(d.min() >= 0 and d.max() <= 2, 'deep range')
    require(m.min() >= -1e-12 and m.max() <= 2 + 1e-12, 'middle range')
    m[m < 0] = 0
    keep = np.asarray(keep).reshape(d.shape)
    h, w = d.shape
    yy, xx = np.indices(d.shape)
    eligible = keep & (yy >= 2) & (yy < h - 2) & (xx >= 2) & (xx < w - 2)
    cd = np.maximum(d - ring_maximum(d), 0)
    cm = np.maximum(m - ring_maximum(m), 0)
    shifted = cm[np.ix_((np.arange(h) - h // 2) % h,
                       (np.arange(w) - w // 2) % w)]
    maps = [np.sqrt(cd * cm), cd, d, np.sqrt(d * m), np.sqrt(cd * shifted),
            white_tophat(d, size=(5, 5), mode='reflect')]
    output = {}
    for arm, values in zip(ARMS[1:], maps):
        mask = keep if arm in ('deep_max', 'raw_two_layer') else eligible
        values = np.maximum(values, 0).copy()
        values[~mask] = 0
        score = float(np.max(values))
        # Flat-first tie rule, also intentionally index 0 for an all-zero map.
        index = int(np.flatnonzero(values.ravel() == score)[0])
        y, x = divmod(index, w)
        ring_kept = sum(int(keep[y + dy, x + dx]) for dy, dx in RING
                        if 0 <= y + dy < h and 0 <= x + dx < w)
        output[arm] = dict(score=score, index=index, eligible_count=int(mask.sum()),
                           deep=float(d[y, x]), mid=float(m[y, x]),
                           deep_closed=float(cd[y, x]), mid_closed=float(cm[y, x]),
                           ring_kept=ring_kept, ring_slots=16)
    return output


def linear_quantile(values, probability):
    values = sorted(float(x) for x in values)
    require(len(values) > 0 and 0 <= probability <= 1, 'quantile input')
    position = (len(values) - 1) * probability
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    return values[lo] + (position - lo) * (values[hi] - values[lo])


def decision(base_score, base_threshold, rescue_score=None, rescue_threshold=None):
    base = bool(base_score > base_threshold)
    trigger = False if rescue_score is None else bool(rescue_score > rescue_threshold)
    margin = base_score - base_threshold
    if rescue_score is not None:
        margin = max(margin, rescue_score - rescue_threshold)
    return base, trigger, bool(base or trigger), margin


def bootstrap(rows):
    """Sample integer source indices, carrying all 3 reference observations."""
    strata = []
    for cls in CLASSES:
        for label in (0, 1):
            ids = sorted({r['id'] for r in rows if r['class_name'] == cls and r['label'] == label})
            require(len(ids) == 32, 'bootstrap 32 original sources per stratum')
            values = []
            for ident in ids:
                rr = [r for r in rows if r['id'] == ident]
                require(len(rr) == 3 and {r['seed'] for r in rr} == {0, 1, 2}, 'bootstrap pairing')
                values.append([sum(int(r['changed'] and r['label'] == 1) for r in rr),
                               sum(int(r['changed'] and r['label'] == 0) for r in rr)])
            strata.append(np.asarray(values, dtype=np.int64))
    rng = np.random.default_rng(20261103)
    totals = np.zeros((2000, 2), dtype=np.int64)
    for sample in range(2000):
        for values in strata:
            indices = rng.integers(0, len(values), size=len(values))
            totals[sample] += values[indices].sum(axis=0)
    rates = totals / 192.0
    return [[linear_quantile(rates[:, col], p) for col in range(2)] for p in (.025, .975)]


def parse_csv(path):
    rows = list(csv.DictReader(Path(path).open()))
    ints = {'seed', 'label', 'witness_index', 'witness_ring_kept'}
    bools = {'baseline_alarm', 'rescue_trigger', 'alarm', 'changed', 'witness_hits_gt'}
    floats = {'score', 'threshold', 'joint_margin', 'witness_gt_fraction'}
    for r in rows:
        for k in ints:
            r[k] = int(r[k])
        for k in bools:
            require(r[k] in ('True', 'False'), 'CSV bool')
            r[k] = r[k] == 'True'
        for k in floats:
            r[k] = float(r[k])
    return rows


def audit(protocol_path, run_root, producer_path, output, seconds):
    require(not output.exists(), 'audit output must be new')
    output.mkdir(parents=True)
    a = Audit(seconds)
    try:
        protocol_hash = a.bind(protocol_path)
        p = read(protocol_path)
        a.check(p['status'] == 'FROZEN' and p['arms'] == ARMS
                and p['classes'] == CLASSES and p['seeds'] == SEEDS, 'frozen matrix')
        a.check(set(p['parent_sha256']) == PARENTS, 'parent contract')
        a.check(all(p['cost_cap'][k] == 0 for k in
                    ['new_encoder_forwards', 'new_NN_calls', 'training_updates', 'new_images']), 'cost scope')
        producer_hash = a.bind(producer_path, p['script_sha256'])
        a.bind(__file__)
        run = run_root / 'results'
        a.check(run.resolve() == Path(p['output_root']).resolve(), 'run identity')
        source = Path(p['source_run'])
        for name, h in p['parent_sha256'].items():
            a.bind(source / name, h)
        parent_seal = read(source / 'prediction_seal.json')
        for name, key in [('protocol.json', 'protocol_sha256'), ('cohort.json', 'cohort_sha256'),
                          ('predictions/manifest.json', 'manifest_sha256')]:
            a.check(parent_seal[key] == p['parent_sha256'][name], 'parent seal:' + name)
        a.check(parent_seal['gt_masks_decoded'] == 0, 'parent seal GT')
        cohort = read(source / 'cohort.json')
        sample = {r['id']: r for r in cohort['samples']}
        manifest = read(source / 'predictions/manifest.json')
        lookup = {(r['id'], r['seed']): r for r in manifest}
        a.check(len(manifest) == len(lookup) == 504 and len(sample) == 168, 'source dimensions')
        expected_keys = {(i, s) for i in sample for s in SEEDS}
        a.check(set(lookup) == expected_keys, 'source sample matrix')
        for r in manifest:
            s = sample[r['id']]
            a.check(all(r[k] == s[k] for k in ['image', 'class_name', 'role', 'label']), 'source identity')
        for cls in CLASSES:
            cal_ids = {i for i, r in sample.items() if r['class_name'] == cls and r['role'] == 'cal'}
            query_ids = {i for i, r in sample.items() if r['class_name'] == cls and r['role'] == 'query'}
            a.check(len(cal_ids) == 20 and len(query_ids) == 64 and not cal_ids & query_ids, 'roles disjoint')
            a.check(all(sample[i]['label'] == 0 for i in cal_ids), 'normal-only calibration')
            a.check(all(sum(sample[i]['label'] == y for i in query_ids) == 32 for y in (0, 1)), 'balanced query sources')
        seal_hash = a.bind(run / 'prediction_seal.json')
        seal = read(run / 'prediction_seal.json')
        a.check(seal['status'] == 'SEALED_PRE_EVALUATION' and seal['records'] == 504, 'new seal status')
        a.check(seal['protocol_sha256'] == protocol_hash and seal['script_sha256'] == producer_hash, 'new seal code/protocol')
        a.check(all(seal[k] == 0 for k in ['new_encoder_forwards', 'nearest_neighbor_calls', 'GT_decodes', 'fit_images', 'additional_normal_images']), 'new seal scope')
        a.bind(run / 'predictions.json', seal['predictions_sha256'])
        saved = read(run / 'predictions.json')
        saved_index = {(r['id'], r['seed']): r for r in saved}
        a.check(len(saved) == len(saved_index) == 504 and set(saved_index) == expected_keys, 'new prediction matrix')
        expected_order = sorted(manifest, key=lambda r: (r['role'] != 'cal', r['class_name'], r['seed'], r['id']))
        a.check([(r['id'], r['seed']) for r in saved] == [(r['id'], r['seed']) for r in expected_order], 'calibration first order')
        expected_bound = {str(source / 'predictions' / r['file']): r['sha256'] for r in manifest}
        a.equal(seal['input_sha256'], expected_bound, 'sealed source NPZ set')
        predicted = {}
        eligible_zero = zero_statistic = 0
        for row in expected_order:
            key = row['id'], row['seed']
            path = source / 'predictions' / row['file']
            a.bind(path, row['sha256'])
            with np.load(path, allow_pickle=False) as z:
                grids = z['grid_scores'].copy()
                keep = z['keep'].copy()
                hw = z['grid_hw'].tolist()
                original = float(z['image_scores'][0])
                a.check(grids.shape[1:] == tuple(hw) and keep.dtype == np.bool_
                        and keep.size == grids[0].size, 'source geometry')
                a.check(np.all(grids.reshape(5, -1)[:, ~keep.ravel()] == 0), 'masked maps zero')
                official = float(np.sum(np.sort(grids[0].ravel())[-max(1, grids[0].size // 100):], dtype=np.float64)
                                 / max(1, grids[0].size // 100))
                a.equal(original, official, 'official top1 readout')
                stats = independent_statistics(grids, keep)
            expected = dict(id=row['id'], image=row['image'], class_name=row['class_name'], seed=row['seed'],
                            role=row['role'], official_score=official, statistics=stats,
                            grid_hw=hw, source_prediction=row['file'])
            a.equal(saved_index[key], expected, 'prediction:' + str(key))
            predicted[key] = expected
            eligible_zero += sum(v['eligible_count'] == 0 for v in stats.values())
            zero_statistic += sum(v['score'] == 0 for v in stats.values())
        # Only now read GT-derived diagnostic fractions, after the sealed scores.
        evaluation = run / 'evaluation'
        eval_receipt_hash = a.bind(evaluation / 'receipt.json')
        er = read(evaluation / 'receipt.json')
        a.check(er['status'] == 'COMPLETE' and er['protocol_sha256'] == protocol_hash
                and er['prediction_seal_sha256'] == seal_hash, 'evaluation lineage')
        a.check(er['new_encoder_forwards'] == er['nearest_neighbor_calls'] == 0 and er['pixel_maps'] == 'unchanged', 'evaluation scope')
        a.check(set(er['outputs']) == {'per_image.csv', 'thresholds.json', 'summary.json'}, 'evaluation output inventory')
        for name, h in er['outputs'].items():
            a.bind(evaluation / name, h)
        thresholds = {}
        threshold_rows = []
        for cls in CLASSES:
            for seed in SEEDS:
                cal = [predicted[k] for k in expected_keys if sample[k[0]]['class_name'] == cls
                       and k[1] == seed and sample[k[0]]['role'] == 'cal']
                cal.sort(key=lambda r: r['id'])
                a.check(len(cal) == 20, '20 threshold values')
                for arm in ARMS:
                    vals = [r['official_score'] if arm == 'official' else r['statistics'][arm]['score'] for r in cal]
                    tau = linear_quantile(vals, .95) if arm == 'official' else max(vals)
                    thresholds[cls, seed, arm] = tau
                    if arm != 'official':
                        a.check(not any(v > tau for v in vals), 'max20 calibration no strict rescue')
                    threshold_rows.append(dict(class_name=cls, seed=seed, arm=arm, threshold=tau,
                        rule='linear_q95' if arm == 'official' else 'strict_max20',
                        maxima_ids=[r['id'] for r, v in zip(cal, vals) if v == max(vals)]))
        a.equal(read(evaluation / 'thresholds.json'), threshold_rows, 'thresholds')
        spatial = Path(p['spatial_run'])
        a.bind(spatial / 'receipt.json', p['spatial_receipt_sha256'])
        spatial_receipt = read(spatial / 'receipt.json')
        gt_cache = {}
        expected_rows = []
        original_eval = list(csv.DictReader((source / 'evaluation/per_image.csv').open()))
        original_eval = {(r['id'], int(r['seed'])): r for r in original_eval if r['arm'] == 'official'}
        for row in expected_order:
            if row['role'] != 'query':
                continue
            ident, seed, cls, y = row['id'], row['seed'], row['class_name'], int(row['label'])
            r = predicted[ident, seed]
            old = original_eval[ident, seed]
            a.equal(float(old['image_score']), r['official_score'], 'old official score')
            a.equal(float(old['image_threshold_cal20_q95_linear']), thresholds[cls, seed, 'official'], 'old official q95')
            if ident not in gt_cache:
                file = 'arrays/' + cls + ('_A_' if y else '_N_') + Path(row['image']).stem + '.npz'
                a.bind(spatial / file, spatial_receipt['output_sha256'][file])
                with np.load(spatial / file, allow_pickle=False) as z:
                    gt_cache[ident] = [z['gt_fraction_' + str(s)].copy() for s in SEEDS]
            frac = gt_cache[ident][seed]
            a.check(frac.shape == tuple(r['grid_hw']) and np.isfinite(frac).all()
                    and np.min(frac) >= 0 and np.max(frac) <= 1 + 1e-6, 'inherited raw GT fraction')
            if y == 0:
                a.check(not np.any(frac), 'normal GT zero')
            for arm in ARMS:
                stat = None if arm == 'official' else r['statistics'][arm]
                score = r['official_score'] if stat is None else stat['score']
                tau = thresholds[cls, seed, arm]
                base, trigger, alarm, margin = decision(r['official_score'], thresholds[cls, seed, 'official'],
                                                       None if stat is None else score, None if stat is None else tau)
                a.check(base == (old['image_alarm'] == 'True'), 'old official alarm')
                a.check(not base or alarm, 'OR preserves every old alarm')
                idx = -1 if stat is None else stat['index']
                witness = 0.0 if stat is None else float(frac.ravel()[idx])
                expected_rows.append(dict(id=ident, class_name=cls, seed=seed, label=y, arm=arm,
                    score=score, threshold=tau, baseline_alarm=base, rescue_trigger=trigger, alarm=alarm,
                    joint_margin=margin, changed=alarm != base, witness_index=idx,
                    witness_gt_fraction=witness, witness_hits_gt=bool(witness > 0),
                    witness_ring_kept=-1 if stat is None else stat['ring_kept']))
        actual_rows = parse_csv(evaluation / 'per_image.csv')
        a.check(len(actual_rows) == 384 * 7, '2688 evaluation rows')
        a.equal(actual_rows, expected_rows, 'every evaluation record')
        summaries, groups = [], []
        for arm in ARMS:
            rr = [r for r in expected_rows if r['arm'] == arm]
            rescued = [r for r in rr if r['changed'] and r['label'] == 1]
            new_fp = [r for r in rr if r['changed'] and r['label'] == 0]
            summary = dict(arm=arm, FP=sum(r['alarm'] and r['label'] == 0 for r in rr),
                FN=sum(not r['alarm'] and r['label'] == 1 for r in rr), rescued_FN=len(rescued),
                new_FP=len(new_fp), new_FN=sum(r['baseline_alarm'] and not r['alarm'] and r['label'] == 1 for r in rr),
                rescued_unique=sorted({r['id'] for r in rescued}), new_FP_unique=sorted({r['id'] for r in new_fp}),
                rescue_witness_hits=sum(r['witness_hits_gt'] for r in rescued),
                pixel_map_change='NONE; original official dense maps retained exactly',
                pilot_empirical_pass=None if arm == 'official' else bool(rescued and not new_fp),
                paired_source_bootstrap95_recall_gain_FPR_increase=bootstrap(rr))
            summaries.append(summary)
            for cls in CLASSES:
                for seed in SEEDS:
                    sub = [r for r in rr if r['class_name'] == cls and r['seed'] == seed]
                    groups.append(dict(arm=arm, class_name=cls, seed=seed,
                        FP=sum(r['alarm'] and r['label'] == 0 for r in sub), FN=sum(not r['alarm'] and r['label'] == 1 for r in sub),
                        rescued_FN=sum(r['changed'] and r['label'] == 1 for r in sub), new_FP=sum(r['changed'] and r['label'] == 0 for r in sub)))
        a.check(summaries[0]['FP'] == 4 and summaries[0]['FN'] == 51, 'baseline 4FP51FN')
        actual_summary = read(evaluation / 'summary.json')
        a.equal(actual_summary['arms'], summaries, 'summaries plus2000 source bootstrap')
        a.equal(actual_summary['groups'], groups, 'all42 class-seed groups')
        candidate_set = {(r['id'], r['seed']) for r in expected_rows
                         if r['arm'] == 'c2pr' and r['changed'] and r['label'] == 1}
        contrasts = {}
        for arm in ARMS[2:]:
            control = {(r['id'], r['seed']) for r in expected_rows if r['arm'] == arm and r['changed'] and r['label'] == 1}
            contrasts[arm] = dict(candidate_only=[list(x) for x in sorted(candidate_set - control)],
                                 control_only=[list(x) for x in sorted(control - candidate_set)])
        a.equal(actual_summary['pairwise_rescue_sets'], contrasts, 'pairwise rescue identities')
        candidate = summaries[1]
        decision_text = 'EMPIRICAL_PASS_REQUIRES_CONFIRMATION' if candidate['pilot_empirical_pass'] else 'NO_GO_FIXED_RECIPE'
        safe = [r for r in summaries[2:] if r['new_FP'] == 0]
        mechanism = 'PRELIMINARY_INCREMENT_OVER_SAFE_CONTROLS_NOT_CONFIRMATION' if (
            candidate['pilot_empirical_pass'] and safe
            and all(candidate['rescued_FN'] > r['rescued_FN'] for r in safe)) else 'NOT_ESTABLISHED'
        a.equal(actual_summary['decision'], decision_text, 'fixed decision')
        a.equal(actual_summary['mechanism_status'], mechanism, 'fixed mechanism rule')
        a.check(actual_summary['candidate'] == 'c2pr' and actual_summary['status'] == 'COMPLETE_DEVELOPMENT_SCREEN'
                and actual_summary['new_encoder_forwards'] == actual_summary['nearest_neighbor_calls'] == 0, 'summary scope')
        a.finish_hashes()
        shutil.copyfile(__file__, output / 'audit_source.py')
        receipt = dict(schema='closed-peak-rescue-independent-audit-v1', status='PASS',
            auditor_sha256=sha(__file__), producer_sha256=producer_hash, protocol_sha256=protocol_hash,
            prediction_seal_sha256=seal_hash, evaluation_receipt_sha256=eval_receipt_hash,
            checks_passed=a.checks, numeric_values_compared=a.numbers, max_numeric_difference=a.max_error,
            max_numeric_difference_field=a.max_error_field, input_sha256=a.hashes,
            counts=dict(source_prediction_records=504, transformed_statistics=504 * 6, calibration_records=120,
                        query_records=384, evaluated_arm_records=2688, unique_query_sources=128,
                        unique_calibration_sources=40, inherited_GT_fraction_files=128,
                        threshold_groups=42, summary_groups=42, bootstrap_draws_per_arm=2000,
                        zero_statistic_records=zero_statistic, empty_eligible_records=eligible_zero),
            independently_recomputed_arms=summaries, decision=decision_text, mechanism_status=mechanism,
            independent_ring='Explicit16 shifted arrays with infinite exterior; no maximum_filter or producer import.',
            top_hat_limit='Same declared SciPy white_tophat(size5, reflect) primitive; not an independent morphology implementation.',
            witness_limit='Reuses hash-pinned post-seal raw display-grid GT fractions, including legacy float overshoot tolerance1e-6; no raw mask decode or receptive-field claim.',
            zero_witness_limit='All-zero statistic keeps flat index0 by frozen argmax rule; witness there is not evidence for a rescue because strict max20 cannot be exceeded by zero.',
            scientific_limit='Historical development screen; empirical zero-FP bootstrap is not a population bound; OR preserves TP by construction; no novelty or mechanism confirmation.',
            new_encoder_forwards=0, nearest_neighbor_calls=0, native_GT_decodes=0, RGB_decodes=0,
            cpu_threads=2, elapsed_seconds=time.monotonic() - a.started,
            versions=dict(numpy=np.__version__, scipy=scipy.__version__))
        write(output / 'receipt.json', receipt)
        return receipt
    except Exception as error:
        write(output / 'failure.json', dict(status='FAILED', error=repr(error), traceback=traceback.format_exc(),
            checks_completed=a.checks, input_sha256=a.hashes, auditor_sha256=sha(__file__),
            new_encoder_forwards=0, nearest_neighbor_calls=0, RGB_decodes=0, native_GT_decodes=0))
        raise


def selftest():
    a = Audit(60)
    def pack(d, m=None):
        m = d if m is None else m
        return np.stack([d, (d + m) / 2, d, d, d])
    def stat(d, m=None, keep=None):
        return independent_statistics(pack(d, m), np.ones_like(d, dtype=bool) if keep is None else keep)
    d = np.zeros((9, 11)); d[4, 5] = 1
    a.equal(stat(d)['c2pr']['score'], 1.0, 'isolated two-layer peak')
    a.equal(stat(d)['c2pr']['index'], 49, 'flat witness')
    a.equal(stat(d)['c2pr']['ring_kept'], 16, 'full ring16')
    m = d * .25
    a.equal(stat(d, m)['c2pr']['score'], .5, 'geometric joint')
    a.equal(stat(d, m)['shifted_closed']['score'], 0.0, 'half-grid mismatch')
    ridge = np.zeros((9, 11)); ridge[:, 5] = 1
    a.equal(stat(ridge)['deep_closed']['score'], 0.0, 'ridge rejected')
    a.equal(stat(np.ones((9, 11)))['c2pr']['score'], 0.0, 'plateau rejected')
    boundary = np.zeros((9, 11)); boundary[0, 0] = 1
    a.equal(stat(boundary)['deep_closed']['score'], 0.0, 'incomplete ring rejected')
    a.equal(stat(boundary)['deep_max']['score'], 1.0, 'raw boundary retained')
    zero = stat(d, keep=np.zeros_like(d, dtype=bool))
    a.equal(zero['c2pr']['score'], 0.0, 'empty support')
    a.equal(zero['c2pr']['index'], 0, 'zero flat tie')
    a.equal(zero['c2pr']['ring_kept'], 0, 'empty ring count')
    tied = np.zeros((9, 11)); tied[3, 3] = tied[5, 7] = 1
    a.equal(stat(tied)['deep_max']['index'], 36, 'first maximum tie')
    keep = np.ones_like(d, bool); keep[2, 5] = False
    a.equal(stat(d, keep=keep)['c2pr']['ring_kept'], 15, 'unkept ring disclosed')
    a.equal(stat(d, keep=keep)['c2pr']['score'], 1.0, 'ring not all-kept eligibility')
    for shape in [(1, 1), (2, 3), (4, 4)]:
        a.equal(stat(np.ones(shape))['deep_closed']['score'], 0.0, 'small grid zero eligibility')
    for seed in range(3):
        rng = np.random.default_rng(seed)
        z = rng.random((7, 8))
        oracle = np.empty_like(z)
        for y in range(7):
            for x in range(8):
                oracle[y, x] = max(z[y + dy, x + dx] if 0 <= y + dy < 7 and 0 <= x + dx < 8 else np.inf
                                   for dy, dx in RING)
        a.check(np.array_equal(oracle, ring_maximum(z)), 'ring shift versus nested loop')
    a.equal(linear_quantile(range(20), .95), 18.05, 'manual linear q95')
    a.equal(decision(.4, .5, 1, 1), (False, False, False, 0.0), 'strict equality no rescue')
    a.equal(decision(.6, .5, 0, 0), (True, False, True, .1), 'retain baseline TP')
    a.equal(decision(.4, .5, 1.1, 1), (False, True, True, .1), 'OR rescue')
    rejected = 0
    for grids, k in [(np.ones((4, 9, 11)), keep), (pack(d * np.nan), keep),
                     (pack(d, -np.ones_like(d)), keep), (pack(d), keep.astype(float)),
                     (pack(d), np.ones(3, bool)), (pack(d * 3), keep)]:
        try:
            independent_statistics(grids, k)
        except AssertionError:
            rejected += 1
    a.check(rejected == 6, 'malformed array rejection')
    # Source-paired bootstrap zero and constant effects exercise both denominators.
    rows = []
    for cls in CLASSES:
        for label in (0, 1):
            for i in range(32):
                for seed in SEEDS:
                    rows.append(dict(id=f'{cls}/{label}/{i:03}', class_name=cls, label=label,
                                     seed=seed, changed=True))
    a.equal(bootstrap(rows), [[1.0, 1.0], [1.0, 1.0]], 'paired bootstrap denominator192')
    for r in rows:
        r['changed'] = False
    a.equal(bootstrap(rows), [[0.0, 0.0], [0.0, 0.0]], 'zero empirical bootstrap')
    # A nonconstant source fixture checks the declared RNG order against direct
    # string-ID draws; constant-effect fixtures alone cannot detect mispairing.
    for r in rows:
        ident = int(r['id'].rsplit('/', 1)[1])
        r['changed'] = bool((ident + r['label'] + r['seed']) % 5 == 0)
    rng = np.random.default_rng(20261103)
    strata = [sorted({r['id'] for r in rows if r['class_name'] == c and r['label'] == y})
              for c in CLASSES for y in (0, 1)]
    effect = {ident: [sum(int(r['changed'] and r['label'] == y) for r in rows if r['id'] == ident)
                      for y in (1, 0)] for ids in strata for ident in ids}
    reference = []
    for _ in range(2000):
        drawn = [ident for ids in strata for ident in rng.choice(ids, len(ids), replace=True)]
        reference.append([sum(effect[ident][j] for ident in drawn) / 192 for j in range(2)])
    ref_ci = np.quantile(reference, [.025, .975], axis=0).tolist()
    a.equal(bootstrap(rows), ref_ci, 'nonconstant paired RNG contract')
    return dict(status='PASS', checks=a.checks, rejected_inputs=rejected,
                new_encoder_forwards=0, nearest_neighbor_calls=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--producer', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cpu-seconds', type=int, default=900)
    args = parser.parse_args()
    if args.selftest:
        result = selftest()
    else:
        require(all([args.protocol, args.run_root, args.producer, args.output]), 'all audit paths are required')
        require(0 < args.cpu_seconds <= 900, 'audit budget maximum900 seconds')
        result = audit(args.protocol, args.run_root, args.producer, args.output, args.cpu_seconds)
        result = {k: result[k] for k in ['status', 'checks_passed', 'numeric_values_compared',
                                       'max_numeric_difference', 'decision', 'mechanism_status']}
    print(json.dumps(result, sort_keys=True))
