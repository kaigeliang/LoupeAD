"""Independent D040 audit of frozen D039 cross-model scores and evaluation.

Does not import the new core, runner, evaluator, or their gate functions.
All exports are checked before labels are read.  The soft-score oracle uses
max + log1p(exp(-abs(delta))) rather than the implementation's logaddexp.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import math
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/course_p3_crossmodel_v1'
OLD = ROOT / 'research/outputs/course_p3_readout_v1'
HOT = ROOT / 'research/outputs/course_p3_hotspot_v1'
BASE = ROOT / 'research/outputs/course_p1p2'
AC = 'ac_common448'
ADS = tuple(f'ad_common448_k4_s{x}' for x in (17, 29, 43))
SPLITS = ('primary', *(f'{i:02}' for i in range(16)))
BASE_ARMS = ('B1', 'B2', 'B3', 'B4', 'P')
ARMS = tuple(f'{host}_{arm}' for host in ('AC', 'AD') for arm in BASE_ARMS) + ('E_mean', 'E_max', 'E_soft')
NEW_ARMS = ('E_mean', 'E_max', 'E_soft')
METRICS = ('image_auroc', 'image_ap', 'fpr', 'recall', 'micro_fpr')
TOL = 2e-11


def read(path):
    path = Path(path)
    with gzip.open(path, 'rt') if path.suffix == '.gz' else path.open() as handle:
        return json.load(handle)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(actual, expected, detail, tol=TOL):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), detail
    error = float(np.max(np.abs(a - b))) if a.size else 0.
    assert np.allclose(a, b, rtol=2e-13, atol=tol), (detail, error)
    return error


def fit_scale(values, alignment=False):
    values = np.asarray(values, dtype=np.float64)
    assert values.shape == (50,) and np.isfinite(values).all()
    # Explicit linear order-statistic interpolation is independent of the
    # production implementation's np.quantile call.
    ordered = np.sort(values)
    def q(probability):
        pos = 49 * probability
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))
    median, iqr = q(.5), q(.75) - q(.25)
    floor = 1e-6 * max(1., float(np.abs(values).max()))
    if alignment:
        assert iqr > floor, ('DEGENERATE_NORMAL_SCALE', iqr, floor)
    return dict(median=median, iqr=iqr, floor=floor,
                scale=iqr if alignment else max(iqr, floor))


def expert(rows, normal_fit):
    ids = {r['image']: i for i, r in enumerate(rows)}
    idx = [ids[image] for image in normal_fit]
    global_score = np.array([r['global_score'] for r in rows])
    local_max = np.array([r['local_max'] for r in rows])
    top1 = np.array([r['top1'] for r in rows])
    gf, lf = fit_scale(global_score[idx]), fit_scale(local_max[idx])
    zg = (global_score - gf['median']) / gf['scale']
    zl = (local_max - lf['median']) / lf['scale']
    p = np.maximum(zg, zl)
    alignment = fit_scale(p[idx], alignment=True)
    u = (p - alignment['median']) / alignment['scale']
    return dict(B1=global_score, B2=local_max, B3=top1, B4=(zg + zl) / 2, P=p), u, alignment


def fusion(ua, ud):
    maximum = np.maximum(ua, ud)
    soft = maximum + np.log1p(np.exp(-np.abs(ua - ud))) - math.log(2.)
    assert np.isfinite(soft).all()
    assert np.all(soft <= maximum + TOL)
    assert np.all(soft >= maximum - math.log(2.) - TOL)
    return dict(E_mean=(ua + ud) / 2, E_max=maximum, E_soft=soft)


def metric(y, score, decision):
    y = np.asarray(y, dtype=bool)
    decision = np.asarray(decision, dtype=bool)
    return dict(image_auroc=float(roc_auc_score(y, score)),
                image_ap=float(average_precision_score(y, score)),
                fpr=float(decision[~y].mean()), recall=float(decision[y].mean()),
                TP=int((decision & y).sum()), FP=int((decision & ~y).sum()),
                FN=int((~decision & y).sum()), TN=int((~decision & ~y).sum()))


def rates_gate(means, class_rows, arm):
    a, b = means[arm], means['AD_P']
    delta = {m: a[m] - b[m] for m in METRICS}
    point = (delta['recall'] >= .03 - 1e-12 and delta['fpr'] <= 1e-12
             and delta['micro_fpr'] <= 1e-12 and a['FP'] <= b['FP']
             and delta['image_auroc'] >= .005 - 1e-12
             and delta['image_ap'] >= -1e-12)
    seed_ok = all(class_rows[cid]['macro'][arm]['recall'] >=
                  class_rows[cid]['macro']['AD_P']['recall'] - 1e-12 for cid in ADS)
    class_ok = all(class_rows[cid]['classes'][cls][arm]['fpr'] -
                   class_rows[cid]['classes'][cls]['AD_P']['fpr'] <= .05 + 1e-12
                   for cid in ADS for cls in class_rows[cid]['classes'])
    return dict(point_gate=bool(point and seed_ok and class_ok),
                metrics_gate=bool(point), seed_gate=bool(seed_ok), class_gate=bool(class_ok),
                delta=delta)


def verify_exports(output):
    protocol = read(output / 'execution_protocol.json')
    for name, expected in protocol['source_sha256'].items():
        assert sha(ROOT / name) == expected, ('Frozen source changed', name)
    score_receipt = read(output / 'score_receipt.json')
    assert set(score_receipt['scores_sha256']) == set(SPLITS)
    assert set(score_receipt['parameters_sha256']) == set(SPLITS)
    for split in SPLITS:
        assert sha(output / f'scores/{split}.json.gz') == score_receipt['scores_sha256'][split]
        assert sha(output / f'parameters/{split}.json') == score_receipt['parameters_sha256'][split]
    return protocol, score_receipt


def run(output, scores_only=False):
    protocol, score_receipt = verify_exports(output)
    features = read(OLD / 'scalar_features.json.gz')
    source = {(r['configuration'], r['image']): r for r in features}
    assert len(source) == len(features) == 6240
    normal_splits = read(HOT / 'normal_splits.json')
    assert tuple(normal_splits) == SPLITS
    if (output / 'normal_splits.json').exists():
        assert read(output / 'normal_splits.json') == normal_splits
    # No test labels are read until every new score/parameter hash has passed.
    manifest = read(BASE / 'manifest.json')
    sample = {r['image']: r for r in manifest['samples']}
    classes = list(manifest['classes'])
    ids_by_class = {cls: sorted(r['image'] for r in manifest['samples']
                              if r['role'] == 'test' and r['class_name'] == cls) for cls in classes}
    assert sum(map(len, ids_by_class.values())) == 960
    eval_per_class = {}
    evaluation_hashes = {}
    if not scores_only:
        evaluation_receipt = read(output / 'evaluation_receipt.json')
        for name, expected in evaluation_receipt['output_sha256'].items():
            assert sha(output / name) == expected, ('Changed evaluation artifact', name)
            evaluation_hashes[name] = expected
        with (output / 'per_class.csv').open() as handle:
            for r in csv.DictReader(handle):
                k = tuple(r[x] for x in ('split_id', 'configuration', 'class_name', 'arm'))
                assert k not in eval_per_class
                eval_per_class[k] = r
        published_macro = read(output / 'macro.json')
    counts = dict(score_values=0, decisions=0, thresholds=0, old_control_score_decisions=0,
                  original_AD_map_references=0, AC_map_references=0, class_arm_metrics=0,
                  normal_split_classes=0, expert_alignments=0)
    max_errors = dict(score=0., threshold=0., alignment=0., metrics=0., ci=0.)
    close_to_threshold = 0
    all_gates = {arm: {} for arm in NEW_ARMS}
    primary_rows = None
    primary_class = None
    for split in SPLITS:
        rows = read(output / f'scores/{split}.json.gz')
        params = read(output / f'parameters/{split}.json')
        index = {(r['configuration'], r['image']): r for r in rows}
        assert len(rows) == len(index) == 4680
        old_path = OLD / 'scores.json.gz' if split == 'primary' else HOT / f'stability/scores/{split}.json.gz'
        old_param = OLD / 'parameters.json' if split == 'primary' else HOT / f'stability/parameters/{split}.json'
        previous = {(r['configuration'], r['image']): r for r in read(old_path)}
        old_params = read(old_param)
        group_metrics = {cid: {'classes': {}, 'macro': {}} for cid in ADS}
        for cid in ADS:
            for cls in classes:
                group = normal_splits[split][cls]
                normal_fit = group['normal_fit']
                normal_threshold = group['normal_threshold']
                assert len(set(normal_fit)) == len(set(normal_threshold)) == 50
                assert not set(normal_fit) & set(normal_threshold)
                assert set(normal_fit + normal_threshold) == set(manifest['classes'][cls]['calibration'])
                assert all(sample[x]['role'] == 'calibration' and sample[x]['label'] == 0
                           for x in normal_fit + normal_threshold)
                counts['normal_split_classes'] += 1
                ids = sorted(r['image'] for r in features if r['configuration'] == cid and r['class_name'] == cls)
                assert len(ids) == 100 + len(ids_by_class[cls])
                aa = [source[AC, image] for image in ids]
                dd = [source[cid, image] for image in ids]
                a, ua, af = expert(aa, normal_fit)
                d, ud, df = expert(dd, normal_fit)
                proposed = {**{f'AC_{arm}': value for arm, value in a.items()},
                            **{f'AD_{arm}': value for arm, value in d.items()}, **fusion(ua, ud)}
                par = params[cid][cls]
                assert par['normal_fit'] == normal_fit and par['normal_threshold'] == normal_threshold
                assert set(par['thresholds']) == set(ARMS)
                for host, old_cid, alignment in [('AC', AC, af), ('AD', cid, df)]:
                    assert par['experts'][host]['fit'] == old_params[old_cid][cls]['fit']
                    for key in ('median', 'iqr', 'floor'):
                        max_errors['alignment'] = max(max_errors['alignment'], close(
                            par['experts'][host]['alignment'][key], alignment[key], (split, cid, cls, host, key)))
                    counts['expert_alignments'] += 1
                threshold_idx = [ids.index(image) for image in normal_threshold]
                ordered_rows = [index[cid, image] for image in ids]
                for row in ordered_rows:
                    assert 'label' not in row and set(row['scores']) == set(ARMS) and set(row['decisions']) == set(ARMS)
                close([row['u_ac'] for row in ordered_rows], ua, (split, cid, cls, 'u_ac'))
                close([row['u_ad'] for row in ordered_rows], ud, (split, cid, cls, 'u_ad'))
                for arm in ARMS:
                    tau = float(np.sort(proposed[arm][threshold_idx])[48])
                    actual_tau = par['thresholds'][arm]
                    max_errors['threshold'] = max(max_errors['threshold'], close(actual_tau, tau, (split, cid, cls, arm, 'tau')))
                    counts['thresholds'] += 1
                    if arm.startswith(('AC_', 'AD_')):
                        host, old_arm = arm.split('_')
                        old_cid = AC if host == 'AC' else cid
                        assert actual_tau == old_params[old_cid][cls]['thresholds'][old_arm]
                    actual_scores = np.array([r['scores'][arm] for r in ordered_rows])
                    actual_decisions = np.array([r['decisions'][arm] for r in ordered_rows])
                    assert np.isin(actual_decisions, [0, 1]).all()
                    max_errors['score'] = max(max_errors['score'], close(actual_scores, proposed[arm], (split, cid, cls, arm)))
                    assert np.array_equal(actual_decisions, actual_scores > actual_tau)
                    away_from_tie = np.abs(proposed[arm] - tau) > TOL
                    assert np.array_equal(actual_decisions[away_from_tie], proposed[arm][away_from_tie] > tau)
                    close_to_threshold += int((~away_from_tie).sum())
                    counts['score_values'] += len(ids)
                    counts['decisions'] += len(ids)
                    if arm.startswith(('AC_', 'AD_')):
                        assert np.array_equal(actual_scores, [previous[old_cid, image]['scores'][old_arm] for image in ids])
                        assert np.array_equal(actual_decisions, [previous[old_cid, image]['decisions'][old_arm] for image in ids])
                        counts['old_control_score_decisions'] += len(ids)
                for image in ids:
                    r = index[cid, image]
                    assert r['ac_configuration'] == AC
                    assert r['map_sha256'] == source[cid, image]['map_sha256']
                    assert r['ac_map_sha256'] == source[AC, image]['map_sha256']
                    assert (r['role'], r['class_name']) == (sample[image]['role'], cls)
                    counts['original_AD_map_references'] += 1
                    counts['AC_map_references'] += 1
                class_result = {}
                for arm in ARMS:
                    block = [index[cid, image] for image in ids_by_class[cls]]
                    value = metric([sample[r['image']]['label'] for r in block],
                                   [r['scores'][arm] for r in block], [r['decisions'][arm] for r in block])
                    class_result[arm] = value
                    if not scores_only:
                        observed = eval_per_class[split, cid, cls, arm]
                        close(float(observed['threshold']), par['thresholds'][arm], 'evaluation threshold')
                        for key in value:
                            max_errors['metrics'] = max(max_errors['metrics'], close(float(observed[key]), value[key], (split, cid, cls, arm, key)))
                        counts['class_arm_metrics'] += 1
                group_metrics[cid]['classes'][cls] = class_result
            for arm in ARMS:
                parts = [group_metrics[cid]['classes'][cls][arm] for cls in classes]
                mac = {m: float(np.mean([x[m] for x in parts])) for m in METRICS if m != 'micro_fpr'}
                mac.update({k: sum(x[k] for x in parts) for k in ('TP', 'FP', 'FN', 'TN')})
                mac['micro_fpr'] = mac['FP'] / (mac['FP'] + mac['TN'])
                group_metrics[cid]['macro'][arm] = mac
                if not scores_only:
                    for key, value in mac.items():
                        max_errors['metrics'] = max(max_errors['metrics'], close(published_macro[split][cid][arm][key], value, (split, cid, arm, key)))
        mean = {}
        for arm in ARMS:
            parts = [group_metrics[cid]['macro'][arm] for cid in ADS]
            mean[arm] = {m: float(np.mean([x[m] for x in parts])) for m in METRICS}
            mean[arm].update({k: sum(x[k] for x in parts) for k in ('TP', 'FP', 'FN', 'TN')})
            if not scores_only:
                for key, value in mean[arm].items():
                    max_errors['metrics'] = max(max_errors['metrics'], close(published_macro[split]['ad_k4_mean'][arm][key], value, (split, 'mean', arm, key)))
        for arm in NEW_ARMS:
            all_gates[arm][split] = rates_gate(mean, group_metrics, arm)
        if split == 'primary':
            primary_rows, primary_class = index, group_metrics
        print(f'Independent audit: {split} scores, thresholds, controls and metrics PASS', flush=True)
    assert counts['score_values'] == 17 * 4680 * 13
    assert counts['thresholds'] == 17 * 3 * 6 * 13
    if not scores_only:
        assert counts['class_arm_metrics'] == len(eval_per_class) == 3978
        ci, bootstrap_checks = verify_bootstrap(output, manifest, primary_rows)
        max_errors['ci'] = bootstrap_checks.pop('maximum_ci_error')
        gates = read(output / 'gates.json')
        for arm in NEW_ARMS:
            actual = gates['arms'][arm]
            for split in SPLITS:
                assert actual['by_split'][split]['point_gate'] == all_gates[arm][split]['point_gate'], (arm, split, 'point gate')
            count = sum(all_gates[arm][split]['point_gate'] for split in SPLITS[1:])
            assert actual['sensitivity_pass_count'] == count
            checks = {'recall_ci95_low_positive': ci[arm]['recall'][0] > 0.,
                      'macro_fpr_ci95_high_le_1pp': ci[arm]['fpr'][1] <= .01 + 1e-12,
                      'micro_fpr_ci95_high_le_1pp': ci[arm]['micro_fpr'][1] <= .01 + 1e-12}
            assert actual['primary_ci_checks'] == checks
            statistical = all_gates[arm]['primary']['point_gate'] and all(checks.values()) and count >= 12
            assert actual['statistical_gate_met'] == bool(statistical), (arm, 'statistical gate')
            all_gates[arm].update(sensitivity_pass_count=count, primary_ci_checks=checks,
                                  statistical_gate_met=bool(statistical))
        eligible = all_gates['E_soft']['statistical_gate_met']
        assert gates['gpu_audit_eligible_pending_independent_verification'] == eligible
        original = published_macro['primary']['ad_k4_mean']
        for control in ('E_mean', 'E_max'):
            difference = {m: original['E_soft'][m] - original[control][m] for m in METRICS}
            passed = (difference['recall'] >= .01 - 1e-12 and difference['fpr'] <= 1e-12
                      and difference['micro_fpr'] <= 1e-12 and difference['image_auroc'] >= -1e-12
                      and difference['image_ap'] >= -1e-12)
            assert gates['soft_mechanism']['comparisons'][control]['passed'] == bool(passed)
    else:
        bootstrap_checks, eligible = None, None
    verify_exports(output)
    for name, expected in evaluation_hashes.items():
        assert sha(output / name) == expected, ('Evaluation artifact changed during audit', name)
    result = dict(status='INDEPENDENT_VERIFICATION_PASS', stage='scores_only' if scores_only else 'scores_metrics_and_gates',
                  verifier_sha256=sha(Path(__file__)), protocol_sha256=sha(output / 'execution_protocol.json'),
                  score_receipt_sha256=sha(output / 'score_receipt.json'), counts=counts,
                  evaluation_receipt_sha256=sha(output / 'evaluation_receipt.json') if not scores_only else None,
                  evaluation_artifacts_sha256=evaluation_hashes,
                  maximum_absolute_errors=max_errors, near_threshold_oracle_comparisons=close_to_threshold,
                  threshold_boundary_note='All exported decisions checked with exact score > exported threshold. Independent alternate-formula ties within2e-11 are recorded rather than converted into spurious rounding failures.',
                  bootstrap=bootstrap_checks, independent_gate=all_gates,
                  gpu_audit_eligible=eligible, candidate_core_imported=False, new_model_forward=0,
                  original_maps='All new localization outputs reference exactly the original AD map hashes; no image-decision map zeroing.',
                  evidence_scope='Exposed development benchmark; verification establishes numerical correctness, not independent generalization.')
    name = 'independent_scores_verification.json' if scores_only else 'independent_verification.json'
    target = output / name
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if target.exists():
        assert target.read_text() == payload, ('Changed independent receipt', name)
    else:
        target.write_text(payload)
    print(json.dumps(dict(status=result['status'], counts=counts, gpu_audit_eligible=eligible,
                          maximum_absolute_errors=max_errors)), flush=True)


def verify_bootstrap(output, manifest, rows):
    """Rebuild exact shared draws and independently sum decisions for rate CIs."""
    artifact = read(output / 'bootstrap_weights.json.gz')
    assert artifact['seed'] == 20261022 and artifact['repetitions'] == 2000
    classes = list(manifest['classes'])
    assert artifact['class_order'] == classes
    samples = {r['image']: r for r in manifest['samples'] if r['role'] == 'test'}
    rng = np.random.default_rng(20261022)
    rate = {cid: {arm: {'recall': [], 'fpr': [], 'fp': []} for arm in ARMS} for cid in ADS}
    weights_count = 0
    for cls in classes:
        ids = sorted(image for image, r in samples.items() if r['class_name'] == cls)
        y = np.array([samples[image]['label'] for image in ids], dtype=bool)
        stored = artifact['classes'][cls]
        assert stored['image_ids'] == ids
        assert stored['labels'] == y.astype(int).tolist()
        w = np.zeros((2000, len(ids)), dtype=np.int64)
        for label in (False, True):
            idx = np.flatnonzero(y == label)
            w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=2000)
        assert np.array_equal(w, np.asarray(stored['weights']))
        assert np.all(w[:, y].sum(axis=1) == y.sum())
        assert np.all(w[:, ~y].sum(axis=1) == (~y).sum())
        weights_count += w.size
        for cid in ADS:
            for arm in ARMS:
                pred = np.array([rows[cid, image]['decisions'][arm] for image in ids])
                tp = (w[:, y] * pred[y]).sum(axis=1)
                fp = (w[:, ~y] * pred[~y]).sum(axis=1)
                rate[cid][arm]['recall'].append(tp / y.sum())
                rate[cid][arm]['fpr'].append(fp / (~y).sum())
                rate[cid][arm]['fp'].append(fp)
    computed = {}
    for cid in ADS:
        computed[cid] = {}
        for arm in ARMS:
            block = rate[cid][arm]
            computed[cid][arm] = dict(recall=np.mean(block['recall'], axis=0),
                                     fpr=np.mean(block['fpr'], axis=0),
                                     micro_fpr=np.sum(block['fp'], axis=0) / 360)
    computed['ad_k4_mean'] = {arm: {m: np.mean([computed[cid][arm][m] for cid in ADS], axis=0)
                                   for m in ('recall', 'fpr', 'micro_fpr')} for arm in ARMS}
    errors, checked, gate_ci = [], 0, {arm: {} for arm in NEW_ARMS}
    with (output / 'paired_deltas.csv').open() as handle:
        for row in csv.DictReader(handle):
            if row['metric'] not in ('recall', 'fpr', 'micro_fpr'):
                continue
            cid, arm, reference, metric_name = (row[k] for k in ('configuration', 'arm', 'comparator', 'metric'))
            draws = computed[cid][arm][metric_name] - computed[cid][reference][metric_name]
            lo, hi = np.quantile(draws, [.025, .975], method='linear')
            errors.append(close([float(row['ci95_low']), float(row['ci95_high'])], [lo, hi], (cid, arm, reference, metric_name, 'CI')))
            checked += 1
            if cid == 'ad_k4_mean' and arm in NEW_ARMS and reference == 'AD_P':
                gate_ci[arm][metric_name] = [float(lo), float(hi)]
    assert all(set(value) == {'recall', 'fpr', 'micro_fpr'} for value in gate_ci.values())
    return gate_ci, dict(shared_multinomial_cells_verified=weights_count, rate_confidence_intervals_verified=checked,
                         maximum_ci_error=max(errors), resampling_unit='image within class and normal/anomaly stratum; same weights for all seeds and arms',
                         repetitions=2000, seed=20261022, independent_images=960)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--scores-only', action='store_true')
    args = parser.parse_args()
    run(args.output.resolve(), args.scores_only)
