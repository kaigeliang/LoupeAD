"""Evaluate already-frozen P3 hotspot scores; never fit or select a method.

All score receipts for a stage are checked before loading the label manifest.
An existing complete evaluation can only be resumed if input/output hashes
still match. Partial or changed results are not overwritten.
"""

from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from research.course.p3_readout import CONFIGS, ARMS, METRICS, paired_weights, weighted_metrics

OUT = ROOT / 'research/outputs/course_p3_hotspot_v1'
OLD = ROOT / 'research/outputs/course_p3_readout_v1'
BASE = ROOT / 'research/outputs/course_p1p2'
SPATIAL_ARMS = (*ARMS, 'C', 'H')
SPATIAL_SPLITS = ('primary', '00', '01', '02', '03')
STABILITY_SPLITS = tuple(f'{i:02d}' for i in range(16))
COUNTS = ('TP', 'FP', 'FN', 'TN')


def read(path):
    return json.loads(Path(path).read_text())


def gzread(path):
    with gzip.open(path, 'rt') as handle:
        return json.load(handle)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csvread(path):
    with Path(path).open(newline='') as handle:
        return list(csv.DictReader(handle))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(temporary, path)


def csvwrite(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def fingerprint(paths):
    result = {}
    for path in paths:
        resolved = Path(path).resolve()
        try:
            key = str(resolved.relative_to(ROOT))
        except ValueError:
            key = str(resolved)
        result[key] = sha(path)
    return result


def check_frozen():
    protocol = read(OUT / 'execution_protocol.json')
    for path, digest in protocol['source_sha256'].items():
        assert sha(ROOT / path) == digest, ('Changed frozen source', path)
    assert protocol.get('bootstrap_repetitions', 2000) == 2000
    assert protocol.get('bootstrap_seed', 20261022) == 20261022
    return protocol


def already_complete(directory, receipt_name, expected_names, inputs):
    receipt_path = directory / receipt_name
    if receipt_path.exists():
        receipt = read(receipt_path)
        assert receipt['input_sha256'] == inputs, 'Changed inputs to completed image evaluation'
        assert set(receipt['output_sha256']) == set(expected_names)
        for name, digest in receipt['output_sha256'].items():
            assert sha(directory / name) == digest, ('Changed completed output', name)
        print(f'{directory.name}: existing complete evaluation hashes PASS', flush=True)
        return True
    existing = [name for name in expected_names if (directory / name).exists()]
    if existing:
        raise RuntimeError(f'Partial image evaluation exists; preserve it: {existing}')
    return False


def verify_stability_inputs():
    check_frozen()
    directory = OUT / 'stability'
    receipt_path = directory / 'score_receipt.json'
    receipt = read(receipt_path)
    assert receipt['records_per_split'] == 6240
    assert tuple(receipt['splits']) == STABILITY_SPLITS
    assert set(receipt['scores_sha256']) == set(STABILITY_SPLITS)
    assert set(receipt['parameters_sha256']) == set(STABILITY_SPLITS)
    paths = [OUT / 'execution_protocol.json', receipt_path, BASE / 'manifest.json',
             OLD / 'macro.json', OLD / 'per_class.csv']
    for split in STABILITY_SPLITS:
        score_path = directory / 'scores' / f'{split}.json.gz'
        parameter_path = directory / 'parameters' / f'{split}.json'
        assert sha(score_path) == receipt['scores_sha256'][split], split
        assert sha(parameter_path) == receipt['parameters_sha256'][split], split
        paths.extend((score_path, parameter_path))
    return fingerprint(paths)


def verify_spatial_inputs():
    check_frozen()
    paths = [OUT / 'execution_protocol.json', BASE / 'manifest.json',
             OLD / 'scores.json.gz', OLD / 'parameters.json', OLD / 'per_class.csv',
             OLD / 'macro.json', OLD / 'score_receipt.json']
    old_receipt = read(OLD / 'score_receipt.json')
    assert sha(OLD / 'scores.json.gz') == old_receipt['scores_sha256']
    assert sha(OLD / 'parameters.json') == old_receipt['parameters_sha256']
    for split in SPATIAL_SPLITS:
        receipt_path = OUT / 'score_receipts' / f'{split}.json'
        receipt = read(receipt_path)
        assert receipt.get('records', 6240) == 6240
        score_path = OUT / 'scores' / f'{split}.json.gz'
        parameter_path = OUT / 'parameters' / f'{split}.json'
        assert sha(score_path) == receipt['scores_sha256'], split
        assert sha(parameter_path) == receipt['parameters_sha256'], split
        paths.extend((receipt_path, score_path, parameter_path))
    return fingerprint(paths)


def label_context():
    """Call only after all stage scores/parameters have passed receipt checks."""
    manifest = read(BASE / 'manifest.json')
    labels = {s['image']: s['label'] for s in manifest['samples'] if s['role'] == 'test'}
    order = {cls: sorted(s['image'] for s in manifest['samples']
                         if s['role'] == 'test' and s['class_name'] == cls)
             for cls in manifest['classes']}
    return manifest, labels, order


def validate_rows(rows, parameters, manifest, arms):
    assert len(rows) == 6240
    bykey = {(r['configuration'], r['image']): r for r in rows}
    assert len(bykey) == 6240
    expected = {(cid, s['image']) for cid in CONFIGS for s in manifest['samples']
                if s['role'] in ('test', 'calibration')}
    assert set(bykey) == expected
    samples = {s['image']: s for s in manifest['samples']}
    for r in rows:
        assert 'label' not in r, 'Scoring exports must not contain test labels'
        sample = samples[r['image']]
        assert r['role'] == sample['role'] and r['class_name'] == sample['class_name']
        assert set(r['scores']) == set(arms) and set(r['decisions']) == set(arms)
        for arm in arms:
            score = r['scores'][arm]
            threshold = parameters[r['configuration']][r['class_name']]['thresholds'][arm]
            assert np.isfinite(score) and np.isfinite(threshold)
            assert r['decisions'][arm] in (0, 1)
            assert r['decisions'][arm] == int(score > threshold)
    return bykey


def primary_parity(bykey, parameters):
    previous = gzread(OLD / 'scores.json.gz')
    previous_parameters = read(OLD / 'parameters.json')
    checked = 0
    for old in previous:
        new = bykey[old['configuration'], old['image']]
        for name in ('role', 'class_name', 'global_score', 'local_max', 'top1', 'map_sha256',
                     'z_global', 'z_local'):
            assert new[name] == old[name], ('Primary source/scalar parity', name, old['image'])
        for arm in ARMS:
            assert new['scores'][arm] == old['scores'][arm]
            assert new['decisions'][arm] == old['decisions'][arm]
            checked += 1
    for cid in CONFIGS:
        for cls, old in previous_parameters[cid].items():
            new = parameters[cid][cls]
            for arm in ARMS:
                assert new['thresholds'][arm] == old['thresholds'][arm]
            for branch in ('global', 'local'):
                assert new['fit'][branch] == old['fit'][branch]
    return checked


def metrics_for_split(split, bykey, parameters, labels, order, arms, weights=None):
    perclass, macro, boot = [], {}, {}
    oracle_error = 0.
    for cid in CONFIGS:
        boot[cid] = {arm: [] for arm in arms}
        for cls, ids in order.items():
            block = [bykey[cid, image] for image in ids]
            y = np.asarray([labels[image] for image in ids], dtype=bool)
            for arm in arms:
                values = np.asarray([r['scores'][arm] for r in block], dtype=np.float64)
                threshold = parameters[cid][cls]['thresholds'][arm]
                predicted = values > threshold
                measured = weighted_metrics(y, values, threshold, np.ones((1, len(y))))[0]
                oracle = np.array([roc_auc_score(y, values), average_precision_score(y, values),
                                   predicted[~y].mean(), predicted[y].mean()])
                error = float(np.abs(measured - oracle).max())
                oracle_error = max(oracle_error, error)
                assert error < 1e-12, (split, cid, cls, arm, error)
                perclass.append(dict(split_id=split, configuration=cid, class_name=cls, arm=arm,
                    threshold=threshold, **dict(zip(METRICS, measured.tolist())),
                    TP=int((predicted & y).sum()), FP=int((predicted & ~y).sum()),
                    FN=int((~predicted & y).sum()), TN=int((~predicted & ~y).sum())))
                if weights is not None:
                    boot[cid][arm].append(weighted_metrics(y, values, threshold, weights[cls]))
        macro[cid] = {}
        for arm in arms:
            group = [r for r in perclass if r['configuration'] == cid and r['arm'] == arm]
            macro[cid][arm] = {metric: float(np.mean([r[metric] for r in group])) for metric in METRICS}
            macro[cid][arm].update({name: sum(r[name] for r in group) for name in COUNTS})
            if weights is not None:
                boot[cid][arm] = np.mean(boot[cid][arm], axis=0)
    macro['ad_k4_mean'] = {}
    boot['ad_k4_mean'] = {}
    for arm in arms:
        macro['ad_k4_mean'][arm] = {metric: float(np.mean([macro[cid][arm][metric] for cid in CONFIGS[1:]]))
                                  for metric in METRICS}
        macro['ad_k4_mean'][arm].update({metric + '_seed_sd': float(np.std(
            [macro[cid][arm][metric] for cid in CONFIGS[1:]], ddof=1)) for metric in METRICS})
        if weights is not None:
            boot['ad_k4_mean'][arm] = np.mean([boot[cid][arm] for cid in CONFIGS[1:]], axis=0)
    return perclass, macro, boot, oracle_error


def original_gate(delta):
    return bool(delta['recall'] >= .05 - 1e-12 and delta['fpr'] <= .01 + 1e-12
                and delta['image_auroc'] >= -.005 - 1e-12)


def stability_summary(macros, perclass):
    bykey = {(r['split_id'], r['configuration'], r['class_name'], r['arm']): r for r in perclass}
    classes = list(read(BASE / 'manifest.json')['classes'])
    summary = dict(status='DESCRIPTIVE_CALIBRATION_SENSITIVITY',splits=list(STABILITY_SPLITS),
                   primary_reference=read(OLD / 'macro.json'), per_configuration={},
                   interpretation='Repeated splits reuse the same normals and test images; not independent replicates or a new confidence interval. No split selection.',
                   original_gate='P minus B1: recall >= .05, FPR <= .01, image AUROC >= -.005; class regressions separately flagged. AC is the primary host.')
    for cid in (*CONFIGS, 'ad_k4_mean'):
        deltas = {split: {metric: macros[split][cid]['P'][metric] - macros[split][cid]['B1'][metric]
                          for metric in METRICS} for split in STABILITY_SPLITS}
        gate = {split: original_gate(delta) for split, delta in deltas.items()}
        class_failures = {}
        if cid in CONFIGS:
            for split in STABILITY_SPLITS:
                class_failures[split] = [cls for cls in classes if
                    bykey[split, cid, cls, 'P']['fpr'] - bykey[split, cid, cls, 'B1']['fpr'] > .05 + 1e-12]
        summary['per_configuration'][cid] = dict(
            P_minus_B1_by_split=deltas, original_engineering_gate_by_split=gate,
            original_engineering_gate_met_count=sum(gate.values()),
            class_fpr_regressions_over_5pp=class_failures,
            P_minus_B1_range={metric: dict(median=float(np.median([d[metric] for d in deltas.values()])),
                minimum=min(d[metric] for d in deltas.values()), maximum=max(d[metric] for d in deltas.values()))
                for metric in METRICS},
            macro_ranges={arm: {metric: dict(median=float(np.median([macros[s][cid][arm][metric] for s in STABILITY_SPLITS])),
                minimum=min(macros[s][cid][arm][metric] for s in STABILITY_SPLITS),
                maximum=max(macros[s][cid][arm][metric] for s in STABILITY_SPLITS)) for metric in METRICS} for arm in ARMS})
    summary['threshold_ranges'] = []
    for cid in CONFIGS:
        for cls in classes:
            for arm in ARMS:
                values = [bykey[split, cid, cls, arm]['threshold'] for split in STABILITY_SPLITS]
                summary['threshold_ranges'].append(dict(configuration=cid, class_name=cls, arm=arm,
                    median=float(np.median(values)), minimum=min(values), maximum=max(values)))
    return summary


def stability():
    inputs = verify_stability_inputs()
    directory = OUT / 'stability'
    outputs = ('per_class.csv', 'macro.json', 'summary.json')
    if already_complete(directory, 'verification.json', outputs, inputs):
        return
    manifest, labels, order = label_context()
    perclass, macros, invariant = [], {}, {}
    oracle_error = 0.
    for split in STABILITY_SPLITS:
        rows = gzread(directory / 'scores' / f'{split}.json.gz')
        parameters = read(directory / 'parameters' / f'{split}.json')
        bykey = validate_rows(rows, parameters, manifest, ARMS)
        table, macro, _, error = metrics_for_split(split, bykey, parameters, labels, order, ARMS)
        perclass.extend(table)
        macros[split] = macro
        oracle_error = max(oracle_error, error)
        for row in table:
            if row['arm'] in ('B0', 'B1', 'B2', 'B3'):
                key = row['configuration'], row['class_name'], row['arm']
                pair = (row['image_auroc'], row['image_ap'])
                assert pair == invariant.setdefault(key, pair), ('Split-invariant ranking changed', key)
        print(f'stability {split}: {len(table)} class/arm metrics verified', flush=True)
    assert len(perclass) == 16 * 4 * 6 * 6
    csvwrite(directory / 'per_class.csv', perclass)
    write(directory / 'macro.json', macros)
    write(directory / 'summary.json', stability_summary(macros, perclass))
    write(directory / 'verification.json', dict(status='VERIFIED', input_sha256=inputs,
        output_sha256={name: sha(directory / name) for name in outputs},
        splits=16, class_arm_rows=len(perclass), point_metric_oracle='sklearn AUROC/AP and direct confusion rates',
        oracle_max_error=oracle_error, B0_B1_B2_B3_rank_invariance='PASS', bootstrap_repetitions=0,
        labels_loaded_only_after_all_score_receipts_verified=True, no_split_selection=True))


def decision_changes(bykey, parameters, labels, order):
    rows = []
    for cid in CONFIGS:
        for cls, ids in order.items():
            for image in ids:
                r = bykey[cid, image]
                positive = bool(labels[image])
                for arm in ('C', 'H'):
                    candidate = bool(r['decisions'][arm])
                    for comparator in ('P', 'B1'):
                        baseline = bool(r['decisions'][comparator])
                        if candidate == baseline:
                            continue
                        if positive:
                            kind = 'rescued_FN' if candidate else 'lost_TP'
                        else:
                            kind = 'introduced_FP' if candidate else 'removed_FP'
                        thresholds = parameters[cid][cls]['thresholds']
                        rows.append(dict(split_id='primary', configuration=cid, class_name=cls, image=image,
                            label=int(positive), arm=arm, comparator=comparator, change=kind,
                            g=r['global_score'], local_max=r['local_max'], local_C=r['local_C'], local_H=r['local_H'],
                            z_global=r['z_global'], z_local=r['z_local'],
                            baseline_score=r['scores'][comparator], baseline_threshold=thresholds[comparator],
                            candidate_score=r['scores'][arm], candidate_threshold=thresholds[arm]))
    return sorted(rows, key=lambda r: (r['configuration'], r['arm'], r['comparator'], r['change'], r['image']))


def paired_deltas(macro, boot):
    rows = []
    for cid in (*CONFIGS, 'ad_k4_mean'):
        for arm in ('C', 'H'):
            for comparator in ('P', 'B1', 'B2', 'B3', 'B4', 'H' if arm == 'C' else 'C'):
                samples = boot[cid][arm] - boot[cid][comparator]
                for index, metric in enumerate(METRICS):
                    low, high = np.quantile(samples[:, index], [.025, .975], method='linear')
                    seed_delta_sd = ''
                    if cid == 'ad_k4_mean':
                        seed_delta_sd = float(np.std([macro[c][arm][metric] - macro[c][comparator][metric]
                                                     for c in CONFIGS[1:]], ddof=1))
                    rows.append(dict(split_id='primary', configuration=cid, arm=arm, comparator=comparator,
                        metric=metric, delta=macro[cid][arm][metric] - macro[cid][comparator][metric],
                        ci95_low=float(low), ci95_high=float(high), seed_delta_sd=seed_delta_sd))
    return rows


def spatial():
    inputs = verify_spatial_inputs()
    outputs = ('per_class.csv', 'macro.json', 'decision_changes.csv', 'paired_deltas.csv')
    if already_complete(OUT, 'image_verification.json', outputs, inputs):
        return
    manifest, labels, order = label_context()
    rng = np.random.default_rng(20261022)
    weights = {cls: paired_weights([labels[image] for image in ids], 2000, rng) for cls, ids in order.items()}
    old_table = {(r['configuration'], r['class_name'], r['arm']): r for r in csvread(OLD / 'per_class.csv')}
    old_macro = read(OLD / 'macro.json')
    perclass, macros, changes, deltas = [], {}, [], []
    oracle_error, parity_checks = 0., 0
    for split in SPATIAL_SPLITS:
        rows = gzread(OUT / 'scores' / f'{split}.json.gz')
        parameters = read(OUT / 'parameters' / f'{split}.json')
        bykey = validate_rows(rows, parameters, manifest, SPATIAL_ARMS)
        if split == 'primary':
            parity_checks = primary_parity(bykey, parameters)
        table, macro, boot, error = metrics_for_split(split, bykey, parameters, labels, order,
                                                     SPATIAL_ARMS, weights if split == 'primary' else None)
        perclass.extend(table)
        macros[split] = macro
        oracle_error = max(oracle_error, error)
        if split == 'primary':
            for row in table:
                if row['arm'] in ARMS:
                    previous = old_table[row['configuration'], row['class_name'], row['arm']]
                    for field in (*METRICS, *COUNTS, 'threshold'):
                        assert row[field] == float(previous[field]), ('Primary metric parity', field, row)
            for cid in old_macro:
                for arm in ARMS:
                    for metric, value in old_macro[cid][arm].items():
                        assert macro[cid][arm][metric] == value, ('Primary macro parity', cid, arm, metric)
            changes = decision_changes(bykey, parameters, labels, order)
            deltas = paired_deltas(macro, boot)
        print(f'spatial {split}: {len(table)} class/arm metrics verified', flush=True)
    assert len(perclass) == 5 * 4 * 6 * 8 and parity_checks == 37440
    csvwrite(OUT / 'per_class.csv', perclass)
    write(OUT / 'macro.json', macros)
    change_fields = ['split_id', 'configuration', 'class_name', 'image', 'label', 'arm', 'comparator', 'change',
                     'g', 'local_max', 'local_C', 'local_H', 'z_global', 'z_local', 'baseline_score',
                     'baseline_threshold', 'candidate_score', 'candidate_threshold']
    csvwrite(OUT / 'decision_changes.csv', changes, change_fields)
    csvwrite(OUT / 'paired_deltas.csv', deltas)
    write(OUT / 'image_verification.json', dict(status='VERIFIED', input_sha256=inputs,
        output_sha256={name: sha(OUT / name) for name in outputs},
        spatial_splits=list(SPATIAL_SPLITS), class_arm_rows=len(perclass), primary_original_score_decision_checks=parity_checks,
        primary_B0_through_P_scores_thresholds_metrics='EXACT_PARITY', oracle_max_error=oracle_error,
        bootstrap_repetitions=2000, bootstrap_seed=20261022,
        pairing='Same class/label-stratified image multiplicities across all arms and AD reference seeds; seed means use the same draws.',
        uncertainty='Conditional on fixed fit/threshold sets and six exposed development classes; no independent confirmation or calibration-variance claim.',
        labels_loaded_only_after_all_score_receipts_verified=True, test_labels_used_for_threshold_selection=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('stability', 'spatial'))
    arguments = parser.parse_args()
    {'stability': stability, 'spatial': spatial}[arguments.stage]()
