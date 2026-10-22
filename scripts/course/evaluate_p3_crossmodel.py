"""Evaluate the fully frozen D039 score matrix without fitting or choosing arms.

All 17 score/parameter receipts are verified before loading test labels. Three
reference seeds share the same image bootstrap draws; they are not independent
copies of the test set. This script writes only the new crossmodel output tree.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from research.course.p3_readout import paired_weights, weighted_metrics

OUT = ROOT / 'research/outputs/course_p3_crossmodel_v1'
BASE = ROOT / 'research/outputs/course_p1p2'
OLD = ROOT / 'research/outputs/course_p3_readout_v1'
HOT = ROOT / 'research/outputs/course_p3_hotspot_v1'
AC = 'ac_common448'
CONFIGS = tuple(f'ad_common448_k4_s{s}' for s in (17, 29, 43))
SPLITS = ('primary', *(f'{i:02}' for i in range(16)))
BASE_ARMS = ('B1', 'B2', 'B3', 'B4', 'P')
NEW_ARMS = ('E_mean', 'E_max', 'E_soft')
ARMS = (*(f'AC_{a}' for a in BASE_ARMS), *(f'AD_{a}' for a in BASE_ARMS), *NEW_ARMS)
METRICS = ('image_auroc', 'image_ap', 'fpr', 'recall', 'micro_fpr')
COUNTS = ('TP', 'FP', 'FN', 'TN')
COMPARATORS = ('AD_P', 'AD_B4', 'AC_P', 'E_mean', 'E_max')
TOL = 1e-12
CASE_PREFIX = 'p3-crossmodel-cases-v1|'
OUTPUTS = ('per_class.csv', 'macro.json', 'paired_deltas.csv', 'bootstrap_weights.json.gz',
           'decision_changes.csv', 'decision_change_summary.csv', 'gates.json', 'pareto.json',
           'selected_cases.json', 'joint_detection.csv', 'component_joint.csv',
           'small_defect_strata.csv', 'pixel_integrity.json')


def read(path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def csvread(path):
    path = Path(path)
    with (gzip.open(path, 'rt', newline='') if path.suffix == '.gz' else path.open(newline='')) as stream:
        return list(csv.DictReader(stream))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if path.suffix == '.gz':
        payload = io.BytesIO()
        with gzip.GzipFile(filename='', fileobj=payload, mode='wb', mtime=0) as stream:
            stream.write(content.encode())
        data = payload.getvalue()
    else:
        data = content.encode()
    if path.exists():
        assert path.read_bytes() == data, ('Refuse changed output', str(path))
    else:
        path.write_bytes(data)


def csvwrite(path, rows, fields=None):
    fields = fields or list(rows[0])
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path = Path(path)
    data = stream.getvalue().encode()
    if path.exists():
        assert path.read_bytes() == data, ('Refuse changed output', str(path))
    else:
        path.write_bytes(data)


def verify_inputs():
    protocol = read(OUT / 'execution_protocol.json')
    assert protocol['bootstrap_repetitions'] == 2000 and protocol['bootstrap_seed'] == 20261022
    assert tuple(protocol['splits']) == SPLITS and tuple(protocol['arms']) == ARMS
    for name, digest in protocol['source_sha256'].items():
        assert sha(ROOT / name) == digest, ('Frozen source changed', name)
    receipt = read(OUT / 'score_receipt.json')
    assert receipt['status'] == 'ALL_SCORES_FROZEN_BEFORE_LABEL_EVALUATION'
    assert receipt['protocol_sha256'] == sha(OUT / 'execution_protocol.json')
    assert receipt['records_per_split'] == 4680
    assert receipt['scalar_timing_sha256'] == sha(OUT / 'scalar_timing.json')
    assert tuple(receipt['splits']) == SPLITS
    assert set(receipt['scores_sha256']) == set(SPLITS)
    assert set(receipt['parameters_sha256']) == set(SPLITS)
    paths = [OUT / 'execution_protocol.json', OUT / 'score_receipt.json', BASE / 'manifest.json',
             OLD / 'per_class.csv', OLD / 'macro.json', HOT / 'pixel_components.csv.gz',
             HOT / 'pixel_macro.json', OLD / 'scalar_features.json.gz']
    for split in SPLITS:
        for folder, key, suffix in [('scores', 'scores_sha256', '.json.gz'),
                                    ('parameters', 'parameters_sha256', '.json')]:
            p = OUT / folder / f'{split}{suffix}'
            assert sha(p) == receipt[key][split], (split, folder)
            paths.append(p)
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def label_context():
    manifest = read(BASE / 'manifest.json')
    samples = {r['image']: r for r in manifest['samples'] if r['role'] in ('test', 'calibration')}
    order = {cls: sorted(r['image'] for r in manifest['samples']
                         if r['role'] == 'test' and r['class_name'] == cls)
             for cls in manifest['classes']}
    labels = {i: int(samples[i]['label']) for ids in order.values() for i in ids}
    assert len(labels) == 960 and sum(labels.values()) == 600
    assert len(samples) == 1560
    return manifest, samples, labels, order


def validate_rows(rows, parameters, samples):
    assert len(rows) == 4680 and set(parameters) == set(CONFIGS)
    by = {(r['configuration'], r['image']): r for r in rows}
    assert len(by) == 4680 and set(by) == {(c, i) for c in CONFIGS for i in samples}
    source = {(r['configuration'], r['image']): r for r in read(OLD / 'scalar_features.json.gz')}
    for row in rows:
        assert 'label' not in row and row['ac_configuration'] == AC
        s = samples[row['image']]
        assert row['role'] == s['role'] and row['class_name'] == s['class_name']
        assert row['map_sha256'] == source[row['configuration'], row['image']]['map_sha256']
        assert row['ac_map_sha256'] == source[AC, row['image']]['map_sha256']
        assert set(row['scores']) == set(ARMS) and set(row['decisions']) == set(ARMS)
        par = parameters[row['configuration']][row['class_name']]
        for arm in ARMS:
            value, threshold = row['scores'][arm], par['thresholds'][arm]
            assert np.isfinite(value) and np.isfinite(threshold)
            assert row['decisions'][arm] == int(value > threshold)
        for other in CONFIGS[1:]:
            if row['configuration'] == CONFIGS[0]:
                for arm in (f'AC_{a}' for a in BASE_ARMS):
                    assert row['scores'][arm] == by[other, row['image']]['scores'][arm]
    return by


def measure(split, by, parameters, labels, order, weights=None):
    table, macro, boot = [], {}, {}
    oracle_error = 0.
    normal_n = np.array([sum(not labels[i] for i in ids) for ids in order.values()])
    for cid in CONFIGS:
        class_boot = {arm: [] for arm in ARMS}
        for cls, ids in order.items():
            block = [by[cid, i] for i in ids]
            y = np.array([labels[i] for i in ids], dtype=bool)
            for arm in ARMS:
                scores = np.array([r['scores'][arm] for r in block], dtype=np.float64)
                tau = parameters[cid][cls]['thresholds'][arm]
                pred = scores > tau
                values = weighted_metrics(y, scores, tau, np.ones((1, len(y))))[0]
                oracle = [roc_auc_score(y, scores), average_precision_score(y, scores),
                          pred[~y].mean(), pred[y].mean()]
                error = float(np.max(np.abs(values - oracle)))
                assert error < 1e-12, (split, cid, cls, arm, error)
                oracle_error = max(error, oracle_error)
                table.append(dict(split_id=split, configuration=cid, class_name=cls, arm=arm,
                                  threshold=float(tau), **dict(zip(METRICS[:4], values.tolist())),
                                  TP=int((pred & y).sum()), FP=int((pred & ~y).sum()),
                                  FN=int((~pred & y).sum()), TN=int((~pred & ~y).sum()),
                                  normal_images=int((~y).sum()), anomaly_images=int(y.sum())))
                if weights is not None:
                    class_boot[arm].append(weighted_metrics(y, scores, tau, weights[cls]))
        macro[cid], boot[cid] = {}, {}
        for arm in ARMS:
            part = [r for r in table if r['configuration'] == cid and r['arm'] == arm]
            value = {m: float(np.mean([r[m] for r in part])) for m in METRICS[:4]}
            value.update({c: sum(r[c] for r in part) for c in COUNTS})
            value['micro_fpr'] = value['FP'] / (value['FP'] + value['TN'])
            macro[cid][arm] = value
            if weights is not None:
                stack = np.stack(class_boot[arm])
                # Class-normal denominators stay fixed under the stratified draws.
                micro = (stack[:, :, 2] * normal_n[:, None]).sum(0) / normal_n.sum()
                boot[cid][arm] = np.column_stack((stack.mean(0), micro))
    macro['ad_k4_mean'], boot['ad_k4_mean'] = {}, {}
    for arm in ARMS:
        values = {m: float(np.mean([macro[c][arm][m] for c in CONFIGS])) for m in METRICS}
        values.update({m + '_seed_sd': float(np.std([macro[c][arm][m] for c in CONFIGS], ddof=1))
                       for m in METRICS})
        values.update({c: sum(macro[cid][arm][c] for cid in CONFIGS) for c in COUNTS})
        values.update(unique_test_images=960, decision_repeats=3)
        macro['ad_k4_mean'][arm] = values
        if weights is not None:
            boot['ad_k4_mean'][arm] = np.mean([boot[c][arm] for c in CONFIGS], axis=0)
    return table, macro, boot, oracle_error


def paired_deltas(macro, boot):
    result = []
    for cid in (*CONFIGS, 'ad_k4_mean'):
        for arm in NEW_ARMS:
            for comparator in COMPARATORS:
                if arm == comparator:
                    continue
                delta = boot[cid][arm] - boot[cid][comparator]
                low, high = np.quantile(delta, [.025, .975], axis=0, method='linear')
                for j, metric in enumerate(METRICS):
                    result.append(dict(split_id='primary', configuration=cid, arm=arm,
                                       comparator=comparator, metric=metric,
                                       delta=macro[cid][arm][metric] - macro[cid][comparator][metric],
                                       ci95_low=float(low[j]), ci95_high=float(high[j])))
    return result


def primary_parity(table, macro):
    old = {(r['configuration'], r['class_name'], r['arm']): r for r in csvread(OLD / 'per_class.csv')}
    oldmacro = read(OLD / 'macro.json')
    checks = 0
    for r in table:
        if r['arm'] in NEW_ARMS:
            continue
        family, arm = r['arm'].split('_', 1)
        source = AC if family == 'AC' else r['configuration']
        oldrow = old[source, r['class_name'], arm]
        for metric in (*METRICS[:4], *COUNTS, 'threshold'):
            assert abs(r[metric] - float(oldrow[metric])) < TOL, (r, metric)
            checks += 1
    for cid in CONFIGS:
        for arm in BASE_ARMS:
            for metric in METRICS[:4]:
                assert abs(macro[cid]['AD_' + arm][metric] - oldmacro[cid][arm][metric]) < TOL
                assert abs(macro[cid]['AC_' + arm][metric] - oldmacro[AC][arm][metric]) < TOL
    return checks


def changes_and_cases(by, parameters, labels, order, components):
    changes, summary = [], []
    for cid in CONFIGS:
        for arm in NEW_ARMS:
            for comp in COMPARATORS:
                if arm == comp:
                    continue
                for cls, ids in order.items():
                    counts = dict(rescued_FN=0, lost_TP=0, introduced_FP=0, removed_FP=0)
                    for image in ids:
                        row = by[cid, image]
                        a, b = bool(row['decisions'][arm]), bool(row['decisions'][comp])
                        if a == b:
                            continue
                        kind = ('rescued_FN' if a else 'lost_TP') if labels[image] else ('introduced_FP' if a else 'removed_FP')
                        counts[kind] += 1
                        changes.append(dict(split_id='primary', configuration=cid, class_name=cls,
                            image=image, label=labels[image], arm=arm, comparator=comp, change=kind,
                            candidate_score=row['scores'][arm], baseline_score=row['scores'][comp],
                            candidate_threshold=parameters[cid][cls]['thresholds'][arm],
                            baseline_threshold=parameters[cid][cls]['thresholds'][comp]))
                    summary.append(dict(configuration=cid, class_name=cls, arm=arm, comparator=comp, **counts))
    chosen = {}
    key = lambda r: hashlib.sha256((CASE_PREFIX + r['image']).encode()).hexdigest()
    for cid in CONFIGS:
        for arm in NEW_ARMS:
            block = [r for r in changes if r['configuration'] == cid and r['arm'] == arm and r['comparator'] == 'AD_P']
            for kind in ('introduced_FP', 'rescued_FN', 'lost_TP'):
                eligible = sorted((r for r in block if r['change'] == kind), key=key)
                if kind != 'introduced_FP':
                    representatives = {}
                    for r in eligible:
                        representatives.setdefault(r['class_name'], r)
                    eligible = sorted({r['image']: r for r in [*representatives.values(), *eligible[:3]]}.values(), key=key)
                for r in eligible:
                    ident = cid, r['image']
                    row = by[ident]
                    if ident not in chosen:
                        cov = [float(c['coverage']) for c in components.get(ident, [])]
                        acov = [float(c['coverage']) for c in components.get((AC, r['image']), [])]
                        chosen[ident] = dict(configuration=cid, class_name=r['class_name'], image=r['image'],
                            label=r['label'], selection_sources=[], selection_hash=key(r),
                            scores=row['scores'], decisions=row['decisions'],
                            thresholds=parameters[cid][r['class_name']]['thresholds'],
                            map_sha256=row['map_sha256'], ac_map_sha256=row['ac_map_sha256'],
                            ad_original_max_GT_component_coverage=max(cov, default=0.),
                            ac_original_max_GT_component_coverage=max(acov, default=0.),
                            small_GT_component_present=any(c['size_group'] == '<=1patch' for c in components.get(ident, [])),
                            visual_review_status='PENDING_ACTUAL_REVIEW')
                    chosen[ident]['selection_sources'].append(dict(arm=arm, comparator='AD_P', change=kind))
    cases = dict(status='DETERMINISTIC_CASES_SELECTED_NOT_VISUALLY_REVIEWED',
                 rule='Primary all introduced FP for each new arm versus AD_P; rescued_FN/lost_TP union of hash minimum1 per class/seed/arm/kind and global hash minimum3 per seed/arm/kind. No score/GT-based selection.',
                 hash_prefix=CASE_PREFIX, cases=sorted(chosen.values(), key=lambda r: (r['configuration'], r['selection_hash'])),
                 GT_scope='Existing original-resolution8-connected GT component coverage only; any-hit is permissive. Not runtime verification or independent confirmation.')
    return changes, summary, cases


def component_context():
    result = {}
    geometry = {}
    for r in csvread(HOT / 'pixel_components.csv.gz'):
        if r['arm'] != 'M' or r['resolution'] != 'original':
            continue
        result.setdefault((r['configuration'], r['image']), []).append(r)
        ident = r['image'], r['component_id']
        geom = r['area_pixels'], r['area_fraction'], r['equivalent_area_448'], r['size_group']
        assert ident not in geometry or geometry[ident] == geom
        geometry[ident] = geom
    assert len(geometry) == 2078
    return result


def joint_diagnostics(by, labels, order, components):
    images, component_rows, strata = [], [], []
    allids = [i for ids in order.values() for i in ids if labels[i]]
    for cid in CONFIGS:
        for arm in ARMS:
            mapcid = AC if arm.startswith('AC_') else cid
            for cls, ids in [('ALL', allids), *((c, [i for i in ids if labels[i]]) for c, ids in order.items())]:
                pred = {i: bool(by[cid, i]['decisions'][arm]) for i in ids}
                hit = {i: any(float(c['coverage']) > 0 for c in components[mapcid, i]) for i in ids}
                joint = sum(pred[i] and hit[i] for i in ids)
                images.append(dict(configuration=cid, class_name=cls, arm=arm, map_configuration=mapcid,
                    anomaly_images=len(ids), image_TP=sum(pred.values()), local_any_hit_images=sum(hit.values()),
                    joint_TP=joint, joint_recall=joint / len(ids),
                    image_TP_without_GT_hit=sum(pred[i] and not hit[i] for i in ids)))
                for size in ('ALL', '<=1patch', '<=4patches', '>4patches'):
                    regions = [c for i in ids for c in components[mapcid, i] if size == 'ALL' or c['size_group'] == size]
                    if not regions:
                        continue
                    local = sum(float(c['coverage']) > 0 for c in regions)
                    coupled = sum(pred[c['image']] and float(c['coverage']) > 0 for c in regions)
                    component_rows.append(dict(configuration=cid, class_name=cls, arm=arm,
                        map_configuration=mapcid, size_group=size, components=len(regions), local_any_hit=local,
                        joint_any_hit=coupled, joint_any_hit_fraction=coupled / len(regions),
                        local_any_hit_fraction=local / len(regions)))
                for group in ('has_small_component', 'only_larger_components'):
                    chosen = [i for i in ids if any(c['size_group'] == '<=1patch' for c in components[mapcid, i]) == (group == 'has_small_component')]
                    if chosen:
                        strata.append(dict(configuration=cid, class_name=cls, arm=arm, stratum=group,
                            anomaly_images=len(chosen), TP=sum(pred[i] for i in chosen),
                            FN=sum(not pred[i] for i in chosen), recall=sum(pred[i] for i in chosen) / len(chosen),
                            joint_TP=sum(pred[i] and hit[i] for i in chosen)))
    return images, component_rows, strata


def assess_gates(macros, perclass, deltas):
    lookup = {(r['split_id'], r['configuration'], r['class_name'], r['arm']): r for r in perclass}
    classes = sorted({r['class_name'] for r in perclass})
    interval = {(r['configuration'], r['arm'], r['comparator'], r['metric']): r for r in deltas}
    result = dict(status='PREDECLARED_ENGINEERING_GATES', main_candidate='E_soft', arms={},
        interpretation='Unrounded differences, tolerance1e-12 for arithmetic only; conditional development evidence.16 reused-normal/test splits are not independent experiments.')
    for arm in NEW_ARMS:
        by_split = {}
        for split in SPLITS:
            values = macros[split]['ad_k4_mean']
            delta = {m: values[arm][m] - values['AD_P'][m] for m in METRICS}
            seed_changes = {cid: macros[split][cid][arm]['recall'] - macros[split][cid]['AD_P']['recall'] for cid in CONFIGS}
            class_failures = [dict(configuration=cid, class_name=cls,
                fpr_delta=lookup[split,cid,cls,arm]['fpr'] - lookup[split,cid,cls,'AD_P']['fpr'])
                for cid in CONFIGS for cls in classes
                if lookup[split,cid,cls,arm]['fpr'] - lookup[split,cid,cls,'AD_P']['fpr'] > .05 + TOL]
            checks = dict(recall_gain_ge_3pp=delta['recall'] >= .03 - TOL,
                macro_fpr_nonincreasing=delta['fpr'] <= TOL,
                micro_fpr_nonincreasing=delta['micro_fpr'] <= TOL,
                total_FP_nonincreasing=values[arm]['FP'] <= values['AD_P']['FP'],
                auroc_gain_ge_0_5pp=delta['image_auroc'] >= .005 - TOL,
                ap_nondecreasing=delta['image_ap'] >= -TOL,
                all_seed_recall_nondecreasing=all(v >= -TOL for v in seed_changes.values()),
                all_class_seed_fpr_increase_le_5pp=not class_failures)
            by_split[split] = dict(point_gate=bool(all(checks.values())), checks=checks,
                delta_vs_AD_P=delta, seed_recall_deltas=seed_changes,
                class_seed_fpr_regressions_over_5pp=class_failures,
                FP_candidate_total=values[arm]['FP'], FP_baseline_total=values['AD_P']['FP'])
        ci = {m: interval['ad_k4_mean',arm,'AD_P',m] for m in ('recall','fpr','micro_fpr')}
        ci_checks = dict(recall_ci95_low_positive=ci['recall']['ci95_low'] > 0.,
                         macro_fpr_ci95_high_le_1pp=ci['fpr']['ci95_high'] <= .01 + TOL,
                         micro_fpr_ci95_high_le_1pp=ci['micro_fpr']['ci95_high'] <= .01 + TOL)
        count = sum(by_split[s]['point_gate'] for s in SPLITS[1:])
        result['arms'][arm] = dict(by_split=by_split, primary_ci_checks=ci_checks,
            primary_CI={m: [r['ci95_low'], r['ci95_high']] for m,r in ci.items()},
            sensitivity_pass_count=count, sensitivity_required_count=12,
            statistical_gate_met=bool(by_split['primary']['point_gate'] and all(ci_checks.values()) and count >= 12))
    main = macros['primary']['ad_k4_mean']
    additional = {}
    for control in ('E_mean','E_max'):
        delta = {m: main['E_soft'][m] - main[control][m] for m in METRICS}
        checks = dict(recall_gain_ge_1pp=delta['recall'] >= .01 - TOL,
            macro_fpr_nonincreasing=delta['fpr'] <= TOL, micro_fpr_nonincreasing=delta['micro_fpr'] <= TOL,
            auroc_nondecreasing=delta['image_auroc'] >= -TOL, ap_nondecreasing=delta['image_ap'] >= -TOL)
        additional[control] = dict(delta=delta, checks=checks, passed=bool(all(checks.values())))
    result['soft_mechanism'] = dict(comparisons=additional, added_engineering_value=all(r['passed'] for r in additional.values()))
    eligible = result['arms']['E_soft']['statistical_gate_met']
    result['gpu_audit_eligible_pending_independent_verification'] = eligible
    result['next_action'] = ('After independent verification, run the already-authorized frozen384-normal audit for all controls and candidates; do not retune.' if eligible
                            else 'STOP after this fixed cached matrix; no GPU audit, temperature/weight search, newK, or automatic substitution of a control.')
    return result


def pareto(macros):
    result = {}
    for cid in (*CONFIGS, 'ad_k4_mean'):
        values = macros['primary'][cid]
        result[cid] = {}
        for arm in ARMS:
            dominance = []
            for other in ARMS:
                if arm == other:
                    continue
                differences = [values[other][m] - values[arm][m] for m in ('image_auroc','image_ap','recall')]
                differences += [values[arm][m] - values[other][m] for m in ('fpr','micro_fpr')]
                if all(v >= -TOL for v in differences) and any(v > TOL for v in differences):
                    dominance.append(other)
            result[cid][arm] = dict(dominated_by=dominance, nondominated=not dominance)
    return dict(status='DESCRIPTIVE_PRIMARY_PARETO', metrics=['image_auroc','image_ap','recall','fpr','micro_fpr'], by_configuration=result)


def evaluate():
    inputs = verify_inputs()
    receipt_path = OUT / 'evaluation_receipt.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
        assert receipt['input_sha256'] == inputs
        assert set(receipt['output_sha256']) == set(OUTPUTS)
        for name, digest in receipt['output_sha256'].items():
            assert sha(OUT / name) == digest, name
        print('Existing crossmodel evaluation verified; no changes', flush=True)
        return
    partial = [name for name in OUTPUTS if (OUT / name).exists()]
    assert not partial, ('Preserve partial evaluation before recovery', partial)
    manifest, samples, labels, order = label_context()
    rng = np.random.default_rng(20261022)
    weights = {cls: paired_weights([labels[i] for i in ids], 2000, rng) for cls, ids in order.items()}
    weight_export = dict(seed=20261022, repetitions=2000, class_order=list(order),
        pairing='Same multiplicities shared by every arm and reference seed; class/label counts fixed.',
        classes={cls: dict(image_ids=ids, labels=[labels[i] for i in ids], weights=weights[cls].tolist()) for cls, ids in order.items()})
    tables, macros = [], {}
    oracle_error = 0.
    primary_by = primary_parameters = None
    deltas = []
    parity = 0
    for split in SPLITS:
        rows = read(OUT / 'scores' / f'{split}.json.gz')
        parameters = read(OUT / 'parameters' / f'{split}.json')
        by = validate_rows(rows, parameters, samples)
        table, macro, boot, error = measure(split, by, parameters, labels, order, weights if split == 'primary' else None)
        oracle_error = max(oracle_error, error)
        tables.extend(table)
        macros[split] = macro
        if split == 'primary':
            primary_by, primary_parameters = by, parameters
            parity = primary_parity(table, macro)
            deltas = paired_deltas(macro, boot)
        print(f'{split}: {len(table)} class-arm metrics checked', flush=True)
    assert len(tables) == 17 * 3 * 6 * 13
    components = component_context()
    changes, change_summary, cases = changes_and_cases(primary_by, primary_parameters, labels, order, components)
    joint, component_rows, strata = joint_diagnostics(primary_by, labels, order, components)
    gates = assess_gates(macros, tables, deltas)
    pixel = read(HOT / 'pixel_macro.json')
    pixel_integrity = dict(status='UNCHANGED_ORIGINAL_AD_MAP_REFERENCES_VERIFIED',
        note='No new pixel metric computation: every fusion arm uses exactly the frozen original AD map without image-decision gating. Metrics are inherited by identity, not improvements.',
        sources_sha256={'original_scalar_features':sha(OLD/'scalar_features.json.gz'),'original_pixel_macro':sha(HOT/'pixel_macro.json')},
        original_AD_metrics={cid:pixel[cid]['M'] for cid in CONFIGS}, fusion_arms=list(NEW_ARMS),
        primary_map_reference_checks=4680, all_split_map_reference_checks=17*4680, maps_modified=0)
    csvwrite(OUT/'per_class.csv', tables)
    write(OUT/'macro.json', macros)
    csvwrite(OUT/'paired_deltas.csv', deltas)
    write(OUT/'bootstrap_weights.json.gz', weight_export)
    changefields=['split_id','configuration','class_name','image','label','arm','comparator','change','candidate_score','baseline_score','candidate_threshold','baseline_threshold']
    csvwrite(OUT/'decision_changes.csv', changes, changefields)
    csvwrite(OUT/'decision_change_summary.csv', change_summary)
    write(OUT/'gates.json', gates)
    write(OUT/'pareto.json', pareto(macros))
    write(OUT/'selected_cases.json', cases)
    csvwrite(OUT/'joint_detection.csv', joint)
    csvwrite(OUT/'component_joint.csv', component_rows)
    csvwrite(OUT/'small_defect_strata.csv', strata)
    write(OUT/'pixel_integrity.json', pixel_integrity)
    write(receipt_path, dict(status='EVALUATED_VERIFIED_AGAINST_SKLEARN', input_sha256=inputs,
        output_sha256={name:sha(OUT/name) for name in OUTPUTS}, splits=list(SPLITS), arms=list(ARMS),
        class_arm_rows=len(tables), primary_baseline_metric_checks=parity, sklearn_max_absolute_error=oracle_error,
        bootstrap_repetitions=2000, bootstrap_seed=20261022,
        uncertainty='Conditional fixed-fit, class/label-stratified paired image bootstrap; three seeds reuse the same960 images. No calibration-uncertainty or independent-confirmation claim.',
        labels_loaded_only_after_all_17_score_receipts_verified=True, test_labels_used_for_threshold_selection=False,
        candidate_formula_changed=False, new_model_forward=0, gpu_used=False))
    print(json.dumps(dict(status='EVALUATION_COMPLETE', gpu_audit_eligible_pending_independent_verification=gates['gpu_audit_eligible_pending_independent_verification'], primary=gates['arms']['E_soft']['by_split']['primary'], sensitivity_pass_count=gates['arms']['E_soft']['sensitivity_pass_count']),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    evaluate()
