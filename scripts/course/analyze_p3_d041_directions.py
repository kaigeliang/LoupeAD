"""Reproduce descriptive D041 diagnostics from frozen D035/D040 exports.

Read-only with respect to the repository. No candidate formula, fitting,
deployable threshold, model forward, or GPU operation is performed.
The ROC summaries are explicitly test-label oracles on exposed development data.
"""
import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)


def csvread(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(root):
    from sklearn.metrics import roc_curve

    out = root / 'research/outputs/course_p3_crossmodel_v1'
    old = root / 'research/outputs/course_p3_readout_v1'
    hot = root / 'research/outputs/course_p3_hotspot_v1'
    splits = ['primary'] + [f'{n:02}' for n in range(16)]
    cids = [f'ad_common448_k4_s{n}' for n in (17, 29, 43)]
    arms = ['AC_B1', 'AC_B2', 'AC_B3', 'AC_B4', 'AC_P', 'AD_B1', 'AD_B2',
            'AD_B3', 'AD_B4', 'AD_P', 'E_mean', 'E_max', 'E_soft']
    budgets = [.01, .05, .10]
    paths = [root / 'AGENTS.md', root / 'docs/P3_CROSS_MODEL_PLAN.md',
             root / 'research/outputs/course_p1p2/manifest.json', hot / 'pixel_components.csv.gz']
    paths += [out / n for n in ('execution_protocol.json', 'score_receipt.json',
              'evaluation_receipt.json', 'per_class.csv', 'macro.json', 'decision_changes.csv',
              'decision_change_summary.csv', 'joint_detection.csv', 'component_joint.csv',
              'small_defect_strata.csv', 'failure_analysis.json', 'gates.json', 'independent_verification.json')]
    paths += [out / 'scores' / f'{s}.json.gz' for s in splits]
    paths += [old / n for n in ('scores.json.gz', 'score_receipt.json', 'per_class.csv', 'macro.json')]
    sources = {str(p.relative_to(root)): sha(p) for p in paths}
    receipt, oldreceipt = read(out / 'score_receipt.json'), read(old / 'score_receipt.json')
    assert sha(old / 'scores.json.gz') == oldreceipt['scores_sha256']
    for split in splits:
        assert sha(out / 'scores' / f'{split}.json.gz') == receipt['scores_sha256'][split]
    for path, digest in read(out / 'execution_protocol.json')['source_sha256'].items():
        assert sha(root / path) == digest
    manifest = read(root / 'research/outputs/course_p1p2/manifest.json')
    labels = {r['image']: r['label'] for r in manifest['samples'] if r['role'] == 'test'}
    classes = list(manifest['classes'])
    assert len(labels) == 960
    oldrows = read(old / 'scores.json.gz')
    oldby = {(r['configuration'], r['image']): r for r in oldrows}
    primary = read(out / 'scores/primary.json.gz')
    parity = 0
    for row in primary:
        for prefix, cid in [('AC', 'ac_common448'), ('AD', row['configuration'])]:
            before = oldby[cid, row['image']]
            for arm in ['B1', 'B2', 'B3', 'B4', 'P']:
                assert row['scores'][prefix + '_' + arm] == before['scores'][arm]
                assert row['decisions'][prefix + '_' + arm] == before['decisions'][arm]
                parity += 1

    def oracle(rows, arm):
        scores = sorted(((r['scores'][arm], labels[r['image']]) for r in rows), reverse=True)
        normals, anomalies = sum(1 - y for _, y in scores), sum(y for _, y in scores)
        points, tp, fp = [(0, 0)], 0, 0
        for _, group in itertools.groupby(scores, key=lambda item: item[0]):
            values = [y for _, y in group]
            tp += sum(values)
            fp += len(values) - sum(values)
            points.append((fp, tp))
        result = {}
        for budget in budgets:
            allowed = math.floor(normals * budget + 1e-12)
            feasible = [point for point in points if point[0] <= allowed]
            false, true = max(feasible, key=lambda point: (point[1], -point[0]))
            result[f'{budget:.2f}'] = dict(recall=true / anomalies, attained_fpr=false / normals,
                TP=true, FP=false, normal_images=normals, anomaly_images=anomalies, allowed_FP_floor=allowed)
        return result

    oracles, oracle_summary = {}, {}
    for split in splits:
        rows = primary if split == 'primary' else read(out / 'scores' / f'{split}.json.gz')
        grouped = defaultdict(list)
        for row in rows:
            if row['role'] == 'test':
                grouped[row['configuration'], row['class_name']].append(row)
        block = {cid: {cls: {a: oracle(grouped[cid, cls], a) for a in arms} for cls in classes} for cid in cids}
        oracles[split] = block
        oracle_summary[split] = {a: {b: {m: statistics.mean(block[cid][cls][a][b][m]
            for cid in cids for cls in classes) for m in ('recall', 'attained_fpr')}
            for b in ('0.01', '0.05', '0.10')} for a in arms}
    d035 = {}
    for cid in ('ac_common448', *cids):
        d035[cid] = {cls: {a: oracle([r for r in oldrows if r['configuration'] == cid
            and r['class_name'] == cls and r['role'] == 'test'], a)
            for a in ('B0', 'B1', 'B2', 'B3', 'B4', 'P')} for cls in classes}
    metrics = {(r['configuration'], r['class_name'], r['arm']): r
               for r in csvread(out / 'per_class.csv') if r['split_id'] == 'primary'}
    changes = [r for r in csvread(out / 'decision_changes.csv') if r['arm'] == 'E_mean' and r['comparator'] == 'AD_P']
    change_summary = {(r['configuration'], r['class_name']): r for r in csvread(out / 'decision_change_summary.csv')
                      if r['arm'] == 'E_mean' and r['comparator'] == 'AD_P'}
    emean, counters = {}, {}
    fields = ['image_auroc', 'image_ap', 'recall', 'fpr', 'TP', 'FP', 'FN', 'TN']
    changefields = ['rescued_FN', 'lost_TP', 'introduced_FP', 'removed_FP']
    for cid in cids:
        emean[cid] = {}
        for cls in classes:
            after, before, count = metrics[cid, cls, 'E_mean'], metrics[cid, cls, 'AD_P'], change_summary[cid, cls]
            emean[cid][cls] = dict(AD_P={f: float(before[f]) for f in fields},
                E_mean={f: float(after[f]) for f in fields},
                delta={f: float(after[f]) - float(before[f]) for f in fields},
                decision_changes={f: int(count[f]) for f in changefields})
    for change in changefields:
        rows = [r for r in changes if r['change'] == change]
        counts = Counter(r['image'] for r in rows)
        counters[change] = dict(repeated_seed_decisions=len(rows), unique_images=len(counts),
            image_multiplicity=dict(sorted(counts.items())), by_class=dict(Counter(r['class_name'] for r in rows)),
            by_seed=dict(Counter(r['configuration'] for r in rows)))
    joint = {(r['configuration'], r['class_name'], r['arm']): r for r in csvread(out / 'joint_detection.csv')}
    local = defaultdict(bool)
    for row in csvread(hot / 'pixel_components.csv.gz'):
        if row['arm'] == 'M' and row['resolution'] == 'original':
            local[row['configuration'], row['image']] |= float(row['coverage']) > 0
    jointdecomp = {}
    for arm in ('E_mean', 'E_max', 'E_soft', 'AD_B1', 'AD_B2', 'AD_B3', 'AD_B4'):
        jointdecomp[arm] = {}
        for cid in cids:
            jointdecomp[arm][cid] = {}
            for cls in classes:
                counts = Counter()
                for row in primary:
                    if row['configuration'] != cid or row['class_name'] != cls or row['role'] != 'test' or not labels[row['image']]:
                        continue
                    before, after = row['decisions']['AD_P'], row['decisions'][arm]
                    hit = local[cid, row['image']]
                    if before != after:
                        counts[('rescued' if after else 'lost') + ('_with_AD_GT_hit' if hit else '_without_AD_GT_hit')] += 1
                counts = {k: counts[k] for k in ('rescued_with_AD_GT_hit', 'rescued_without_AD_GT_hit',
                    'lost_with_AD_GT_hit', 'lost_without_AD_GT_hit')}
                before, after = joint[cid, cls, 'AD_P'], joint[cid, cls, arm]
                keys = ('image_TP', 'local_any_hit_images', 'joint_TP', 'image_TP_without_GT_hit')
                value = dict(AD_P={k: int(before[k]) for k in keys}, candidate={k: int(after[k]) for k in keys}, transition_counts=counts)
                value['delta'] = {k: value['candidate'][k] - value['AD_P'][k] for k in keys}
                assert value['delta']['joint_TP'] == counts['rescued_with_AD_GT_hit'] - counts['lost_with_AD_GT_hit']
                jointdecomp[arm][cid][cls] = value
    checks = dict(D035_primary_old_arm_exact_score_and_decision_pairs=parity, test_image_ids_per_seed=960,
        anomaly_images_per_seed=600, normal_images_per_seed=360, frozen_candidate_scores_changed=0,
        new_candidate_formulas=0, deployable_thresholds_produced=0, gpu_jobs=0, new_model_forward=0)
    result = dict(status='DESCRIPTIVE_EXPOSED_DEVELOPMENT_DATA_DIAGNOSTICS_ONLY', source_sha256=sources,
        checks=checks, method=dict(
            oracle_warning='TEST-LABEL ORACLE: attained recall on previously frozen continuous-score ROC at a test FPR cap. Uses normal/anomaly test labels, reports no deployable threshold, is neither new candidate nor confirmation. Cannot be substituted into any frozen engineering gate.',
            fixed_FPR_caps=budgets,
            unit='per-class per-seed ROC; descending equal-score groups added whole, no tie interpolation/randomization. Maximum attainable TP with FP<=floor(cap*Nnormal); smallest FP at equal TP. Macro = unweighted mean over six classes, then three seeds.',
            sampling_scope='Same 960 exposed development images; 17 normal splits and three seeds are dependent reuse, not independent tests. All normal-fit and candidate scores remain frozen.',
            interpretation='An oracle gap indicates score ordering has recoverable operating-point room on this sample, not that a normal-only calibration method can attain it out of sample. Low-FPR ordering and global AUROC may diverge.'),
        E_mean_primary_per_seed_class=emean, E_mean_changes_concentration=counters,
        D040_oracle_per_split_seed_class_arm=oracles, D040_oracle_macro_summary=oracle_summary,
        D035_oracle_per_configuration_class_arm=d035, D040_primary_macro=read(out / 'macro.json')['primary'],
        joint_AD_map_decomposition=jointdecomp, component_joint_existing=csvread(out / 'component_joint.csv'),
        small_defect_strata_existing=csvread(out / 'small_defect_strata.csv'))

    checked, error = 0, 0
    for split, block in oracles.items():
        rows = read(out / 'scores' / f'{split}.json.gz')
        grouped = defaultdict(list)
        for row in rows:
            if row['role'] == 'test':
                grouped[row['configuration'], row['class_name']].append(row)
        for (cid, cls), rows in grouped.items():
            ys = [labels[r['image']] for r in rows]
            for arm, observations in block[cid][cls].items():
                fpr, tpr, _ = roc_curve(ys, [r['scores'][arm] for r in rows], drop_intermediate=False)
                for observation in observations.values():
                    cap = observation['allowed_FP_floor'] / observation['normal_images']
                    keep = fpr <= cap + 1e-12
                    best = float(tpr[keep].max())
                    least = float(fpr[keep & (tpr == best)].min())
                    difference = max(abs(best - observation['recall']), abs(least - observation['attained_fpr']))
                    error = max(error, difference)
                    assert difference < 1e-14
                    checked += 1
    checks['independent_sklearn_ROC_point_checks'] = checked
    checks['independent_sklearn_ROC_max_absolute_error'] = error
    primary_oracles = oracles['primary']
    result['compact_primary_class_summary'] = {}
    for cls in classes:
        row = {}
        for arm in ('AD_B2', 'AD_B4', 'AD_P', 'AC_P', 'E_mean', 'E_soft'):
            row[arm + '_oracle_recall_at_test_fpr_le_5percent'] = statistics.mean(primary_oracles[cid][cls][arm]['0.05']['recall'] for cid in cids)
        row['E_mean_frozen_operating_recall'] = statistics.mean(emean[cid][cls]['E_mean']['recall'] for cid in cids)
        row['E_mean_frozen_operating_fpr'] = statistics.mean(emean[cid][cls]['E_mean']['fpr'] for cid in cids)
        row['E_mean_changes'] = {k: sum(emean[cid][cls]['decision_changes'][k] for cid in cids) for k in changefields}
        row['E_mean_joint_delta'] = sum(jointdecomp['E_mean'][cid][cls]['delta']['joint_TP'] for cid in cids)
        result['compact_primary_class_summary'][cls] = row
    result['compact_oracle5_sensitivity'] = {arm: dict(
        primary=oracle_summary['primary'][arm]['0.05']['recall'],
        minimum_over_same17splits=min(oracle_summary[s][arm]['0.05']['recall'] for s in oracle_summary),
        maximum_over_same17splits=max(oracle_summary[s][arm]['0.05']['recall'] for s in oracle_summary),
        splits_with_recall_above_AD_P=sum(oracle_summary[s][arm]['0.05']['recall'] > oracle_summary[s]['AD_P']['0.05']['recall'] for s in oracle_summary))
        for arm in oracle_summary['primary']}
    result['compact_oracle5_primary_counts'] = {arm: dict(
        TP_sum_reused_seed_decisions=sum(primary_oracles[cid][cls][arm]['0.05']['TP'] for cid in cids for cls in classes),
        FP_sum_reused_seed_decisions=sum(primary_oracles[cid][cls][arm]['0.05']['FP'] for cid in cids for cls in classes))
        for arm in oracle_summary['primary']}
    assert all(sha(root / path) == digest for path, digest in sources.items())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--output', type=Path, default=Path('/tmp/p3_direction_metrics.json'))
    args = parser.parse_args()
    root, target = args.root.resolve(), args.output.resolve()
    assert root not in target.parents or 'course_p3_crossmodel_v1' not in target.parts, 'Do not write into frozen D040 output directory'
    result = analyze(root)
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if target.exists():
        assert target.read_text() == rendered, 'Existing diagnostics differ; preserve and select a new output path'
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered)
    print(json.dumps(dict(status=result['status'], output=str(target), output_sha256=sha(target),
                          script_sha256=sha(Path(__file__)), checks=result['checks']), ensure_ascii=False))


if __name__ == '__main__':
    main()
