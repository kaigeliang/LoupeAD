"""Read-only diagnosis of the frozen crossmodel ablation, all classes/seeds.

No new candidate score, threshold, fit, prediction, or model operation is run.
Threshold owners are looked up in existing normal calibration exports. The AD
threshold is only expressed in its already-frozen aligned u_D score units.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path


OUT = 'research/outputs/course_p3_crossmodel_v1'
CONFIGS = tuple(f'ad_common448_k4_s{s}' for s in (17, 29, 43))
ARMS = ('E_mean', 'E_max', 'E_soft')
METRICS = ('image_auroc', 'image_ap', 'fpr', 'recall')
COUNTS = ('TP', 'FP', 'FN', 'TN')
CHANGES = ('rescued_FN', 'lost_TP', 'introduced_FP', 'removed_FP')
SOURCE_NAMES = (
    'execution_protocol.json', 'score_receipt.json', 'evaluation_receipt.json',
    'scores/primary.json.gz', 'parameters/primary.json', 'per_class.csv',
    'macro.json', 'decision_change_summary.csv', 'joint_detection.csv',
    'component_joint.csv', 'small_defect_strata.csv',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    path = Path(path)
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        return json.load(stream)


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def numeric(row, fields, integers=()):
    return {field: int(row[field]) if field in integers else float(row[field]) for field in fields}


def comparison(baseline, candidate, fields, integers=()):
    before, after = numeric(baseline, fields, integers), numeric(candidate, fields, integers)
    return dict(baseline=before, candidate=after, delta={k: after[k] - before[k] for k in fields})


def analyze(root):
    directory = root / OUT
    inputs = {f'{OUT}/{name}': sha(directory / name) for name in SOURCE_NAMES}
    protocol = read(directory / 'execution_protocol.json')
    for name, digest in protocol['source_sha256'].items():
        assert sha(root / name) == digest, ('Frozen experiment source changed', name)
    score_receipt = read(directory / 'score_receipt.json')
    assert score_receipt['status'] == 'ALL_SCORES_FROZEN_BEFORE_LABEL_EVALUATION'
    assert score_receipt['protocol_sha256'] == sha(directory / 'execution_protocol.json')
    assert sha(directory / 'scores/primary.json.gz') == score_receipt['scores_sha256']['primary']
    assert sha(directory / 'parameters/primary.json') == score_receipt['parameters_sha256']['primary']
    evaluation = read(directory / 'evaluation_receipt.json')
    for name in SOURCE_NAMES:
        if name in evaluation['output_sha256']:
            assert sha(directory / name) == evaluation['output_sha256'][name], name
    scored = read(directory / 'scores/primary.json.gz')
    parameters = read(directory / 'parameters/primary.json')
    metrics = {(r['configuration'], r['class_name'], r['arm']): r
               for r in rows(directory / 'per_class.csv') if r['split_id'] == 'primary'}
    changes = {(r['configuration'], r['class_name'], r['arm']): r
               for r in rows(directory / 'decision_change_summary.csv') if r['comparator'] == 'AD_P'}
    joint = {(r['configuration'], r['class_name'], r['arm']): r
             for r in rows(directory / 'joint_detection.csv')}
    components = {(r['configuration'], r['class_name'], r['arm'], r['size_group']): r
                  for r in rows(directory / 'component_joint.csv')}
    strata = {(r['configuration'], r['class_name'], r['arm'], r['stratum']): r
              for r in rows(directory / 'small_defect_strata.csv')}
    macros = read(directory / 'macro.json')['primary']
    by = {(r['configuration'], r['image']): r for r in scored}
    assert len(by) == len(scored) == 4680
    result = dict(
        status='READ_ONLY_COMPLETE_FROZEN_RESULT_DIAGNOSIS',
        scope='All18 pair/class groups, all3 frozen fusion arms versus AD_P; primary only. No method or parameter selection.',
        input_sha256=inputs, script_sha256=sha(Path(__file__)), pairs={}, seed_aggregate={},
        interpretive_limits=[
            'Threshold owners are existing calibration observations, not newly selected or re-estimated thresholds.',
            'AD_P_threshold_in_uD_units is only an affine change of units with frozen median/IQR; fusion and single-expert thresholds are not interchangeable.',
            'Normal IQR alignment controls central scale, not equality of the normal upper tails.',
            'Joint detection uses unchanged original AD maps and previously frozen GT component coverage. Image classification gain is not proof of correct localization.',
            'GT coverage/size are retrospective diagnostics and must not route runtime experts or tune a threshold.',
            'All seed counts reuse the same960 development images; totals are repeated decisions, not independent images.',
            'Descriptive threshold behavior does not establish the visual cause of a normal outlier or a universally causal bottleneck.',
        ],
        new_candidate_scores_computed=0, new_thresholds_fitted=0,
        new_model_forward=0, gpu_used=False, frozen_files_modified=False,
    )

    def local_diagnostics(cid, cls, arm):
        before, after = joint[cid, cls, 'AD_P'], joint[cid, cls, arm]
        jf = ('anomaly_images', 'image_TP', 'local_any_hit_images', 'joint_TP',
              'joint_recall', 'image_TP_without_GT_hit')
        block = dict(joint_detection=comparison(before, after, jf, tuple(f for f in jf if f != 'joint_recall')),
                     component_sizes={}, image_size_strata={})
        assert before['map_configuration'] == after['map_configuration'] == cid
        assert before['local_any_hit_images'] == after['local_any_hit_images']
        for size in ('ALL', '<=1patch', '<=4patches', '>4patches'):
            old, new = (cid, cls, 'AD_P', size), (cid, cls, arm, size)
            assert (old in components) == (new in components)
            if old in components:
                fields = ('components', 'local_any_hit', 'joint_any_hit', 'joint_any_hit_fraction', 'local_any_hit_fraction')
                block['component_sizes'][size] = comparison(components[old], components[new], fields,
                                                            ('components', 'local_any_hit', 'joint_any_hit'))
                assert components[old]['local_any_hit'] == components[new]['local_any_hit']
        for size in ('has_small_component', 'only_larger_components'):
            old, new = (cid, cls, 'AD_P', size), (cid, cls, arm, size)
            assert (old in strata) == (new in strata)
            if old in strata:
                fields = ('anomaly_images', 'TP', 'FN', 'recall', 'joint_TP')
                block['image_size_strata'][size] = comparison(strata[old], strata[new], fields,
                                                             ('anomaly_images', 'TP', 'FN', 'joint_TP'))
        return block

    owners_count = 0
    for cid in CONFIGS:
        result['pairs'][cid] = dict(classes={}, all_classes={})
        assert len(parameters[cid]) == 6
        for cls, par in parameters[cid].items():
            normal_ids = par['normal_threshold']
            assert len(normal_ids) == len(set(normal_ids)) == 50
            normals = [by[cid, image] for image in normal_ids]
            assert all(r['role'] == 'calibration' and r['class_name'] == cls for r in normals)
            align = par['experts']['AD']['alignment']
            ad_tau = par['thresholds']['AD_P']
            u_tau = (ad_tau - align['median']) / align['scale']
            block = dict(AD_P_original_threshold=ad_tau, AD_P_threshold_in_uD_units=u_tau,
                         frozen_AD_alignment=align, arms={})
            for arm in ARMS:
                tau = par['thresholds'][arm]
                tied = sorted((r for r in normals if r['scores'][arm] == tau), key=lambda r: r['image'])
                below = sum(r['scores'][arm] < tau for r in normals)
                above = sum(r['scores'][arm] > tau for r in normals)
                assert tied and below < 49 <= below + len(tied)
                assert below + above + len(tied) == 50
                owners_count += len(tied)
                owners = [dict(image=r['image'], existing_fusion_score=r['scores'][arm],
                               existing_u_ac=r['u_ac'], existing_u_ad=r['u_ad'],
                               existing_AD_P_score=r['scores']['AD_P'],
                               existing_AC_P_score=r['scores']['AC_P']) for r in tied]
                count = numeric(changes[cid, cls, arm], CHANGES, CHANGES)
                perf = comparison(metrics[cid, cls, 'AD_P'], metrics[cid, cls, arm], (*METRICS, *COUNTS), COUNTS)
                assert perf['delta']['TP'] == count['rescued_FN'] - count['lost_TP']
                assert perf['delta']['FP'] == count['introduced_FP'] - count['removed_FP']
                block['arms'][arm] = dict(
                    metrics=perf, decision_changes_vs_AD_P=count,
                    frozen_threshold=dict(value=tau, selected_order_statistic_one_based=49,
                        normal_calibration_count=50, strictly_below=below, equal=len(tied), strictly_above=above,
                        owner_images_including_all_ties=owners),
                    **local_diagnostics(cid, cls, arm))
            result['pairs'][cid]['classes'][cls] = block
        for arm in ARMS:
            counts = {field: sum(result['pairs'][cid]['classes'][cls]['arms'][arm]['decision_changes_vs_AD_P'][field]
                                 for cls in parameters[cid]) for field in CHANGES}
            result['pairs'][cid]['all_classes'][arm] = dict(
                metrics=comparison(macros[cid]['AD_P'], macros[cid][arm], (*METRICS, 'micro_fpr', *COUNTS), COUNTS),
                decision_changes_vs_AD_P=counts, **local_diagnostics(cid, 'ALL', arm))
    for arm in ARMS:
        aggregates = {field: sum(result['pairs'][cid]['all_classes'][arm]['decision_changes_vs_AD_P'][field]
                                 for cid in CONFIGS) for field in CHANGES}
        joint_counts = {}
        for field in ('joint_TP', 'image_TP_without_GT_hit'):
            before = sum(int(joint[cid, 'ALL', 'AD_P'][field]) for cid in CONFIGS)
            after = sum(int(joint[cid, 'ALL', arm][field]) for cid in CONFIGS)
            joint_counts[field] = dict(baseline=before, candidate=after, delta=after-before)
        perclass = {}
        for cls in parameters[CONFIGS[0]]:
            perclass[cls] = {field: sum(result['pairs'][cid]['classes'][cls]['arms'][arm]['decision_changes_vs_AD_P'][field]
                                       for cid in CONFIGS) for field in CHANGES}
        result['seed_aggregate'][arm] = dict(
            metrics=comparison(macros['ad_k4_mean']['AD_P'], macros['ad_k4_mean'][arm], (*METRICS, 'micro_fpr', *COUNTS), COUNTS),
            decision_changes_vs_AD_P=aggregates, per_class_decision_changes=perclass,
            joint_decision_totals=joint_counts)
    assert all(sha(root / name) == digest for name, digest in inputs.items())
    result['checks'] = dict(pair_class_groups=18, fusion_threshold_groups=54,
                            threshold_owner_rows_including_ties=owners_count,
                            normal_threshold_rank_verified=49, all_frozen_sources_unchanged=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, default=Path(OUT) / 'failure_analysis.json')
    args = parser.parse_args()
    root = args.root.resolve()
    target = args.output if args.output.is_absolute() else root / args.output
    value = analyze(root)
    rendered = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if target.exists():
        assert target.read_text() == rendered, 'Existing diagnosis differs; preserve it and use a new output path'
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered)
    print(json.dumps(dict(status=value['status'], output=str(target), sha256=sha(target), checks=value['checks'])))


if __name__ == '__main__':
    main()
