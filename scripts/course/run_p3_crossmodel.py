"""Freeze and score D039's fixed cache matrix before a separate label evaluation.

The scorer reads only existing scalar features, normal IDs and old unlabeled
score exports. It never decodes a test label/mask or performs model inference.
"""
from pathlib import Path
import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
import os
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from research.course.p3_crossmodel import (AC, CONFIGS, SPLITS, EXPERT_ARMS, FUSION_ARMS,
    ARMS, DegenerateNormalScale, score_expert, fuse)
from research.course.p3_readout import normal_threshold

OLD = ROOT / 'research/outputs/course_p3_readout_v1'
HOTSPOT = ROOT / 'research/outputs/course_p3_hotspot_v1'
OUT = ROOT / 'research/outputs/course_p3_crossmodel_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def gzread(path):
    with gzip.open(path, 'rt') as stream:
        return json.load(stream)


def immutable_bytes(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError(f'Existing frozen artifact differs; preserve it: {path}')
    else:
        # Exclusive creation prevents a concurrent process from replacing output.
        with path.open('xb') as stream:
            stream.write(payload)


def write(path, value):
    immutable_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode())


def gzwrite(path, value):
    stream = io.BytesIO()
    with gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as zipped:
        zipped.write(json.dumps(value, ensure_ascii=False, allow_nan=False).encode())
    immutable_bytes(path, stream.getvalue())


def old_paths(split):
    if split == 'primary':
        return OLD / 'scores.json.gz', OLD / 'parameters.json'
    return HOTSPOT / f'stability/scores/{split}.json.gz', HOTSPOT / f'stability/parameters/{split}.json'


def check_frozen():
    protocol = read(OUT / 'execution_protocol.json')
    assert protocol['splits'] == list(SPLITS) and protocol['arms'] == list(ARMS)
    assert protocol['temperature'] == 1. and protocol['expert_weights'] == [.5, .5]
    for name, expected in protocol['source_sha256'].items():
        assert sha(ROOT / name) == expected, ('Frozen source changed', name)
    return protocol


def validate_sources(features, splits):
    assert len(features) == 6240 and set(splits) == set(SPLITS)
    assert {row['configuration'] for row in features} == {AC, *CONFIGS}
    assert len({(row['configuration'], row['image']) for row in features}) == 6240
    assert all('label' not in row and 'mask' not in row for row in features)
    classes = sorted({row['class_name'] for row in features})
    assert len(classes) == 6
    ids = {}
    for cid in (AC, *CONFIGS):
        group = [row for row in features if row['configuration'] == cid]
        assert Counter(row['role'] for row in group) == {'test': 960, 'calibration': 600}
        ids[cid] = {(row['class_name'], row['image'], row['role']) for row in group}
        assert ids[cid] == ids[AC]
    for split in SPLITS:
        assert set(splits[split]) == set(classes)
        for cls, group in splits[split].items():
            fit_ids, threshold_ids = group['normal_fit'], group['normal_threshold']
            assert len(fit_ids) == len(set(fit_ids)) == len(threshold_ids) == len(set(threshold_ids)) == 50
            assert not set(fit_ids) & set(threshold_ids)
            calibration = {row['image'] for row in features
                           if row['configuration'] == AC and row['class_name'] == cls
                           and row['role'] == 'calibration'}
            assert set(fit_ids) | set(threshold_ids) == calibration
    return classes


def freeze():
    if (OUT / 'execution_protocol.json').exists():
        check_frozen()
        print('Existing D039 execution protocol verified', flush=True)
        return
    features = gzread(OLD / 'scalar_features.json.gz')
    splits = read(HOTSPOT / 'normal_splits.json')
    classes = validate_sources(features, splits)
    write(OUT / 'normal_splits.json', splits)
    source_paths = [
        ROOT / 'docs/P3_CROSS_MODEL_PLAN.md',
        ROOT / 'docs/P3_CROSS_MODEL_EXECUTION.md',
        ROOT / 'research/course/p3_crossmodel.py', ROOT / 'research/course/p3_readout.py',
        ROOT / 'research/course/metrics.py',
        ROOT / 'scripts/course/run_p3_crossmodel.py',
        ROOT / 'scripts/course/evaluate_p3_crossmodel.py',
        ROOT / 'scripts/course/report_p3_crossmodel.py',
        ROOT / 'scripts/course/verify_p3_crossmodel.py',
        ROOT / 'scripts/course/audit_p3_crossmodel_cache.py',
        ROOT / 'tests/test_p3_crossmodel.py',
        ROOT / 'research/outputs/course_p1p2/manifest.json',
        ROOT / 'research/outputs/course_p1p2/efficiency_receipt.json',
        ROOT / 'research/outputs/course_p1p2/tables/efficiency.csv',
        ROOT / 'research/outputs/course_p1p2/benchmarks/benchmark_ac_common448.json',
        ROOT / 'research/outputs/course_p1p2/benchmarks/benchmark_ad_common448.json',
        ROOT / 'research/course/protocol.json',
        OLD / 'scalar_features.json.gz', OLD / 'source_inventory.json.gz',
        OLD / 'per_class.csv', OLD / 'macro.json',
        HOTSPOT / 'normal_splits.json', HOTSPOT / 'pixel_components.csv.gz',
        HOTSPOT / 'pixel_macro.json',
        OUT / 'normal_splits.json', OUT / 'source_cache_audit.json',
    ]
    for split in SPLITS:
        source_paths.extend(old_paths(split))
    source_sha256 = {str(path.relative_to(ROOT)): sha(path) for path in source_paths}
    write(OUT / 'execution_protocol.json', {
        'version': 'p3-crossmodel-v1', 'decision': 'D040_EXECUTES_D039',
        'ac_configuration': AC, 'configurations': list(CONFIGS), 'classes': classes,
        'splits': list(SPLITS), 'arms': list(ARMS), 'fusion_arms': list(FUSION_ARMS),
        'primary_arm': 'E_soft', 'primary_anchor': 'AD_P',
        'temperature': 1., 'expert_weights': [.5, .5], 'normal_fit': 50,
        'normal_threshold': 50, 'alpha': .05, 'threshold_rank': 49,
        'strict_threshold': True, 'degenerate_alignment': 'STOP; no epsilon replacement',
        'bootstrap_repetitions': 2000, 'bootstrap_seed': 20261022,
        'source_sha256': source_sha256,
        'records_per_split': 4680, 'source_feature_records': 6240,
        'fit_role': 'calibration', 'test_labels_read_during_scoring': False,
        'localization': 'Alias original AD map; never zero it based on image decision',
        'case_selection': {
            'split': 'primary', 'arms': list(FUSION_ARMS), 'anchor': 'AD_P',
            'introduced_FP': 'All, without cap',
            'rescued_FN_and_lost_TP': 'Per class/seed/arm/kind select smallest hash image; additionally per seed/arm/kind select smallest three hashes across classes; union all selections',
            'hash': "SHA256('p3-crossmodel-cases-v1|' + image)",
            'deduplication': 'By (AD configuration, image), preserving all selection_sources',
            'no_selection_by_score_or_GT_coverage': True,
        },
        'scope': 'Exposed development benchmark; no new forward or training; GPU audit conditional on frozen gates',
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'runtime': {'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
                    'cpu_threads': os.environ.get('OPENBLAS_NUM_THREADS'), 'gpu_used': False},
    })
    print('D039 formulas, source artifacts and all 17 normal splits frozen', flush=True)


def expert_block(block, group):
    byid = {row['image']: i for i, row in enumerate(block)}
    indices = [byid[image] for image in group['normal_fit']]
    assert all(block[index]['role'] == 'calibration' for index in indices)
    base, parameters, u = score_expert(
        [row['global_score'] for row in block], [row['local_max'] for row in block],
        [row['top1'] for row in block], indices)
    return base, parameters, u


def build_split(split, features, groups):
    old_scores_path, old_parameters_path = old_paths(split)
    old_scores = {(row['configuration'], row['image']): row for row in gzread(old_scores_path)}
    old_parameters = read(old_parameters_path)
    results, parameters, timing = [], {}, []
    parity_checks = 0
    for cid in CONFIGS:
        parameters[cid] = {}
        for cls, group in groups.items():
            blocks = {}
            for name, source_cid in [('AC', AC), ('AD', cid)]:
                blocks[name] = [row for row in features
                                if row['configuration'] == source_cid and row['class_name'] == cls]
            ad_byid = {row['image']: row for row in blocks['AD']}
            blocks['AD'] = [ad_byid[row['image']] for row in blocks['AC']]
            combined, expert_parameters, aligned = {}, {}, {}
            for name, source_cid in [('AC', AC), ('AD', cid)]:
                try:
                    base, fitted, aligned[name] = expert_block(blocks[name], group)
                except DegenerateNormalScale as error:
                    error.details = dict(split=split, configuration=cid, class_name=cls,
                                         expert=name, **error.details)
                    raise
                expert_parameters[name] = fitted
                assert fitted['fit'] == old_parameters[source_cid][cls]['fit']
                for arm in EXPERT_ARMS:
                    combined[f'{name}_{arm}'] = base[arm]
            combined.update(fuse(aligned['AC'], aligned['AD']))
            threshold_ids = set(group['normal_threshold'])
            calibration = np.asarray([row['image'] in threshold_ids for row in blocks['AC']])
            assert calibration.sum() == 50
            thresholds = {arm: normal_threshold(combined[arm][calibration]) for arm in ARMS}
            parameters[cid][cls] = dict(experts=expert_parameters, thresholds=thresholds,
                                       normal_fit=group['normal_fit'], normal_threshold=group['normal_threshold'])
            for name, source_cid in [('AC', AC), ('AD', cid)]:
                for arm in EXPERT_ARMS:
                    assert thresholds[f'{name}_{arm}'] == old_parameters[source_cid][cls]['thresholds'][arm]
            for i, (ac_row, ad_row) in enumerate(zip(blocks['AC'], blocks['AD'])):
                assert all(ac_row[key] == ad_row[key] for key in ('image', 'class_name', 'role'))
                decisions = {arm: int(combined[arm][i] > thresholds[arm]) for arm in ARMS}
                for name, source_cid, source_row in [('AC', AC, ac_row), ('AD', cid, ad_row)]:
                    previous = old_scores[source_cid, source_row['image']]
                    assert previous['map_sha256'] == source_row['map_sha256']
                    for arm in EXPERT_ARMS:
                        assert float(combined[f'{name}_{arm}'][i]) == previous['scores'][arm]
                        assert decisions[f'{name}_{arm}'] == previous['decisions'][arm]
                        parity_checks += 1
                results.append(dict(configuration=cid, ac_configuration=AC,
                    class_name=cls, image=ad_row['image'], role=ad_row['role'],
                    map_sha256=ad_row['map_sha256'], ac_map_sha256=ac_row['map_sha256'],
                    localization_configuration=cid,
                    u_ac=float(aligned['AC'][i]), u_ad=float(aligned['AD'][i]),
                    scores={arm: float(combined[arm][i]) for arm in ARMS}, decisions=decisions))
            if split == 'primary':
                # Only warm scalar combination, never end-to-end deployment cost.
                for _ in range(5):
                    fuse(aligned['AC'], aligned['AD'])
                times = []
                for _ in range(50):
                    start = time.perf_counter_ns()
                    fuse(aligned['AC'], aligned['AD'])
                    times.append((time.perf_counter_ns() - start) / 1e6)
                timing.append(dict(configuration=cid, class_name=cls, batch_records=len(blocks['AC']),
                    repeats=50, warmup=5, three_fusion_arms_batch_ms_p50=float(np.median(times)),
                    three_fusion_arms_batch_ms_p95=float(np.quantile(times, .95))))
    assert len(results) == 4680 and parity_checks == 46800
    assert len({(row['configuration'], row['image']) for row in results}) == 4680
    return results, parameters, parity_checks, timing


def score():
    protocol = check_frozen()
    receipt_path = OUT / 'score_receipt.json'
    if receipt_path.exists():
        receipt = read(receipt_path)
        assert receipt['protocol_sha256'] == sha(OUT / 'execution_protocol.json')
        for split in SPLITS:
            assert sha(OUT / f'scores/{split}.json.gz') == receipt['scores_sha256'][split]
            assert sha(OUT / f'parameters/{split}.json') == receipt['parameters_sha256'][split]
        assert sha(OUT / 'scalar_timing.json') == receipt['scalar_timing_sha256']
        print('All 17 existing score exports and parameters verified', flush=True)
        return
    if (OUT / 'degenerate_scale_receipt.json').exists():
        raise RuntimeError('Frozen candidate stopped for degenerate scale; do not auto-resume')
    features = gzread(OLD / 'scalar_features.json.gz')
    splits = read(OUT / 'normal_splits.json')
    validate_sources(features, splits)
    hashes, parameter_hashes, parity_count, timing = {}, {}, 0, []
    for split in SPLITS:
        try:
            rows, parameters, checked, split_timing = build_split(split, features, splits[split])
        except DegenerateNormalScale as error:
            write(OUT / 'degenerate_scale_receipt.json', {
                'status': 'DEGENERATE_NORMAL_SCALE', 'details': error.details,
                'protocol_sha256': sha(OUT / 'execution_protocol.json'),
                'completed_unlabeled_splits': list(hashes), 'candidate_can_pass': False,
                'baseline_exports_preserved': [str(old_paths(s)[0].relative_to(ROOT)) for s in SPLITS],
                'labels_read': False, 'new_model_forward': 0, 'gpu_used': False,
            })
            raise
        score_path, parameter_path = OUT / f'scores/{split}.json.gz', OUT / f'parameters/{split}.json'
        gzwrite(score_path, rows)
        write(parameter_path, parameters)
        hashes[split], parameter_hashes[split] = sha(score_path), sha(parameter_path)
        parity_count += checked
        timing.extend(split_timing)
        print(f'{split}: 4680 paired records frozen; 46800 old control scores/decisions match', flush=True)
    # Timing is not part of score determinism; retain the first complete run.
    timing_path = OUT / 'scalar_timing.json'
    if not timing_path.exists():
        write(timing_path, {'scope': 'Warm CPU scalar combination only, three fusion arms together; excludes fit, I/O, encoder, bank, model loading and end-to-end latency',
            'protocol_sha256': sha(OUT / 'execution_protocol.json'),
            'gpu_used': False, 'measurements': timing, 'runtime': protocol['runtime']})
    else:
        assert read(timing_path)['protocol_sha256'] == sha(OUT / 'execution_protocol.json')
    check_frozen()
    write(receipt_path, {
        'status': 'ALL_SCORES_FROZEN_BEFORE_LABEL_EVALUATION',
        'protocol_sha256': sha(OUT / 'execution_protocol.json'), 'splits': list(SPLITS),
        'configurations': list(CONFIGS), 'arms': list(ARMS), 'records_per_split': 4680,
        'scores_sha256': hashes, 'parameters_sha256': parameter_hashes,
        'scalar_timing_sha256': sha(timing_path), 'baseline_score_decision_checks': parity_count,
        'score_decision_pairs_exported': len(SPLITS) * 4680 * len(ARMS),
        'fit_parameter_groups': len(SPLITS) * len(CONFIGS) * 6,
        'thresholds_exported': len(SPLITS) * len(CONFIGS) * 6 * len(ARMS),
        'test_labels_read': False, 'gt_masks_read': 0, 'new_model_forward': 0,
        'training_steps': 0, 'gpu_used': False, 'maps_modified': False,
    })
    print('All fixed splits ready for separate label evaluation', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'score'))
    args = parser.parse_args()
    {'freeze': freeze, 'score': score}[args.stage]()


if __name__ == '__main__':
    main()
