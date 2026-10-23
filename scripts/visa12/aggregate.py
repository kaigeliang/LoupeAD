"""Aggregate signed new-six rows; old-six inclusion requires verified reuse lineage."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from research.course.visa12_baselines.common import (
    ROOT, RUN, PROTOCOL, MANIFEST, OUT, protocol, configurations,
    config_id, read, save, sha,
)
from scripts.visa12.evaluate import code_signature, digest, metric_environment

METRICS = ['image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap',
           'aupro_005', 'aupro_030', 'fpr', 'recall']
OLD_CLASSES = ['candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum']


def csvwrite(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def validate_metrics(value, samples, cls):
    test = [s for s in samples if s['class_name'] == cls and s['role'] == 'test']
    if value.get('calibration_normals') != 100:
        raise ValueError(f'{cls}: unexpected calibration budget')
    if value.get('normal_images') != sum(s['label'] == 0 for s in test):
        raise ValueError(f'{cls}: normal test count differs from frozen manifest')
    if value.get('anomaly_images') != sum(s['label'] == 1 for s in test):
        raise ValueError(f'{cls}: anomaly test count differs from frozen manifest')
    if value.get('metric_resolution') != [448, 448]:
        raise ValueError(f'{cls}: incompatible metric resolution')
    if any(not np.isfinite(value[n]) or not -1e-9 <= value[n] <= 1 + 1e-9 for n in METRICS):
        raise ValueError(f'{cls}: invalid metric value')
    if value.get('target_calibration_alpha') != .05:
        raise ValueError(f'{cls}: incompatible threshold rule')


def read_new_rows(p, m):
    metrics, missing, signatures = {}, [], {}
    sources = code_signature()
    for cid in configurations(p):
        for cls in m['classes']:
            path = OUT / 'metrics' / cid / f'{cls}.json'
            if not path.is_file():
                missing.append([cid, cls])
                continue
            row = read(path)
            expected = dict(configuration=cid, class_name=cls,
                            protocol_sha256=sha(PROTOCOL), manifest_sha256=sha(MANIFEST),
                            source_sha256=sources, metric_environment=metric_environment(),
                            run_identity_sha256=sha(RUN/'run_identity.json'),
                            status='EVALUATED', verification_status='VERIFIED')
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Stale/unverified evaluation row: {path}')
            detail = ROOT / row['detail_path']
            if not detail.resolve().is_relative_to(RUN.resolve()) or sha(detail) != row['detail_sha256']:
                raise ValueError(f'Evaluation detail hash/path mismatch: {path}')
            full = read(detail)
            if (full.get('metrics') != row['metrics'] or
                    digest(full['inputs']) != row['input_signature_sha256'] or
                    full['input_signature_sha256'] != row['input_signature_sha256']):
                raise ValueError(f'Inconsistent detailed evaluation: {path}')
            validate_metrics(row['metrics'], m['samples'], cls)
            metrics.setdefault(cid, {})[cls] = row['metrics']
            signatures[str(path.relative_to(ROOT))] = sha(path)
    return metrics, missing, signatures


def read_old_rows(receipt_path, p, full_manifest):
    if receipt_path is None or not receipt_path.is_file():
        return {}, dict(status='UNVERIFIED', reason='verified reuse_receipt not available')
    receipt = read(receipt_path)
    status = receipt.get('verification_status')
    if status != 'VERIFIED':
        return {}, dict(status='UNVERIFIED', receipt_status=status,
                        reason='reuse receipt is not VERIFIED', receipt_sha256=sha(receipt_path))
    if (set(receipt.get('reusable_classes', [])) != set(OLD_CLASSES) or
            set(receipt.get('reusable_configurations', [])) != set(configurations(p))):
        raise ValueError('VERIFIED reuse receipt does not cover the full frozen old-six matrix')
    artifact = receipt['artifacts']['metrics_by_class']
    path = ROOT / artifact['path']
    if (not path.resolve().is_relative_to(ROOT.resolve()) or
            sha(path) != artifact['sha256']):
        raise ValueError('Reused old-six metrics artifact hash/path mismatch')
    old = read(path)
    if set(old) != set(configurations(p)):
        raise ValueError('Old-six metrics contain unexpected/missing configurations')
    for cid, classes in old.items():
        if set(classes) != set(OLD_CLASSES):
            raise ValueError(f'Old-six class coverage mismatch: {cid}')
        for cls, value in classes.items():
            validate_metrics(value, full_manifest['samples'], cls)
    return old, dict(status='VERIFIED', receipt_path=str(receipt_path),
                     receipt_sha256=sha(receipt_path), metrics_path=artifact['path'],
                     metrics_sha256=artifact['sha256'],
                     pixel_metrics_recomputed=receipt.get('pixel_metrics_recomputed', False),
                     pixel_metrics='verification scope is stated in the linked reuse receipt')


def config_fields(cid):
    match = re.fullmatch(r'ad_(common448|native_ad448)_k(\d+)_s(\d+)', cid)
    if match:
        return dict(method='ad', track=match[1], shot=int(match[2]), seed=int(match[3]))
    for method in ['template_noalign', 'template', 'ae', 'ac']:
        if cid.startswith(method + '_'):
            return dict(method=method, track=cid[len(method)+1:],
                        shot=4 if method.startswith('template') else 0,
                        seed=17 if method in ['template', 'template_noalign', 'ae'] else None)
    raise ValueError(f'Unknown configuration: {cid}')


def cohort_summary(metrics, classes, p):
    return {cid: {name: float(np.mean([by_class[cls][name] for cls in classes]))
                  for name in METRICS}
            for cid in configurations(p) for by_class in [metrics.get(cid, {})]
            if all(cls in by_class for cls in classes)}


def mean_std_rows(summary, cohort, p):
    rows = []
    for cid, value in summary.items():
        fields = config_fields(cid)
        if fields['method'] == 'ad':
            continue
        rows.append(dict(cohort=cohort, method=fields['method'], track=fields['track'],
                         shot=fields['shot'], reference_seed_runs=1,
                         **{n+'_mean': value[n] for n in METRICS},
                         **{n+'_std': None for n in METRICS}))
    for track in ['common448', 'native_ad448']:
        for shot in p['shots']:
            ids = [config_id('ad', track, shot, seed) for seed in p['seeds']]
            if not all(cid in summary for cid in ids):
                continue
            row = dict(cohort=cohort, method='ad', track=track, shot=shot,
                       reference_seed_runs=len(ids))
            for name in METRICS:
                values = [summary[cid][name] for cid in ids]
                row[name+'_mean'] = float(np.mean(values))
                row[name+'_std'] = float(np.std(values, ddof=1))
            rows.append(row)
    return rows


def _aggregate(reuse_receipt=None):
    p, m = protocol()
    if len(m['classes']) != 6 or set(m['classes']) & set(OLD_CLASSES):
        raise ValueError('Aggregation expects the six frozen added classes')
    full_manifest = read(MANIFEST)
    new, missing, signatures = read_new_rows(p, m)
    old, reuse = read_old_rows(reuse_receipt, p, full_manifest)
    merged = {cid: {**old.get(cid, {}), **new.get(cid, {})}
              for cid in configurations(p) if cid in old or cid in new}
    cohorts = {'new6': list(m['classes'])}
    if old:
        cohorts.update(old6=OLD_CLASSES, all12=OLD_CLASSES+list(m['classes']))
    summaries = {cohort: cohort_summary(merged, classes, p)
                 for cohort, classes in cohorts.items()}
    macro_rows = [row for cohort, summary in summaries.items()
                  for row in mean_std_rows(summary, cohort, p)]
    per_class, seed_rows = [], []
    for cid, classes in merged.items():
        for cls, values in classes.items():
            per_class.append(dict(configuration=cid, class_name=cls,
                                  cohort='old6' if cls in OLD_CLASSES else 'new6',
                                  **config_fields(cid), **{n:values[n] for n in METRICS},
                                  image_threshold=values['threshold'], map_threshold=values['map_threshold'],
                                  normal_images=values['normal_images'], anomaly_images=values['anomaly_images'],
                                  calibration_normals=values['calibration_normals']))
    for cls in [*OLD_CLASSES, *list(m['classes'])]:
        single = {cid: values[cls] for cid, values in merged.items() if cls in values}
        for row in mean_std_rows(single, 'old6' if cls in OLD_CLASSES else 'new6', p):
            if row['method'] == 'ad':
                seed_rows.append(dict(class_name=cls, **row))
    review = [[cid, cls] for cid, classes in merged.items() for cls, value in classes.items()
              if value['approximation_status'].startswith('REVIEW')]
    if missing:
        status = 'PARTIAL_NEW_SIX'
    elif old:
        status = 'TWELVE_CLASSES_EVALUATED'
    else:
        status = 'NEW_SIX_EVALUATED_OLD_SIX_UNVERIFIED'
    receipt = dict(schema='visa12-aggregate-v1', status=status,
                   evidence_type='OUR_EXPERIMENT', verification_status='VERIFIED',
                   scope='P1/P2 only; not P3, AD2, report integration or course submission',
                   protocol_sha256=sha(PROTOCOL), manifest_sha256=sha(MANIFEST),
                   source_sha256={**code_signature(), str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))},
                   metric_row_sha256=signatures, old_six_reuse=reuse,
                   expected_new_class_configurations=len(configurations(p))*len(m['classes']),
                   evaluated_new_class_configurations=sum(len(x) for x in new.values()),
                   missing_class_configurations=missing,
                   complete_macro_configurations={c:len(s) for c,s in summaries.items()},
                   binning_review_required=review,
                   aggregation='equal-class macro per seed; AD mean/sample std ddof=1 over frozen three seeds; no partial-cohort macro',
                   report_readiness='evaluation/export only; efficiency and independent result verification remain separate',
                   prior_exposure='old six developed; pcb1/macaroni1 include labelled pilot; not a certified unseen holdout')
    OUT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    save(OUT/'metrics_by_class.json', merged)
    save(OUT/'summary.json', summaries)
    stats_columns = ['cohort','method','track','shot','reference_seed_runs'] + [n+'_mean' for n in METRICS] + [n+'_std' for n in METRICS]
    csvwrite(OUT/'tables/macro_mean_std.csv', macro_rows, stats_columns)
    csvwrite(OUT/'tables/ad_per_class_mean_std.csv', seed_rows, ['class_name']+stats_columns)
    class_columns = ['configuration','class_name','cohort','method','track','shot','seed']+METRICS+['image_threshold','map_threshold','normal_images','anomaly_images','calibration_normals']
    csvwrite(OUT/'tables/per_class_all_configurations.csv', per_class, class_columns)
    # The final receipt authenticates the complete set of compact outputs.
    receipt['output_sha256'] = {str(path.relative_to(OUT)):sha(path) for path in
        [OUT/'metrics_by_class.json', OUT/'summary.json', OUT/'tables/macro_mean_std.csv',
         OUT/'tables/ad_per_class_mean_std.csv', OUT/'tables/per_class_all_configurations.csv']}
    save(OUT/'evaluation_receipt.json', receipt)
    print(json.dumps(dict(status=status, new_rows=receipt['evaluated_new_class_configurations'],
                          missing=len(missing), old_six_reuse=reuse['status']), ensure_ascii=False))
    return receipt


def aggregate(reuse_receipt=None):
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN/'aggregation.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        return _aggregate(reuse_receipt)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reuse-receipt', type=Path, default=OUT/'reuse_receipt.json')
    args = ap.parse_args()
    aggregate(args.reuse_receipt)
