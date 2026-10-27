"""Audit completed shared measurements and generate class/configuration cost tables."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


def read(path):
    path = Path(path)
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes())


def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    lo, hi = math.floor(index), math.ceil(index)
    return values[lo] * (hi - index) + values[hi] * (index - lo) if lo != hi else values[lo]


def table(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def audit(source, protocol, output, frozen_root=None, expected_freeze_sha=None):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    p = read(protocol)
    execution = read(source / 'execution.json')
    assert execution['status'] == 'COMPLETE'
    assert execution['measurement_mode'] == 'shared' and execution['isolated'] is False
    assert execution['model_forwards'] == p['model_forward_limit'] == 7890
    assert execution['runner_sha256'] == p['runner_sha256']
    assert execution['protocol_sha256'] == hashlib.sha256(Path(protocol).read_bytes()).hexdigest()
    assert execution['elapsed_seconds'] <= p['max_wall_seconds']
    groups, identities, hashes = [], set(), {}
    score_error = map_error = mask_disagreements = 0
    by_config = {}
    frozen_checked, repeat_scores = set(), {}
    freeze = None
    if frozen_root is not None:
        frozen_run = Path(frozen_root) / 'runs/course_p1p2_mvtec_ad_v1'
        freeze_bytes = (frozen_run / 'score_freeze.json').read_bytes()
        assert expected_freeze_sha and hashlib.sha256(freeze_bytes).hexdigest() == expected_freeze_sha
        freeze = json.loads(freeze_bytes)
    for method, track in p['stages']:
        file = source / f'benchmark_{method}_{track}.json'
        if not file.exists():
            file = file.with_suffix('.json.gz')
        hashes[file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
        value = read(file)
        assert value['status'] == 'COMPLETE' and value['measurement_mode'] == 'shared'
        assert value['isolated'] is False and value['repetitions'] == 3
        assert value['shared_runner_sha256'] == p['runner_sha256']
        assert value['runner_sha256'] == value['frozen_engine_sha256'] == p['frozen_engine_sha256']
        for g in value['results']:
            cid, cls = g['configuration'], g['class_name']
            assert (cid, cls) not in identities
            identities.add((cid, cls))
            expected_cids = ([f'{method}_{track}_k{k}_s17' for k in [1, 2, 4, 8]]
                             if method == 'ad' else [f'{method}_{track}'])
            assert cid in expected_cids and cls in p['samples']
            rows = g['samples']
            assert len(rows) == 24
            assert [r['image'] for r in rows] == p['samples'][cls] * 3
            for i, r in enumerate(rows):
                assert r['repetition'] == i // 8 and r['sample_index'] == i % 8
                assert math.isfinite(r['e2e_seconds']) and r['e2e_seconds'] > 0
                assert 0 <= r['formal_score_abs_error'] <= p['score_and_map_tolerance']
                assert 0 <= r['formal_map_max_abs_error'] <= p['score_and_map_tolerance']
                assert 0 <= r['gpu_peak_bytes'] <= p['max_gpu_allocated_bytes']
                score_error = max(score_error, r['formal_score_abs_error'])
                map_error = max(map_error, r['formal_map_max_abs_error'])
                mask_disagreements += r['mask_disagreements']
                if freeze is not None:
                    key = (cid, cls, r['image'])
                    meta_path = frozen_run / 'predictions' / cid / cls / (hashlib.sha256(r['image'].encode()).hexdigest()[:20] + '.json')
                    meta = read(meta_path)
                    actual_error = abs(r['score'] - meta['score'])
                    assert actual_error <= p['score_and_map_tolerance']
                    assert abs(actual_error - r['formal_score_abs_error']) <= 1e-12
                    repeat_scores.setdefault(key, []).append(r['score'])
                    if key not in frozen_checked:
                        assert hashlib.sha256(meta_path.read_bytes()).hexdigest() == freeze['metadata_sha256'][meta_path.relative_to(frozen_run).as_posix()]
                        assert hashlib.sha256(meta_path.with_suffix('.npz').read_bytes()).hexdigest() == meta['map_sha256']
                        frozen_checked.add(key)
            times = [r['e2e_seconds'] * 1000 for r in rows]
            repeat_means = [statistics.mean(times[i * 8:(i + 1) * 8]) for i in range(3)]
            assert abs(statistics.mean(times) - g['summary']['mean_e2e_ms']) < 1e-7
            assert abs(percentile(times, .95) - g['summary']['p95_e2e_ms']) < 1e-7
            def mean_field(name):
                values = [r[name] * 1000 for r in rows if r[name] is not None]
                return statistics.mean(values) if values else None
            row = dict(configuration=cid, class_name=cls, measurement_mode='shared',
                       measured_queries=24, unique_images=8, repetitions=3,
                       mean_e2e_ms=statistics.mean(times), median_e2e_ms=statistics.median(times),
                       p95_e2e_ms=percentile(times, .95),
                       repeat_mean_min_ms=min(repeat_means), repeat_mean_max_ms=max(repeat_means),
                       repeat_mean_sample_sd_ms=statistics.stdev(repeat_means),
                       feature_or_reconstruction_ms=mean_field('feature_or_reconstruction_seconds'),
                       scoring_kernel_ms=mean_field('scoring_kernel_seconds'),
                       scoring_and_map_ms=mean_field('scoring_and_map_seconds'),
                       registration_ms=mean_field('registration_seconds'),
                       gpu_peak_allocated_bytes=max(r['gpu_peak_bytes'] for r in rows),
                       bank_bytes=g['bank_bytes'], bank_items=g['bank_items'],
                       model_load_seconds=g['model_load_seconds'],
                       class_model_load_seconds=g['class_model_load_seconds'],
                       bank_build_seconds=g['bank_build_seconds'],
                       reference_encoder_seconds=g['reference_encoder_seconds'])
            groups.append(row)
            by_config.setdefault(cid, []).append((row, times))
    assert len(groups) == 195 and sum(r['measured_queries'] for r in groups) == 4680
    config_rows = []
    for cid, records in sorted(by_config.items()):
        assert len(records) == 15
        all_times = [v for _, times in records for v in times]
        means = [row['mean_e2e_ms'] for row, _ in records]
        def avg(name):
            values = [r[name] for r, _ in records if r[name] is not None]
            return statistics.mean(values) if values else None
        config_rows.append(dict(configuration=cid, measurement_mode='shared', classes=15,
            timed_queries=len(all_times), macro_mean_e2e_ms=statistics.mean(means),
            pooled_median_e2e_ms=statistics.median(all_times), pooled_p95_e2e_ms=percentile(all_times, .95),
            class_mean_min_ms=min(means), class_mean_max_ms=max(means),
            mean_within_class_repeat_sample_sd_ms=avg('repeat_mean_sample_sd_ms'),
            feature_or_reconstruction_ms=avg('feature_or_reconstruction_ms'),
            scoring_kernel_ms=avg('scoring_kernel_ms'), scoring_and_map_ms=avg('scoring_and_map_ms'),
            registration_ms=avg('registration_ms'),
            max_gpu_peak_allocated_bytes=max(r['gpu_peak_allocated_bytes'] for r, _ in records),
            mean_bank_bytes=avg('bank_bytes'), max_bank_bytes=max(r['bank_bytes'] for r, _ in records),
            model_load_seconds_once=records[0][0]['model_load_seconds'],
            mean_bank_build_seconds=avg('bank_build_seconds'),
            mean_class_model_load_seconds=avg('class_model_load_seconds')))
    resource_file = source / 'resources.jsonl'
    data = resource_file.read_bytes() if resource_file.exists() else gzip.decompress(resource_file.with_suffix('.jsonl.gz').read_bytes())
    snapshots = [json.loads(line) for line in data.splitlines()]
    assert len(snapshots) >= 2
    others = {p['pid']: p['name'] for s in snapshots for p in s['other_compute_processes']}
    utilization = [float(next(csv.reader(io.StringIO(s['gpu_csv'])))[6]) for s in snapshots]
    summary = dict(status='PASS_SHARED_EFFICIENCY_AUDIT', measurement_mode='shared', isolated=False,
        class_configurations=195, configurations=13, measured_queries=4680, warmup_queries=390,
        model_forwards=7890, elapsed_seconds=execution['elapsed_seconds'],
        max_score_abs_error=score_error, max_map_abs_error=map_error,
        measured_mask_disagreements=mask_disagreements,
        resource_snapshots=len(snapshots), other_processes=others,
        observed_gpu_utilization_percent=dict(min=min(utilization), max=max(utilization), mean=statistics.mean(utilization)),
        frozen_score_and_map_file_audit=dict(
            status='PASS' if freeze is not None else 'NOT_RUN_LOCAL_TIMING_AUDIT_ONLY',
            unique_prediction_pairs=len(frozen_checked), repeated_score_rows=sum(map(len, repeat_scores.values())),
            freeze_sha256=expected_freeze_sha,
            max_repeat_score_spread=max((max(v) - min(v) for v in repeat_scores.values()), default=0)),
        evidence_sha256=hashes, configuration_summary=config_rows,
        limits='Seed17 only, eight fixed IDs/class, three repeated passes. Pooled p95 reflects image/class mix and shared load. Repetition SD is descriptive, not an independent confidence interval. Model load/bank build excluded from e2e and reported separately. No isolated claim.')
    table(output / 'per_class.csv', groups)
    table(output / 'summary.csv', config_rows)
    (output / 'audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--frozen-root', type=Path)
    ap.add_argument('--expected-freeze-sha')
    a = ap.parse_args()
    result = audit(a.source, a.protocol, a.out, a.frozen_root, a.expected_freeze_sha)
    print(json.dumps({k: v for k, v in result.items() if k not in ('configuration_summary', 'evidence_sha256')}))
