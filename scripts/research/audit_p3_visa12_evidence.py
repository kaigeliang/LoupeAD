"""Reaggregate published six-class tables for the VisA12 protocol; CPU stdlib only.

This checks table arithmetic/provenance, not original predictions or new results.
It neither reads image data nor imports model, GPU or experiment runner modules.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = {
    'readout': 'course_p3_readout_v1', 'hotspot': 'course_p3_hotspot_v1',
    'crossmodel': 'course_p3_crossmodel_v1', 'af': 'course_p3_af_v1',
    'rhpm': 'course_p3_rhpm_v1', 'rdr': 'course_p3_rdr_v1',
}
CLASSES = {'candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum'}
IMAGE = ['image_auroc', 'image_ap', 'fpr', 'recall']
PIXEL = ['pixel_auroc', 'pixel_ap', 'aupro_005', 'aupro_030']
COUNTS = ['TP', 'FP', 'FN', 'TN']


def close(actual, expected):
    assert math.isfinite(actual) and math.isfinite(expected)
    assert abs(actual - expected) < 1e-10, (actual, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    expected = ROOT / 'research/outputs/p3_visa12_protocol'
    assert output == expected.resolve(), 'Only the new protocol evidence directory is writable'
    sources = {}
    aggregated = {}
    rows_checked = comparisons = 0

    def remember(path):
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()

    for experiment, directory in EXPERIMENTS.items():
        base = ROOT / 'research/outputs' / directory
        source = base / 'per_class.csv'
        remember(source)
        macro_path = base / 'macro.json'
        remember(macro_path)
        macro = json.loads(macro_path.read_text())
        with source.open() as stream:
            rows = [r for r in csv.DictReader(stream) if r.get('split_id', 'primary') == 'primary']
        modern = 'condition' in rows[0]
        if not modern and experiment != 'readout':
            macro = macro['primary']
        groups = defaultdict(list)
        for row in rows:
            counts = {k: int(row[k]) for k in COUNTS}
            assert min(counts.values()) >= 0
            close(float(row['fpr']), counts['FP'] / (counts['FP'] + counts['TN']))
            close(float(row['recall']), counts['TP'] / (counts['TP'] + counts['FN']))
            host = 'ad_k4_mean' if modern or row['configuration'].startswith('ad_') else 'ac_common448'
            groups[host, row.get('condition', 'clean'), row['arm']].append(row)
        for (host, condition, arm), group in groups.items():
            seeds = defaultdict(list)
            for row in group:
                seeds[row.get('seed', row.get('configuration'))].append(row)
            assert len(seeds) == (3 if host == 'ad_k4_mean' else 1)
            for seed_rows in seeds.values():
                assert len(seed_rows) == 6 and {r['class_name'] for r in seed_rows} == CLASSES
                assert sum(int(r['FP']) + int(r['TN']) for r in seed_rows) == 360
                assert sum(int(r['TP']) + int(r['FN']) for r in seed_rows) == 600
            saved = macro[condition][arm] if modern else macro[host][arm]
            result = {'experiment': experiment, 'host': host, 'condition': condition, 'arm': arm,
                      'classes': 6, 'reference_selections': len(seeds)}
            for metric in IMAGE + (PIXEL if modern else []):
                per_seed = [statistics.mean(float(r[metric]) for r in rr) for rr in seeds.values()]
                result[metric] = statistics.mean(per_seed)
                close(result[metric], saved[metric]['mean'] if modern else saved[metric])
                comparisons += 1
                if len(seeds) == 3:
                    sd = statistics.stdev(per_seed)
                    close(sd, saved[metric]['sd'] if modern else saved[metric + '_seed_sd'])
                    comparisons += 1
            for metric in COUNTS:
                result[metric] = sum(int(r[metric]) for r in group)
                saved_counts = saved.get('counts_sum_3seeds', saved)
                if metric in saved_counts:
                    close(result[metric], float(saved_counts[metric]))
                    comparisons += 1
            aggregated[experiment, host, condition, arm] = result
        rows_checked += len(rows)
        for name in ['README.md', 'RUN_CONCLUSION.md', 'completion_receipt.json']:
            if (base / name).exists():
                remember(base / name)

    # Image metrics/counts agree across later runs. Pixel summaries can differ
    # slightly due to documented histogram/exact evaluation paths; retain deltas.
    baseline_checks = 0
    baseline_pixel_differences = []
    for condition in ['clean', 'dim_070', 'bright_130', 'shift_12_m8']:
        reference = aggregated['af', 'ad_k4_mean', condition, 'AD_P']
        for experiment, arm in [('rhpm', 'C0'), ('rdr', 'R0')]:
            current = aggregated[experiment, 'ad_k4_mean', condition, arm]
            for metric in IMAGE + COUNTS:
                close(current[metric], reference[metric])
                baseline_checks += 1
            baseline_pixel_differences.append(dict(experiment=experiment, condition=condition,
                delta_vs_af={metric: current[metric] - reference[metric] for metric in PIXEL}))

    selected = []
    choices = {
        'readout': ['B1', 'P'], 'hotspot': ['P', 'C', 'H'],
        'crossmodel': ['AD_P', 'E_mean', 'E_soft'],
        'af': ['AD', 'AD_P', 'Amulti', 'A672', 'Ainterp', 'Bmask', 'Ccutpaste', 'Cscar', 'E_mean', 'E25'],
        'rhpm': ['C0', 'C2', 'C3'], 'rdr': ['R0', 'R1', 'R2', 'R4', 'R6'],
    }
    for (experiment, host, condition, arm), row in sorted(aggregated.items()):
        if arm in choices[experiment] and (condition == 'clean' or
                condition == 'bright_130' and experiment in {'af', 'rhpm', 'rdr'}):
            selected.append(row)
    remember(Path(__file__).resolve())
    for name in ['research/course/protocol.json', 'research/course/p3_readout.py',
                 'research/course/p3_af.py', 'docs/P3_AF_EXECUTION.md',
                 'docs/P3_DPM_EXECUTION.md', 'docs/P3_DEFECT_PRESERVING_METRIC_PLAN.md']:
        remember(ROOT / name)
    output.mkdir(parents=True, exist_ok=True)
    fields = ['experiment', 'host', 'condition', 'arm', 'classes', 'reference_selections'] + IMAGE + PIXEL + COUNTS
    with (output / 'historical_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(selected)
    receipt = {
        'status': 'PASS_TABLE_REAGGREGATION', 'evidence_class': 'OUR_EXPERIMENT',
        'scope': 'Existing published primary-split tables only; no independent prediction or mask replay.',
        'experiments': EXPERIMENTS, 'primary_per_class_rows_checked': rows_checked,
        'macro_groups_checked': len(aggregated), 'macro_values_checked': comparisons,
        'cross_experiment_baseline_values_checked': baseline_checks,
        'cross_experiment_baseline_pixel_differences': baseline_pixel_differences,
        'selected_summary_rows': len(selected), 'source_sha256': sources,
        'summary_sha256': hashlib.sha256((output / 'historical_summary.csv').read_bytes()).hexdigest(),
        'new_encoder_forwards': 0, 'gpu_jobs_started': 0, 'training_updates': 0,
        'new_image_or_mask_decodes': 0, 'candidate_selected': False,
        'notes': ['Rates are fractions, not percentages.',
                  'Mean across six categories then across reference selections; sample SD uses ddof=1.',
                  'Counts sum repeated decisions, not distinct images.',
                  'Pixel metrics are absent in early scalar tables, not imputed from later protocols.',
                  'Historical completion statements are attributed to their original receipts, not re-certified here.'],
    }
    (output / 'evidence_audit.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k not in {
        'source_sha256', 'experiments', 'notes', 'cross_experiment_baseline_pixel_differences'}}, indent=2))


if __name__ == '__main__':
    main()
