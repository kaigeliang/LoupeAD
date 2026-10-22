"""Describe existing P1/P2 errors for P3 design; no candidate scoring or inference."""
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'research/outputs/course_p1p2'
OUT = ROOT / 'research/outputs/p3_design_20261022'
CONFIGS = ['ac_common448'] + [f'ad_common448_k4_s{s}' for s in (17, 29, 43)] + [
    'ae_common448', 'template_common448']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    predictions_path = SOURCE / 'tables/per_image_predictions.csv.gz'
    components_path = SOURCE / 'tables/original_component_sensitivity.csv.gz'
    manifest_path = SOURCE / 'manifest.json'
    with gzip.open(predictions_path, 'rt') as f:
        rows = [r for r in csv.DictReader(f) if r['configuration'] in CONFIGS]
    assert len(rows) == 960 * len(CONFIGS)
    assert len({(r['configuration'], r['image']) for r in rows}) == len(rows)
    coverage = defaultdict(float)
    any_hit = defaultdict(bool)
    with gzip.open(components_path, 'rt') as f:
        for r in csv.DictReader(f):
            if r['configuration'] not in CONFIGS:
                continue
            key = (r['configuration'], r['image'])
            coverage[key] = max(coverage[key], float(r['coverage']))
            any_hit[key] |= r['detected_any'] == 'True'

    def aggregate(group):
        counts = Counter(r['result'] for r in group)
        local_fn = [r for r in group if r['result'] == 'FN' and float(r['thresholded_pixel_fraction']) > 0]
        local_tn = [r for r in group if r['result'] == 'TN' and float(r['thresholded_pixel_fraction']) > 0]
        hit = sum(any_hit[(r['configuration'], r['image'])] for r in local_fn)
        return dict(counts=dict(counts), fn_local_positive=len(local_fn), fn_local_positive_gt_any_hit=hit,
                    fn_local_positive_no_gt_hit=len(local_fn)-hit, tn_local_positive=len(local_tn),
                    fn_local_positive_component_coverage_at_least_10pct=sum(coverage[(r['configuration'],r['image'])] >= .1 for r in local_fn),
                    fn_local_positive_component_coverage_at_least_50pct=sum(coverage[(r['configuration'],r['image'])] >= .5 for r in local_fn),
                    raw_or_tp=counts['TP']+len(local_fn), raw_or_fp=counts['FP']+len(local_tn),
                    raw_or_micro_recall=(counts['TP']+len(local_fn))/(counts['TP']+counts['FN']),
                    raw_or_micro_fpr=(counts['FP']+len(local_tn))/(counts['FP']+counts['TN']))

    results = {}
    for cid in CONFIGS:
        group = [r for r in rows if r['configuration'] == cid]
        classes = {c: aggregate([r for r in group if r['class_name'] == c]) for c in sorted({r['class_name'] for r in group})}
        result = aggregate(group)
        result['raw_or_macro_fpr'] = sum(v['raw_or_micro_fpr'] for v in classes.values()) / len(classes)
        result['by_class'] = classes
        results[cid] = result
    assert results['ac_common448']['fn_local_positive'] == 125
    assert results['ac_common448']['fn_local_positive_gt_any_hit'] == 113
    assert results['ac_common448']['tn_local_positive'] == 13
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {str(p.relative_to(ROOT)): sha(p) for p in (predictions_path, components_path, manifest_path, ROOT/'research/course/protocol.json')}
    write(OUT/'readout_opportunity.json', dict(
        status='VERIFIED_DESCRIPTIVE_REAGGREGATION_ONLY', evidence_class='OUR_EXPERIMENT',
        source_sha256=sources, script_sha256=sha(Path(__file__)),
        local_positive='Existing thresholded_pixel_fraction > 0; original P1/P2 normal-map-max threshold',
        gt_hit='Any original GT component has detected_any=True; bilinear map-to-original, permissive any-pixel overlap',
        limitations=['Post-hoc development evidence, not candidate results or independent confirmation',
                     'Raw OR uses original separate thresholds, without fused recalibration',
                     'Component coverage strata are descriptive, never scoring inputs'],
        configurations=results))

    manifest = json.loads(manifest_path.read_text())
    splits = {}
    for cls, spec in manifest['classes'].items():
        ids = sorted(spec['calibration'], key=lambda x: hashlib.sha256(('p3-readout-v1|' + x).encode()).hexdigest())
        assert len(ids) == len(set(ids)) == 100
        fit, threshold = ids[:50], ids[50:]
        assert not set(fit) & set(threshold)
        splits[cls] = dict(normal_fit=fit, normal_threshold=threshold)
    write(OUT/'normal_split_design.json', dict(
        status='DESIGN_ONLY_NO_CANDIDATE_SCORES', version='p3-readout-v1',
        source_manifest_sha256=sha(manifest_path),
        rule='Sort each original 100-normal calibration set by SHA256(UTF8("p3-readout-v1|" + image)); first50 fit, last50 threshold',
        target_alpha=.05, threshold_rank_one_based=49,
        modifies_p1p2_manifest=False, classes=splits))
    print(json.dumps({k: {n:v for n,v in r.items() if n != 'by_class'} for k,r in results.items()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
