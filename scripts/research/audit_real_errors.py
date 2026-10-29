"""Replay saved real-image errors; no model, refitting, or image/GT decoding.

This is descriptive development analysis, not a new detector evaluation.
The output is never overwritten. All input tables retain their original bytes.
"""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    sources = {}

    def read(relative):
        path = args.root / relative
        sources[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt') as stream:
            return list(csv.DictReader(stream))

    def group(rows):
        return dict(sorted(Counter(r['class_name'] for r in rows).items()))

    rows = read('research/outputs/course_p1p2/tables/per_image_predictions.csv.gz')
    by_config = {}
    for row in rows:
        target = by_config.setdefault(row['configuration'], {})
        assert row['image'] not in target
        assert int(row['prediction']) == int(float(row['score']) > float(row['threshold']))
        expected = ('TP' if row['prediction'] == '1' else 'FN') if row['label'] == '1' else ('FP' if row['prediction'] == '1' else 'TN')
        assert row['result'] == expected
        target[row['image']] = row
    seeds = [17, 29, 43]
    configurations = ['template_common448', 'ae_common448', 'ac_common448'] + [f'ad_common448_k4_s{s}' for s in seeds]
    image_sets = [{i for i, r in by_config[c].items() if r['label'] == '1'} for c in configurations]
    assert all(s == image_sets[0] for s in image_sets)
    fn = {c: {i for i, r in by_config[c].items() if r['result'] == 'FN'} for c in configurations}
    common = set.intersection(*(fn[c] for c in configurations))
    shared = [by_config[configurations[0]][i] for i in sorted(common)]
    transitions = []
    threshold_changes = []
    for seed in seeds:
        a = by_config[f'ad_common448_k4_s{seed}']
        b = by_config[f'ad_common448_k8_s{seed}']
        assert set(a) == set(b)
        seen_classes = set()
        for image_id in sorted(a):
            x, y = a[image_id], b[image_id]
            assert (x['class_name'], x['label']) == (y['class_name'], y['label'])
            ds = float(y['score']) - float(x['score'])
            dt = float(y['threshold']) - float(x['threshold'])
            if x['class_name'] not in seen_classes:
                threshold_changes.append(dict(class_name=x['class_name'], seed=seed, threshold4=float(x['threshold']), threshold8=float(y['threshold']), delta_threshold=dt))
                seen_classes.add(x['class_name'])
            transitions.append(dict(image=image_id, class_name=x['class_name'], seed=seed, label=int(x['label']), transition=x['result'] + '_to_' + y['result'], score4=float(x['score']), score8=float(y['score']), threshold4=float(x['threshold']), threshold8=float(y['threshold']), delta_score=ds, delta_threshold=dt, delta_margin=ds-dt, pixel_positive4=float(x['thresholded_pixel_fraction']) > 0, pixel_positive8=float(y['thresholded_pixel_fraction']) > 0))
    changed = [r for r in transitions if r['transition'].split('_to_')[0] != r['transition'].split('_to_')[1]]
    lost = [r for r in changed if r['transition'] == 'TP_to_FN']

    hf = read('research/outputs/local_response_diagnosis_v1/gate_results/paired_observations.csv.gz')
    assert len({(r['image'], r['seed'], r['condition']) for r in hf}) == len(hf)
    hf_fn = [r for r in hf if r['label'] == '1' and r['baseline_prediction'] == '0']
    hf_fp = [r for r in hf if r['label'] == '0' and r['baseline_prediction'] == '1']
    small_tp = [r for r in hf if r['label'] == '1' and r['baseline_prediction'] == '1' and r['has_small'] == '1']
    hf_by_image = {}
    for row in hf:
        if row['label'] == '1':
            hf_by_image.setdefault(row['image'], []).append(row)
    hf_persistent = sorted(i for i, records in hf_by_image.items() if all(r['baseline_prediction'] == '0' for r in records))

    def stratum(row):
        if row['pixel_positive'] == '0':
            return 'pixel_empty'
        if int(row['small_local_hits']):
            return 'small_gt_hit'
        if int(row['large_local_hits']):
            return 'large_gt_only'
        return 'positive_without_gt_hit'

    changes = read('research/outputs/rank_error_bridge_v1/results/small_component_changes.csv.gz')
    component_losses = {}
    for pair in sorted({(r['baseline'], r['candidate']) for r in changes}):
        selected = [r for r in changes if (r['baseline'], r['candidate']) == pair and r['change'] == 'lost']
        component_losses[' -> '.join(pair)] = dict(lost=len(selected), unique_images=len({r['image'] for r in selected}), candidate_raw_hit_zero=sum(int(r['candidate_hit_pixels']) == 0 for r in selected), raw_hit_count_unchanged=sum(r['baseline_hit_pixels'] == r['candidate_hit_pixels'] for r in selected))
    resolution = read('research/outputs/course_p1p2/tables/mask_resolution_summary.csv')
    result = dict(
        status='DESCRIPTIVE_DEVELOPMENT_REPLAY',
        source_sha256=sources,
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        new_model_forwards=0, new_thresholds_fitted=0, new_image_or_gt_decodes=0,
        p1p2=dict(rows=len(rows), configurations=len(by_config), common_anomaly_images=len(image_sets[0]), fn_by_configuration={c: len(fn[c]) for c in configurations}, ad_k4_all_three_seed_fn=len(set.intersection(*(fn[c] for c in configurations[3:]))), all_four_families_all_ad_seeds_fn=len(common), common_fn_by_class=group(shared), common_fn_ids=sorted(common)),
        k4_to_k8=dict(observations=len(transitions), unique_images=len({r['image'] for r in transitions}), anomaly_observations=sum(r['label'] for r in transitions), transitions=dict(Counter(r['transition'] for r in transitions)), changed_unique_images_by_transition={t: len({r['image'] for r in changed if r['transition'] == t}) for t in sorted({r['transition'] for r in changed})}, new_fn_by_class=group(lost), new_fn_by_seed=dict(Counter(r['seed'] for r in lost)), new_fn_score_decreased=sum(r['delta_score'] < 0 for r in lost), new_fn_threshold_increased=sum(r['delta_threshold'] > 0 for r in lost), new_fn_pixel_transitions=dict(Counter(f"{int(r['pixel_positive4'])}_to_{int(r['pixel_positive8'])}" for r in lost)), threshold_changes=threshold_changes, changed_observations=changed),
        hf=dict(observations=len(hf), unique_images=len({r['image'] for r in hf}), anomaly_observations=sum(r['label'] == '1' for r in hf), fn=len(hf_fn), fn_unique_images=len({r['image'] for r in hf_fn}), fn_strata=dict(Counter(stratum(r) for r in hf_fn)), all_conditions_all_seeds_fn_ids=hf_persistent, fp=len(hf_fp), fp_strata=dict(Counter(stratum(r) for r in hf_fp)), small_containing_tp=len(small_tp), small_containing_tp_strata=dict(Counter(stratum(r) for r in small_tp))),
        small_component_losses=component_losses,
        mask_rasterization=dict(original_components=sum(int(r['original_regions']) for r in resolution), lost_at_448=sum(int(r['lost_original_regions_448']) for r in resolution)),
        limits=[
            'All cohorts are exposed development; no new independent confirmation.',
            'Seed and condition repetitions are not independent source images.',
            'P1/P2 common448 and P3 HF use different score/calibration pipelines; their FN counts are not interchangeable.',
            'K4-to-K8 margin decomposition is arithmetic, not causal attribution; a removed image alarm need not have localized a defect.',
            'A thresholded map miss is not proof of absent representation; GT overlap is not proof that the defect caused the score.',
            'No original feature, score map, GT, or source-image re-encoding was performed.',
        ],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(dict(output=str(args.output), p1p2_common_fn=len(common), k4_to_k8_new_fn=len(lost), hf_fn=len(hf_fn)), ensure_ascii=False))


if __name__ == '__main__':
    main()
