"""CPU-only descriptive replay of frozen development scores/component tables.

No model imports, new scores, fitted thresholds, image/GT decoding or selection
of reference images. Reference effects and calibration effects remain confounded.
"""
import csv
import gzip
import hashlib
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/reference_small_defects_review'
AF = ROOT / 'research/outputs/course_p3_af_v1'
SEEDS = [17, 29, 43]
ARMS = ['AD', 'AD_P', 'A672', 'Ainterp', 'Amulti', 'Bmask', 'E_mean']


def main():
    sources = {}

    def read(path):
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rt') as stream:
            return list(csv.DictReader(stream)) if '.csv' in path.name else json.load(stream)

    scores = read(AF / 'scores.json.gz')
    thresholds = read(AF / 'thresholds.json')
    protocol = read(AF / 'execution_protocol.json')
    per_class = read(AF / 'per_class.csv')
    components = read(AF / 'components.csv.gz')
    manifest = read(ROOT / 'research/outputs/course_p1p2/manifest.json')
    resolution = read(ROOT / 'research/outputs/course_p1p2/tables/mask_resolution_summary.csv')
    nn = read(ROOT / 'research/outputs/p3_direction_d041/p3_reference_bounded_diagnostic.json')
    normal_fit = read(AF / 'normal_fits.json')
    assert normal_fit  # provenance only: no new fits performed
    classes = sorted(manifest['classes'])
    image_rows = defaultdict(dict)
    cal = defaultdict(list)
    for row in scores:
        if row['role'] == 'test':
            assert row['image'] in manifest['classes'][row['class_name']]['test']
            key = (row['class_name'], row['condition'], row['image'])
            assert row['seed'] not in image_rows[key]
            image_rows[key][row['seed']] = row
        elif row['role'] == 'calibration':
            assert row['condition'] == 'clean'
            if row['image'] in protocol['normal_groups'][row['class_name']]['normal_threshold']:
                cal[row['class_name'], row['seed']].append(row)
    assert len(image_rows) == 960 * 4
    assert all(set(v) == set(SEEDS) for v in image_rows.values())
    replay = defaultdict(lambda: dict(TP=0, FP=0, FN=0, TN=0))
    unstable = []
    disagreement = defaultdict(lambda: dict(normal_images=0, anomaly_images=0,
        unstable_normal=0, unstable_anomaly=0, all_seed_FN=0, any_seed_FN=0))
    for (cls, cond, image_id), seed_rows in sorted(image_rows.items()):
        label = '/Anomaly/' in image_id
        for arm in ARMS:
            decisions = []
            for seed in SEEDS:
                pred = seed_rows[seed]['scores'][arm] > thresholds[cls][str(seed)][arm]
                decisions.append(int(pred))
                field = ('TP' if pred else 'FN') if label else ('FP' if pred else 'TN')
                replay[cls, seed, cond, arm][field] += 1
            counts = disagreement[cond, arm]
            counts['anomaly_images' if label else 'normal_images'] += 1
            if len(set(decisions)) > 1:
                counts['unstable_anomaly' if label else 'unstable_normal'] += 1
                unstable.append(dict(class_name=cls, condition=cond, arm=arm,
                    image=image_id, label=int(label), decisions_17_29_43=decisions))
            if label:
                counts['all_seed_FN'] += int(sum(decisions) == 0)
                counts['any_seed_FN'] += int(sum(decisions) < 3)
    checks = 0
    for row in per_class:
        if row['arm'] not in ARMS:
            continue
        key = (row['class_name'], int(row['seed']), row['condition'], row['arm'])
        for field in ['TP', 'FP', 'FN', 'TN']:
            assert replay[key][field] == int(row[field]), (key, field)
            checks += 1
    seed_summaries = []
    for cond, arm in sorted(disagreement):
        recalls = [statistics.mean(replay[c, s, cond, arm]['TP'] / 100 for c in classes) for s in SEEDS]
        fprs = [statistics.mean(replay[c, s, cond, arm]['FP'] /
            (replay[c, s, cond, arm]['FP'] + replay[c, s, cond, arm]['TN']) for c in classes) for s in SEEDS]
        seed_summaries.append(dict(condition=cond, arm=arm, recall_by_seed=recalls,
            recall_sd=statistics.stdev(recalls), fpr_by_seed=fprs, **disagreement[cond, arm]))
    decomposition = defaultdict(lambda: dict(FN_with_local_hit=0, FN_without_local_hit=0,
        TP_with_local_hit=0, TP_without_local_hit=0, small_regions=0, small_hits=0,
        small_regions_in_FN=0, small_hits_in_FN=0, decisions=0))
    for row in components:
        if row['arm'] not in ARMS:
            continue
        cls, seed, cond, arm = row['class_name'], int(row['seed']), row['condition'], row['arm']
        sr = image_rows[cls, cond, row['image']][seed]
        pred = int(sr['scores'][arm] > thresholds[cls][str(seed)][arm])
        assert pred == int(row['image_prediction'])
        d = decomposition[cond, arm]
        key = ('TP' if pred else 'FN') + ('_with_local_hit' if int(row['gt_any_hit']) else '_without_local_hit')
        d[key] += 1
        d['decisions'] += 1
        for f in ['small_regions', 'small_hits']:
            d[f] += int(row[f])
            if not pred:
                d[f + '_in_FN'] += int(row[f])
    for (cond, arm), d in decomposition.items():
        assert d['decisions'] == 1800
        assert d['FN_with_local_hit'] + d['FN_without_local_hit'] == sum(replay[c,s,cond,arm]['FN'] for c in classes for s in SEEDS)
    threshold_sources = []
    for cls in classes:
        for arm in ARMS:
            identities = []
            for seed in SEEDS:
                rows = sorted(cal[cls, seed], key=lambda x: (x['scores'][arm], x['image']))
                assert len(rows) == 50
                value = rows[48]['scores'][arm]
                assert abs(value - thresholds[cls][str(seed)][arm]) < 1e-12
                tied_ids = sorted(r['image'] for r in rows if r['scores'][arm] == value)
                identities.append(dict(seed=seed, threshold=value, tied_rank49_images=tied_ids))
            threshold_sources.append(dict(class_name=cls, arm=arm, by_seed=identities))
    references = []
    for cls in classes:
        refs = manifest['classes'][cls]['references']
        for a, b in itertools.combinations(SEEDS, 2):
            left, right = set(refs[str(a)]['4']), set(refs[str(b)]['4'])
            assert len(left) == len(right) == 4
            references.append(dict(class_name=cls, seeds=[a,b], shared_original_sources=len(left & right)))
    nn_cases = []
    for case in nn['cases']:
        if case['group'] != 'FN':
            continue
        nn_cases.append({k: case[k] for k in ['image', 'group', 'GT_mask_diagnostic', 'patches']})
    receipt = dict(status='PASS_DESCRIPTIVE_REPLAY', evidence_class='OUR_EXPERIMENT',
        scope='Frozen six-class development artifacts only; no new candidate evaluation.',
        seeds=SEEDS, count_checks=checks, unique_test_images=960,
        image_condition_keys=len(image_rows), seed_summaries=seed_summaries,
        image_local_decomposition=[dict(condition=k[0],arm=k[1],**v) for k,v in sorted(decomposition.items())],
        reference_overlap=references, threshold_rank49_provenance=threshold_sources,
        mask_resolution_rows=resolution, old_seed17_FN_patch_diagnostics=nn_cases,
        source_sha256=sources, candidate_scores_generated=0, new_thresholds_fitted=0,
        gpu_jobs_started=0, encoder_forwards=0, new_image_or_GT_decodes=0,
        caveats=['Seed disagreement conflates bank construction, score normalization and per-seed calibration.',
                 'Three seeds do not estimate general seed-distribution uncertainty reliably.',
                 'Local hit is any GT intersection, not full segmentation accuracy.',
                 'Mask downsampling attrition is an annotation geometry diagnostic, not proof RGB information vanished.',
                 'All reused anomalies are exposed development data, never independent confirmation.'])
    receipt['source_sha256'][str(Path(__file__).relative_to(ROOT))] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'diagnostics.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n')
    # Keep exact identities available for follow-up; these are not new scores.
    with (OUT/'seed_disagreement.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['class_name','condition','arm','image','label','decisions_17_29_43'], lineterminator='\n')
        writer.writeheader()
        for row in unstable:
            writer.writerow(dict(row, decisions_17_29_43=''.join(map(str,row['decisions_17_29_43']))))
    print(json.dumps({k:receipt[k] for k in ['status','count_checks','unique_test_images','candidate_scores_generated','gpu_jobs_started']},indent=2))
    for row in seed_summaries:
        if row['condition']=='clean': print(json.dumps(row))
    for (cond,arm),row in sorted(decomposition.items()):
        if cond=='clean': print(arm,json.dumps(row))


if __name__ == '__main__':
    main()
