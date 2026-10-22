"""Cross-tabulate frozen AC/AD errors for P3 design; never score a new candidate.

Only existing binary decisions are grouped. GT labels and component coverage
explain retrospective opportunity; they cannot become a runtime selector.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess


BASE_COMMIT = '4ef7cb34da37211871f37ba8ed2e8b8c851a3934'
AC = 'ac_common448'
ADS = tuple(f'ad_common448_k4_s{seed}' for seed in (17, 29, 43))
CONFIGS = (AC, *ADS)
ARMS = ('P', 'B1', 'B2', 'B4')
ORIGINAL_ARMS = ('B0', 'B1', 'B2', 'B3', 'B4', 'P')
SOURCES = {
    'manifest': 'research/outputs/course_p1p2/manifest.json',
    'scores': 'research/outputs/course_p3_hotspot_v1/scores/primary.json.gz',
    'components': 'research/outputs/course_p3_hotspot_v1/pixel_components.csv.gz',
    'd035_scores': 'research/outputs/course_p3_readout_v1/scores.json.gz',
}
DEFAULT_OUTPUT = 'research/outputs/p3_crossmodel_design_20261022/crossmodel_overlap.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else Path(path).open()) as stream:
        return json.load(stream)


def describe(root):
    paths = {name: root / relative for name, relative in SOURCES.items()}
    inputs = {relative: sha(root / relative) for relative in SOURCES.values()}
    # Tie all old inputs to the documented post-consolidation repository state.
    for relative, expected in inputs.items():
        blob = subprocess.check_output(['git', '-C', str(root), 'show', f'{BASE_COMMIT}:{relative}'])
        assert hashlib.sha256(blob).hexdigest() == expected, ('Source differs from baseline commit', relative)
    manifest = read(paths['manifest'])
    test_rows = [row for row in manifest['samples'] if row['role'] == 'test']
    samples = {row['image']: row for row in test_rows}
    assert len(samples) == len(test_rows) == 960
    ids = sorted(samples)
    labels = {image: samples[image]['label'] for image in ids}
    classes = {image: samples[image]['class_name'] for image in ids}
    assert Counter(labels.values()) == {1: 600, 0: 360}
    assert set(classes.values()) == set(manifest['classes']) and len(manifest['classes']) == 6
    assert all(bool(row['mask']) == bool(row['label']) for row in test_rows)
    for cls in manifest['classes']:
        assert sum(labels[i] for i in ids if classes[i] == cls) == 100
        assert {i for i in ids if classes[i] == cls} == set(manifest['classes'][cls]['test'])

    current, original = read(paths['scores']), read(paths['d035_scores'])
    assert len(current) == len(original) == 6240
    indexed = {(row['configuration'], row['image']): row for row in current}
    old_indexed = {(row['configuration'], row['image']): row for row in original}
    assert len(indexed) == len(old_indexed) == 6240 and set(indexed) == set(old_indexed)
    assert {cid for cid, _ in indexed} == set(CONFIGS)
    parity_checks = 0
    by = defaultdict(dict)
    for ident, row in indexed.items():
        old = old_indexed[ident]
        assert all(row[name] == old[name] for name in ('class_name', 'role', 'map_sha256'))
        assert row['role'] in ('test', 'calibration')
        for arm in ORIGINAL_ARMS:
            assert row['decisions'][arm] in (0, 1)
            assert row['scores'][arm] == old['scores'][arm], (ident, arm, 'score')
            assert row['decisions'][arm] == old['decisions'][arm], (ident, arm, 'decision')
            parity_checks += 1
        if row['role'] == 'test':
            assert row['class_name'] == classes[row['image']]
            by[row['configuration']][row['image']] = row
    assert parity_checks == 37440
    for cid in CONFIGS:
        group = [row for row in current if row['configuration'] == cid]
        assert Counter(row['role'] for row in group) == {'test': 960, 'calibration': 600}
        assert set(by[cid]) == set(ids)

    components = defaultdict(dict)
    geometry = {}
    component_rows = 0
    with gzip.open(paths['components'], 'rt') as stream:
        for row in csv.DictReader(stream):
            if row['arm'] != 'M' or row['resolution'] != 'original':
                continue
            cid, image, component_id = row['configuration'], row['image'], row['component_id']
            assert cid in CONFIGS and image in samples and labels[image] == 1
            assert classes[image] == row['class_name']
            assert component_id not in components[cid, image]
            coverage = float(row['coverage'])
            assert 0. <= coverage <= 1.
            assert (row['detected_any'] == 'True') == (coverage > 0.)
            components[cid, image][component_id] = coverage
            key = (image, component_id)
            value = (row['area_pixels'], row['area_fraction'], row['equivalent_area_448'], row['size_group'])
            assert key not in geometry or geometry[key] == value
            geometry[key] = value
            component_rows += 1
    assert len(geometry) == 2078 and component_rows == 4 * 2078
    for image in ids:
        expected = set(components[AC, image])
        assert bool(expected) == bool(labels[image])
        assert all(set(components[cid, image]) == expected for cid in ADS)

    def confusion(cid, arm):
        counts = Counter(('TP' if labels[i] else 'FP') if by[cid][i]['decisions'][arm]
                         else ('FN' if labels[i] else 'TN') for i in ids)
        assert counts['TP'] + counts['FN'] == 600 and counts['TN'] + counts['FP'] == 360
        return dict(counts)

    def overlap(ac_decisions, ad_decisions, subset):
        result = {
            'AC_FN_AD_TP': sum(labels[i] and not ac_decisions[i] and ad_decisions[i] for i in subset),
            'AC_TN_AD_FP': sum(not labels[i] and not ac_decisions[i] and ad_decisions[i] for i in subset),
            'AC_FP_AD_TN': sum(not labels[i] and ac_decisions[i] and not ad_decisions[i] for i in subset),
            'AC_TP_AD_FN': sum(labels[i] and ac_decisions[i] and not ad_decisions[i] for i in subset),
            'both_FN': sum(labels[i] and not ac_decisions[i] and not ad_decisions[i] for i in subset),
            'both_FP': sum(not labels[i] and ac_decisions[i] and ad_decisions[i] for i in subset),
            'both_TP': sum(labels[i] and ac_decisions[i] and ad_decisions[i] for i in subset),
            'both_TN': sum(not labels[i] and not ac_decisions[i] and not ad_decisions[i] for i in subset),
        }
        assert sum(result.values()) == len(subset)
        return result

    def regions(cid, block):
        ac_hit = ad_hit = shared = ad10 = ad50 = 0
        for image in block:
            a, d = components[AC, image], components[cid, image]
            ac_hit += any(value > 0 for value in a.values())
            ad_hit += any(value > 0 for value in d.values())
            shared += any(a[k] > 0 and d[k] > 0 for k in a)
            ad10 += any(value >= .1 for value in d.values())
            ad50 += any(value >= .5 for value in d.values())
        return dict(images=len(block), AC_any_GT_region_hit=ac_hit, AD_any_GT_region_hit=ad_hit,
                    same_GT_component_hit_both=shared, AD_any_GT_component_coverage_ge_10pct=ad10,
                    AD_any_GT_component_coverage_ge_50pct=ad50)

    ac_decisions = {i: by[AC][i]['decisions']['P'] for i in ids}
    pairwise = {}
    for arm in ARMS:
        pairwise[arm] = {}
        for cid in ADS:
            ad_decisions = {i: by[cid][i]['decisions'][arm] for i in ids}
            result = overlap(ac_decisions, ad_decisions, ids)
            result['AD_confusion'] = confusion(cid, arm)
            result['per_class'] = {
                cls: overlap(ac_decisions, ad_decisions, [i for i in ids if classes[i] == cls])
                for cls in sorted(manifest['classes'])}
            rescue = [i for i in ids if labels[i] and not ac_decisions[i] and ad_decisions[i]]
            lost = [i for i in ids if labels[i] and ac_decisions[i] and not ad_decisions[i]]
            result['potential_rescue_original_GT_diagnostic'] = regions(cid, rescue)
            result['potential_veto_TP_original_GT_diagnostic'] = regions(cid, lost)
            pairwise[arm][cid] = result

    patterns, groups = {}, {}
    for arm in ARMS:
        pattern = defaultdict(Counter)
        for image in ids:
            bits = ''.join(str(by[cid][image]['decisions'][arm]) for cid in ADS)
            key = (('AC_TP' if labels[image] else 'AC_FP') if ac_decisions[image]
                   else ('AC_FN' if labels[image] else 'AC_TN'))
            pattern[key][bits] += 1
        patterns[arm] = {key: dict(sorted(value.items())) for key, value in pattern.items()}
        assert sum(sum(value.values()) for value in pattern.values()) == 960
        groups[arm] = {}
        for name, condition in [('AD_all3_positive', lambda values: all(values)),
                                ('AD_any_positive', lambda values: any(values)),
                                ('AD_majority_positive', lambda values: sum(values) >= 2)]:
            # Counts of observed seed patterns, NOT newly calibrated ensemble
            # scores or a recommendation to use three-seed voting at inference.
            ad_decisions = {i: condition([by[cid][i]['decisions'][arm] for cid in ADS]) for i in ids}
            groups[arm][name] = overlap(ac_decisions, ad_decisions, ids)

    result = dict(
        status='READ_ONLY_DESCRIPTIVE_EXISTING_PREDICTIONS', baseline_git_commit=BASE_COMMIT,
        script_sha256=sha(Path(__file__)), input_sha256=inputs,
        scope=('Cross-tabulation of frozen D035 decisions verified identical in D037 primary. '
               'No candidate score, fit, threshold, rule selection, forward or training. '
               'Shared exposed960 development images; GT only labels retrospective opportunity '
               'and cannot be used by a runtime verifier. Seed consensus is not an approved method, '
               'an independent replicate or free computation/reference budget.'),
        checks=dict(test_images_per_configuration=960, anomaly_images=600, normal_images=360,
                    configurations=4, classes=6, original_score_decision_parity_checks=parity_checks,
                    unique_original_GT_components=2078, original_M_component_rows=component_rows,
                    source_bytes_equal_baseline_commit=True, frozen_inputs_unchanged=True),
        AC_P_confusion=confusion(AC, 'P'), pairwise=pairwise, AD_seed_pattern_order=ADS,
        AD_patterns_conditioned_on_AC_P=patterns, AD_pattern_group_descriptions=groups,
        spatial_diagnostic_scope=(
            'Existing D037 original-resolution8-connected GT components, original M maps only; '
            'map-max thresholds use the frozen50-normal threshold split. Original component IDs '
            'and geometry are matched across configurations. Coverage is the fraction of a GT '
            'component hit by above-threshold map pixels after the frozen original-resolution '
            'evaluation projection. Any-hit is coverage>0 and is a permissive diagnostic. '
            'Image counts at10%/50% mean at least one component reaches that coverage, not average '
            'image coverage. Shared component hit means both methods touch the same annotated '
            'component, not that their predicted pixels intersect. No new masks are decoded.'))
    assert result['AC_P_confusion'] == {'FN': 156, 'TP': 444, 'TN': 348, 'FP': 12}
    assert all(sha(root / relative) == expected for relative, expected in inputs.items())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, default=Path(DEFAULT_OUTPUT),
                        help='Output JSON; relative paths resolve against --root.')
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    result = describe(root)
    rendered = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if output.exists():
        assert output.read_text() == rendered, 'Existing diagnostic differs; preserve it and choose a new output path'
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered)
    print(json.dumps(dict(status=result['status'], output=str(output), sha256=sha(output),
                          checks=result['checks'], AC_P_confusion=result['AC_P_confusion'])))


if __name__ == '__main__':
    main()
