"""Recheck the saved local-hit diagnosis with sorted-rank arithmetic (CPU only).

Usage: python3 scripts/research/audit_lost_local_hits.py --repo . --output /fresh/audit.json
This is a second-formula, same-author audit, not independent scientific review.
"""
import argparse
import bisect
import collections
import csv
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return json.load(f)


def rows(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return list(csv.DictReader(f))


def key(row):
    return row['class_name'], int(row['seed']), row['condition'], row['image']


def run(repo, output):
    assert not output.exists()
    root = repo / 'research/outputs/multiscale_region_v1'
    stage = root / 'lost_local_hits'
    ext = repo / 'research/outputs/local_response_diagnosis_v1/map_extract'
    spec = read(stage / 'execution.json')
    sealed = {}

    def verify(path, expected):
        digest = sha(path)
        assert digest == expected, str(path)
        sealed[str(path.relative_to(repo))] = digest

    for name, digest in spec['input_sha256'].items():
        verify(repo / name, digest)
    verify(repo / 'scripts/research/analyze_lost_local_hits.py', spec['source_sha256'])
    verify(stage / 'analysis_spec.json', spec['initial_spec_sha256'])
    for subdir in ('analysis', 'atlas'):
        receipt = read(stage / subdir / 'receipt.json')
        for name, digest in receipt['artifacts'].items():
            verify(stage / subdir / name, digest)
    ar = read(stage / 'analysis/receipt.json')
    verify(stage / 'execution.json', ar['spec_sha256'])
    atlas = read(stage / 'atlas/receipt.json')
    verify(repo / 'scripts/research/render_lost_local_hits.py', atlas['source_sha256'])
    verify(stage / 'visual_request.json', atlas['request_sha256'])
    context = read(stage / 'context_checks.json')
    for name, digest in context['input_sha256'].items():
        verify(repo / name, digest)

    pred = {}
    with gzip.open(root / 'prediction/predictions.jsonl.gz', 'rt') as f:
        for line in f:
            row = json.loads(line)
            pred[key(row)] = row
    meta = {key(r): r for r in rows(root / 'results/paired_images.csv.gz')}
    matches = {key(r): r for r in read(ext / 'matches.json.gz')}
    blobs = collections.defaultdict(list)
    for row in read(ext / 'blobs.json.gz'):
        blobs[key(row)].append(row)

    def vector(k, selector, target):
        bs = blobs[k]
        if selector == 'blind_peak':
            bs = [max(bs, key=lambda b: (b['features']['peak_over_pixel_threshold'], -b['blob_id']))]
        elif target:
            ids = {m['blob_id'] for m in matches[k]['blob_matches'] if any(g['small'] for g in m['gt_intersections'])}
            bs = [b for b in bs if b['blob_id'] in ids]
        out = {}
        for feature in spec['features']:
            values = []
            for b in bs:
                if feature == 'other_seed_nearby_fraction':
                    x, y = b['peak_xy']
                    found = 0
                    for seed in (17, 29, 43):
                        if seed != k[1]:
                            found += any((x-z['peak_xy'][0])**2 + (y-z['peak_xy'][1])**2 <= 196
                                         for z in blobs.get((k[0], seed, k[2], k[3]), []))
                    val = found / 2
                else:
                    val = b['features'][feature]
                if val is not None:
                    values.append(val)
            out[feature] = statistics.median(values) if values else None
        return out

    cases = read(stage / 'analysis/cases.json')
    expected = {key(r) for r in rows(root / 'diagnosis/revoked_alarm_decomposition.csv')
                if r['has_small'] == 'True' and int(r['previous_small_local_hits']) > 0}
    assert {key(r) for r in cases} == expected and len(cases) == 15
    assert len({key(r)[3] for r in cases}) == 12
    assert sum(r['lost_small_components'] for r in cases) == 19
    controls = {}
    for case in cases:
        k = key(case)
        for policy in spec['control_policies']:
            controls[case['case'], policy] = [z for z in pred if z[:3] == k[:3]
                and meta[z]['label'] == '0' and pred[z]['decisions']['HF'] and blobs.get(z)
                and (policy == spec['control_policies'][0] or
                     (not pred[z]['decisions']['REGION'] and pred[z]['p_values']['REGION'] == 3/51))]
        top = max(blobs[k], key=lambda b: (b['features']['peak_over_pixel_threshold'], -b['blob_id']))
        assert top['blob_id'] == case['peak_blob_id']
        match = next(m for m in matches[k]['blob_matches'] if m['blob_id'] == top['blob_id'])
        assert any(g['small'] for g in match['gt_intersections'])
        assert bool(match['is_small_peak']) == context['peak_inside_small'][case['case']-1]['peak_inside_small']
        assert pred[k]['decisions']['HF'] and not pred[k]['decisions']['REGION']
    checked = {}
    for r in rows(stage / 'analysis/feature_contrasts.csv'):
        case = cases[int(r['case'])-1]
        value = vector(key(case), r['selector'], True)[r['feature']]
        negatives = sorted(v for z in controls[case['case'], r['policy']]
                           if (v := vector(z, r['selector'], False)[r['feature']]) is not None)
        assert len(negatives) == int(r['normal_n'])
        score = (bisect.bisect_left(negatives, value) + bisect.bisect_right(negatives, value)) / (2*len(negatives))
        assert math.isclose(value, float(r['target_value']), abs_tol=1e-12)
        assert math.isclose(score, float(r['directional_auc']), abs_tol=1e-12)
        checked[(r['selector'], r['policy'], r['feature'], key(case))] = score
    summaries = rows(stage / 'analysis/feature_summary.csv')
    for r in summaries:
        by_image = collections.defaultdict(list)
        for (selector, policy, feature, k), value in checked.items():
            if (selector, policy, feature) == (r['selector'], r['policy'], r['feature']) and (r['class_name'] == 'all' or k[0] == r['class_name']):
                by_image[(k[0], k[3])].append(value)
        mean = statistics.mean(statistics.mean(v) for v in by_image.values())
        assert math.isclose(mean, float(r['original_equal_weight_directional_auc']), abs_tol=1e-12)
        assert len(by_image) == int(r['target_originals'])
    unions = {}
    for policy in spec['control_policies']:
        union = set().union(*(set(v) for (case, p), v in controls.items() if p == policy))
        unions[policy] = dict(observations=len(union), originals=len({z[3] for z in union}))
    assert list(unions.values()) == [dict(observations=24, originals=18), dict(observations=15, originals=12)]
    pairs = read(stage / 'analysis/visual_pairs.json')
    for pair in pairs:
        case = cases[pair['case']-1]
        v = vector(key(case), 'blind_peak', True)['peak_over_pixel_threshold']
        best = min(controls[case['case'], spec['control_policies'][0]], key=lambda z:
                   (abs(math.log(vector(z, 'blind_peak', False)['peak_over_pixel_threshold']/v)), z[3]))
        assert best == tuple(pair['normal_key'])
    assert len(pairs) == 12 and len({p['normal_key'][3] for p in pairs}) == 6
    primary = [vector(key(c), 'blind_peak', True) for c in cases]
    assert sum(v['W_support_fraction'] > 0 and v['H_support_fraction'] > 0 for v in primary) == 0
    # Historical broader cohort is a consistency check with a DIFFERENT oracle selector.
    historical = repo / 'research/outputs/local_response_diagnosis_v1/blob_comparison'
    hr = read(historical / 'receipt.json')
    verify(historical / 'feature_contrasts.csv', hr['output_sha256']['feature_contrasts.csv'])
    historical_rows = [r for r in rows(historical / 'feature_contrasts.csv')
                       if r['seed'] == 'pooled' and r['defect_group'] == 'all_HF_positive_small'
                       and r['feature'] == 'WH_contribution_ratio' and r['class_name'] in ('capsules', 'pipe_fryum')]
    result = dict(status='PASS_SAME_AUTHOR_SECOND_FORMULA_AUDIT', source_sha256=sha(Path(__file__)),
                  sealed_inputs=sealed, target_observations=15, original_images=12, lost_components=19,
                  pairwise_contrasts=len(checked), aggregate_rows=len(summaries),
                  all_features_reported=len(spec['features']), controls=unions,
                  blind_blob_intersects_small=15, peak_pixel_inside_small=sum(x['peak_inside_small'] for x in context['peak_inside_small']),
                  visual_pairs=12, visual_normal_originals=6, both_branches_positive=0,
                  historical_WH_context=historical_rows,
                  historical_limit='Different GT-selected median-blob selector; not blind-peak replication or independent confirmation.',
                  GPU_calls=0, encoder_calls=0, independent_reviewer=False,
                  limitations='Rechecks saved descriptors and seals; does not independently rebuild all raw feature maps or GT masks.')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('sealed_inputs', 'historical_WH_context')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.repo, args.output)
