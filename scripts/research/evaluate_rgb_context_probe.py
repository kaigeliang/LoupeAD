"""Evaluate sealed RGB descriptors as a developmental ranking screen, CPU only.

No image thresholds or alarm decisions are fitted. Uses all cached protected
small-component hits and exact class/seed/condition normal FP controls.
"""
import argparse
import bisect
import collections
import csv
import gzip
import hashlib
import json
import statistics
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return json.load(f)


def key(r):
    return r['class_name'], int(r['seed']), r['condition'], r['image']


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def csvsave(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(repo, scores_path, output):
    assert not output.exists()
    stage = repo/'research/outputs/rgb_context_probe_v1'
    ext = repo/'research/outputs/local_response_diagnosis_v1/map_extract'
    region = repo/'research/outputs/multiscale_region_v1'
    protocol = read(stage/'protocol.json')
    receipt = read(scores_path/'receipt.json')
    assert receipt['source_sha256'] == protocol['source_sha256']
    assert receipt['request_sha256'] == protocol['request_sha256']
    pins = {}
    for name, digest in receipt['artifacts'].items():
        assert sha(scores_path/name) == digest, name
        pins[str((scores_path/name).relative_to(repo))] = digest
    old_receipt = read(ext/'receipt.json')
    for name in ('images.json.gz', 'blobs.json.gz', 'matches.json.gz'):
        assert sha(ext/name) == old_receipt['output_sha256'][name]
        pins[str((ext/name).relative_to(repo))] = sha(ext/name)
    score_rows = []
    for path in sorted(scores_path.glob('*_scores.json')):
        score_rows.extend(read(path))
    scores = {key(r)+(r['blob_id'],):r for r in score_rows}
    assert len(scores) == len(score_rows) == 11737
    blobs = collections.defaultdict(list)
    for b in read(ext/'blobs.json.gz'):
        blobs[key(b)].append(b)
    assert {k+(b['blob_id'],) for k, bs in blobs.items() for b in bs} == set(scores)
    matches = {key(r):r for r in read(ext/'matches.json.gz')}
    pred = {}
    with gzip.open(region/'prediction/predictions.jsonl.gz', 'rt') as f:
        for line in f:
            r = json.loads(line)
            pred[key(r)] = r
    baseline_receipt = read(region/'prediction/receipt.json')
    # Pin current baseline bytes as well as the earlier result audit's fixed digest.
    old_audit = read(region/'lost_local_hits/closeout.json')
    saved_context = read(region/'lost_local_hits/context_checks.json')
    for name, digest in saved_context['input_sha256'].items():
        assert sha(repo/name) == digest, name
        pins[name] = digest
    old_cases = read(region/'lost_local_hits/analysis/cases.json')
    assert sha(region/'lost_local_hits/analysis/cases.json') == old_audit['artifact_sha256']['analysis/cases.json']
    lost_keys = {key(r) for r in old_cases}
    feature_names = protocol['arms'] + protocol['controls']['historical']
    normal_keys = collections.defaultdict(list)
    top = {}
    for k, bs in blobs.items():
        top[k] = max(bs, key=lambda b:(b['features']['peak_over_pixel_threshold'], -b['blob_id']))
        if k in pred and matches[k]['label'] == 0 and pred[k]['decisions']['HF']:
            normal_keys[k[:3]].append(k)

    def vector(k, selected):
        out = {}
        for feature in feature_names:
            values = [scores[k+(b['blob_id'],)]['scores'][feature] if feature in protocol['arms'] else b['features'][feature] for b in selected]
            out[feature] = statistics.median(values)
        return out

    primary = {}
    oracle = {}
    protected_components = []
    small_HF_images = 0
    for k, m in matches.items():
        if not pred[k]['decisions']['HF'] or not any(g['small'] for g in m['gt_components']):
            continue
        small_HF_images += 1
        intersections = {r['blob_id']:r for r in m['blob_matches'] if any(g['small'] for g in r['gt_intersections'])}
        if not intersections:
            continue
        selected = [b for b in blobs[k] if b['blob_id'] in intersections]
        oracle[k] = selected
        if top[k]['blob_id'] in intersections:
            primary[k] = [top[k]]
        component_ids = {g['component_id'] for r in intersections.values() for g in r['gt_intersections'] if g['small']}
        for component in component_ids:
            ids = [r['blob_id'] for r in intersections.values() if any(g['small'] and g['component_id']==component for g in r['gt_intersections'])]
            assert all(k+(bid,) in scores for bid in ids)
            protected_components.append(dict(class_name=k[0], seed=k[1], condition=k[2], image=k[3],
                component_id=component, overlapping_blobs=len(ids), scored_blobs=len(ids), blind_top_overlaps=top[k]['blob_id'] in ids))
    cohorts = {'all_protected_blind_peak':primary,
               'lost15_blind_peak':{k:[top[k]] for k in sorted(lost_keys)},
               'all_protected_oracle_median':oracle}
    comparisons, coverage = [], []
    for cohort, selected in cohorts.items():
        for k, bs in sorted(selected.items()):
            controls = normal_keys[k[:3]]
            coverage.append(dict(cohort=cohort, class_name=k[0], seed=k[1], condition=k[2], image=k[3], normal_controls=len(controls)))
            target = vector(k, bs)
            for feature in feature_names:
                negative = sorted(vector(z, [top[z]] if cohort != 'all_protected_oracle_median' else blobs[z])[feature] for z in controls)
                if not negative:
                    continue
                value = target[feature]
                rank = (bisect.bisect_left(negative, value)+bisect.bisect_right(negative, value))/(2*len(negative))
                comparisons.append(dict(cohort=cohort, class_name=k[0], seed=k[1], condition=k[2], image=k[3],
                    feature=feature, target_value=value, normal_controls=len(negative), pair_fraction=rank))
    aggregate = []
    classes = sorted({k[0] for k in pred})
    conditions = sorted({k[2] for k in pred})
    for cohort in cohorts:
        for cls in ['all']+classes:
            for condition in ['all']+conditions:
                for feature in feature_names:
                    rows = [r for r in comparisons if r['cohort']==cohort and r['feature']==feature
                            and (cls=='all' or r['class_name']==cls) and (condition=='all' or r['condition']==condition)]
                    by_image = collections.defaultdict(list)
                    for r in rows:
                        by_image[r['class_name'], r['image']].append(r['pair_fraction'])
                    if by_image:
                        aggregate.append(dict(cohort=cohort, class_name=cls, condition=condition, feature=feature,
                            observations=len(rows), original_images=len(by_image),
                            pair_fraction=statistics.mean(statistics.mean(v) for v in by_image.values())))
    overall = {r['feature']:r['pair_fraction'] for r in aggregate if r['cohort']=='all_protected_blind_peak' and r['class_name']==r['condition']=='all'}
    by_class = {r['class_name']:r['pair_fraction'] for r in aggregate if r['cohort']=='all_protected_blind_peak' and r['class_name']!='all' and r['condition']=='all' and r['feature']=='CTX_RESID'}
    lost = next(r['pair_fraction'] for r in aggregate if r['cohort']=='lost15_blind_peak' and r['class_name']==r['condition']=='all' and r['feature']=='CTX_RESID')
    gains = {f:overall['CTX_RESID']-v for f,v in overall.items() if f!='CTX_RESID'}
    gates = dict(all_control_gains_at_least_002=all(v>=.02 for v in gains.values()),
                 each_represented_class_at_least_05=all(v>=.5 for v in by_class.values()),
                 lost15_at_least_065=lost>=.65)
    output.mkdir(parents=True)
    for name, data in [('comparisons.csv',comparisons),('summary.csv',aggregate),('coverage.csv',coverage),('protected_components.csv',protected_components)]:
        csvsave(output/name, data)
    result = dict(status='PASS_DEVELOPMENT_SCREEN_ONLY' if all(gates.values()) else 'NO_GO_RGB_CONTEXT_SCREEN',
        evaluator_sha256=sha(Path(__file__)), protocol_sha256=sha(stage/'protocol.json'),
        score_receipt_sha256=sha(scores_path/'receipt.json'), input_sha256=pins,
        gates=gates, primary_overall=overall, candidate_minus_controls=gains, primary_class=by_class, lost15_candidate=lost,
        cohort_observations={c:len(v) for c,v in cohorts.items()},
        cohort_originals={c:len({k[3] for k in v}) for c,v in cohorts.items()},
        cohort_unmatched_observations={c:sum(r['normal_controls']==0 for r in coverage if r['cohort']==c) for c in cohorts},
        HF_small_containing_images=small_HF_images,
        protected_component_observations=len(protected_components), all_protected_blob_scores_present=True,
        test_observations=len(pred), test_observations_without_positive_blob=sum(not blobs.get(k) for k in pred),
        GT_used_only_after_score_seal=True, new_thresholds=False, new_image_decisions=False,
        operational_FP_FN='NOT_EVALUATED', GPU_calls=0, encoder_calls=0,
        interpretation='Conditional descriptor ordering on selected development cohorts; not detector AUROC, significance, recall improvement or independent confirmation.',
        artifacts={p.name:sha(p) for p in output.iterdir() if p.is_file()})
    save(output/'receipt.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('input_sha256','artifacts')}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('repo','scores','output'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    run(a.repo, a.scores, a.output)
