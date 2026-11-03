"""Independent standard-library replay of the residual-error diagnostic.

Does not import the producer, fit models, decode images/GT, or use GPUs.
Quantiles use sorted linear interpolation, disagreement uses vote counts, and
leave-one-out thresholds use maximum multiplicity plus the second order statistic.
"""
import argparse
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def quantile(values, q):
    ordered = sorted(values)
    location = (len(ordered) - 1) * q
    left = int(math.floor(location))
    right = int(math.ceil(location))
    return ordered[left] + (ordered[right] - ordered[left]) * (location - left)


def tally(rows):
    result = dict(n=0, fp=0, fn=0, errors=0, components=0, map_hits=0,
                  joint_hits=0, map_unhit=0, hit_but_rejected=0,
                  fn_no_small=0, fn_small_unhit=0, fn_small_hit=0)
    for row in rows:
        result['n'] += 1
        prediction, label = bool(row['decision']), bool(row['label'])
        result['fp'] += int(prediction and not label)
        result['fn'] += int(not prediction and label)
        result['components'] += row['small_components']
        result['map_hits'] += row['small_hits']
        result['joint_hits'] += row['small_joint_hits']
        if label and not prediction:
            category = ('fn_no_small' if row['small_components'] == 0 else
                        'fn_small_hit' if row['small_hits'] > 0 else 'fn_small_unhit')
            result[category] += 1
    result['errors'] = result['fp'] + result['fn']
    result['map_unhit'] = result['components'] - result['map_hits']
    result['hit_but_rejected'] = result['map_hits'] - result['joint_hits']
    assert result['components'] - result['joint_hits'] == result['map_unhit'] + result['hit_but_rejected']
    assert result['fn'] == result['fn_no_small'] + result['fn_small_unhit'] + result['fn_small_hit']
    return result


def image_ranks(rows):
    positives = [r['score'] for r in rows if r['label']]
    negatives = [r['score'] for r in rows if not r['label']]
    auroc = sum(1 if a > b else .5 if a == b else 0 for a in positives for b in negatives) / (len(positives) * len(negatives))
    ap = 0.
    for threshold in set(positives):
        nnew = positives.count(threshold)
        selected = [r for r in rows if r['score'] >= threshold]
        ap += nnew / len(positives) * sum(r['label'] for r in selected) / len(selected)
    return auroc, ap


class Comparisons:
    def __init__(self):
        self.fields = 0
        self.numeric_fields = 0
        self.maximum_absolute_difference = 0.

    def check(self, expected, actual, name='root'):
        self.fields += 1
        if isinstance(expected, dict):
            assert isinstance(actual, dict) and set(expected) == set(actual), (name, 'KEYS')
            for key in expected:
                self.check(expected[key], actual[key], name + '.' + key)
        elif isinstance(expected, list):
            assert isinstance(actual, list) and len(expected) == len(actual), (name, 'LENGTH')
            for i, (left, right) in enumerate(zip(expected, actual)):
                self.check(left, right, name + '[' + str(i) + ']')
        elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
            assert actual == expected, (name, expected, actual)
        else:
            self.numeric_fields += 1
            difference = abs(expected - actual)
            assert math.isfinite(float(actual)) and difference <= 1e-12, (name, expected, actual, difference)
            self.maximum_absolute_difference = max(self.maximum_absolute_difference, difference)


def run(protocol, result_dir, output):
    started = time.monotonic()
    root = Path(__file__).resolve().parents[2]
    p = load(protocol)
    review = load(protocol.parent / 'review.json')
    receipt = load(result_dir / 'receipt.json')
    assert review['status'] == 'PASS_FOR_FROZEN_CPU_DIAGNOSTIC'
    assert review['protocol_sha256'] == receipt['protocol_sha256'] == digest(protocol)
    assert review['producer_sha256'] == receipt['source_sha256'] == digest(root / 'scripts/research/diagnose_residual_errors.py')
    src = root / p['source']
    assert receipt['status'] == 'PASS' and receipt['model_forwards'] == 0 and receipt['gpu_used'] is False
    assert receipt['input_sha256'] == p['input_sha256']
    for name, sha in p['input_sha256'].items():
        assert digest(src / name) == sha
    for name, sha in receipt['output_sha256'].items():
        assert digest(result_dir / name) == sha
    compare = Comparisons()
    decisions = load(src / 'decisions.json')
    scores = load(src / 'scores.json')
    source_metrics = load(src / 'metrics.json')
    score_map = {(r['image'], r['seed'], r['arm']): r for r in scores}
    decision_map = {(r['image'], r['seed'], r['arm']): r for r in decisions}
    assert len(score_map) == len(scores) == 8064
    assert len(decision_map) == len(decisions) == 3456
    classes, seeds = p['classes'], p['seeds']
    arms = sorted({r['arm'] for r in decisions})
    assert len(arms) == 12
    groups = defaultdict(list)
    for row in scores:
        groups[row['class_name'], row['seed'], row['arm'], row['role']].append(row)
    for row in decisions:
        key = row['image'], row['seed'], row['arm']
        match = score_map[key]
        assert match['role'] == 'query' and match['score'] == row['score']
        threshold = sorted(r['score'] for r in groups[row['class_name'], row['seed'], row['arm'], 'cal'])[-1]
        assert row['threshold'] == threshold and row['decision'] == (row['score'] > threshold)
        assert 0 <= row['small_joint_hits'] <= row['small_hits'] <= row['small_components']
        assert row['small_joint_hits'] == (row['small_hits'] if row['decision'] else 0)
    for metrics in source_metrics:
        query = [r for r in decisions if all(r[k] == metrics[k] for k in ['class_name', 'seed', 'arm'])]
        assert len(query) == 24 and sum(r['label'] for r in query) == 12
        count = tally(query)
        for own, original in [('fp', 'fp'), ('fn', 'fn'), ('components', 'small_components'),
                              ('map_hits', 'small_hits'), ('joint_hits', 'small_joint_hits')]:
            compare.check(count[own], metrics[original], 'source_metrics.' + own)
        auc, ap = image_ranks(query)
        for own, expected in [('image_auroc', auc), ('image_ap', ap),
                              ('fpr', count['fp'] / 12), ('recall', 1 - count['fn'] / 12)]:
            compare.check(expected, metrics[own], 'source_metrics.' + own)
    manifest = load(src / 'cache_manifest.json')
    roles = {role: {r['image'] for r in manifest if r['role'] == role} for role in ['fit', 'cal', 'query']}
    assert [len(roles[x]) for x in ['fit', 'cal', 'query']] == [64, 64, 96]
    assert sum(map(len, roles.values())) == len(set.union(*roles.values())) == 224
    for row in scores:
        assert row['image'] in roles[row['role']]
    cache_audit = load(src / 'cache_audit.json')
    reference_ids = set(cache_audit['image_sha256']) - set.union(*roles.values())
    assert len(reference_ids) == 47 and len(set(cache_audit['image_sha256'].values())) == 271
    sources, strata, routes, loo = [], [], [], []
    baseline_totals = {}
    methods = ['margin_single', 'margin_three', 'reference_std', 'reference_disagreement', 'centroid_distance', 'random_expectation']
    for baseline in p['baselines']:
        baseline_totals[baseline] = tally([r for r in decisions if r['arm'] == baseline])
        for category in classes:
            image_ids = sorted(r['image'] for r in groups[category, seeds[0], baseline, 'query'])
            assert len(image_ids) == 24
            per_seed = {s: [decision_map[im, s, baseline] for im in image_ids] for s in seeds}
            scales, centers, margins = {}, {}, {}
            for seed in seeds:
                rows = per_seed[seed]
                strata.append(dict(arm=baseline, class_name=category, seed=seed, **tally(rows)))
                values = [r['score'] for r in groups[category, seed, baseline, 'fit']]
                assert len(values) == 16
                centers[seed] = quantile(values, .5)
                scales[seed] = max(quantile(values, .75) - quantile(values, .25), 1e-12)
                margins[seed] = [abs(r['score'] - r['threshold']) / scales[seed] for r in rows]
                cal = sorted(groups[category, seed, baseline, 'cal'], key=lambda r: r['image'])
                ordered_scores = sorted((r['score'] for r in cal), reverse=True)
                original = ordered_scores[0]
                count_max = ordered_scores.count(original)
                for removed in cal:
                    threshold = ordered_scores[1] if removed['score'] == original and count_max == 1 else original
                    transitions = [dict(image=r['image'], label=r['label'], before=False, after=True)
                                   for r in rows if threshold < r['score'] <= original]
                    loo.append(dict(arm=baseline, class_name=category, seed=seed, removed=removed['image'],
                                    original_threshold=original, threshold=threshold, transitions=transitions,
                                    rescued_fn=sum(r['label'] for r in transitions),
                                    added_fp=sum(1 - r['label'] for r in transitions)))
            signals = {name: [] for name in methods[1:-1]}
            for index, image in enumerate(image_ids):
                rows = [per_seed[s][index] for s in seeds]
                vote = sum(r['decision'] for r in rows)
                signals['margin_three'].append(-statistics.mean(margins[s][index] for s in seeds))
                z = [(r['score'] - centers[s]) / scales[s] for r, s in zip(rows, seeds)]
                signals['reference_std'].append(statistics.stdev(z))
                probability = vote / 3
                signals['reference_disagreement'].append(probability * (1 - probability))
                centroid = score_map[image, seeds[0], baseline]['mean_centroid_distance']
                assert all(score_map[image, s, a]['mean_centroid_distance'] == centroid for s in seeds for a in arms)
                signals['centroid_distance'].append(centroid)
                label = rows[0]['label']
                assert all(r['label'] == label and r['small_components'] == rows[0]['small_components'] for r in rows)
                common = [all(decision_map[image, s, a]['decision'] != label for a in arms) for s in seeds]
                sources.append(dict(arm=baseline, class_name=category, image=image, label=label,
                                    wrong_seeds=sum(r['decision'] != label for r in rows),
                                    small_components=rows[0]['small_components'],
                                    decisions=[r['decision'] for r in rows], small_hits=[r['small_hits'] for r in rows],
                                    all12_wrong_seeds=sum(common), all36_wrong=all(common),
                                    signals={name: values[index] for name, values in signals.items()},
                                    margins=[margins[s][index] for s in seeds]))
            for budget in [p['review_ranking']['primary_budget']] + p['review_ranking']['descriptive_budgets']:
                count = math.floor(24 * budget)
                for method in methods:
                    for seed in seeds:
                        rows = per_seed[seed]
                        total = tally(rows)
                        if method == 'random_expectation':
                            selected = []
                            fp, fn = total['fp'] * count / 24, total['fn'] * count / 24
                            positives = sum(r['label'] for r in rows) * count / 24
                        else:
                            values = [-v for v in margins[seed]] if method == 'margin_single' else signals[method]
                            ordered = sorted(zip(image_ids, values), key=lambda x: (-x[1], int(hashlib.sha256(x[0].encode()).hexdigest(), 16)))
                            selected = [im for im, _ in ordered[:count]]
                            chosen = [decision_map[im, seed, baseline] for im in selected]
                            ct = tally(chosen)
                            fp, fn = ct['fp'], ct['fn']
                            positives = sum(r['label'] for r in chosen)
                        remaining = total['errors'] - fp - fn
                        routes.append(dict(arm=baseline, class_name=category, seed=seed, budget=budget, method=method,
                                           k=count, selected_images=selected, selected_anomaly=positives, selected_normal=count - positives,
                                           captured_fp=fp, captured_fn=fn, captured_errors=fp + fn, total_errors=total['errors'],
                                           remaining_errors=remaining, retained_risk=remaining / (24 - count),
                                           original_batch_remaining_burden=remaining / 24))
    for name, expected in [('sources.json', sources), ('strata.json', strata), ('routes.json', routes), ('calibration_loo.json', loo)]:
        compare.check(expected, load(result_dir / name), name)
    loo_sources = []
    for baseline in p['baselines']:
        for category in classes:
            grouped = defaultdict(list)
            for row in loo:
                if row['arm'] == baseline and row['class_name'] == category:
                    grouped[row['removed']].append(row)
            for image in sorted(grouped):
                assert len(grouped[image]) == 3
                loo_sources.append(dict(arm=baseline, class_name=category, removed=image,
                                        rescued_fn_events=sum(r['rescued_fn'] for r in grouped[image]),
                                        added_fp_events=sum(r['added_fp'] for r in grouped[image])))
    compare.check(loo_sources, load(result_dir / 'calibration_loo_sources.json'), 'calibration_loo_sources.json')
    aggregates = []
    for baseline in p['baselines']:
        for budget in [.25, .1, .5]:
            for method in methods:
                selected_rows = [r for r in routes if r['arm'] == baseline and r['budget'] == budget and r['method'] == method]
                assert len(selected_rows) == 12
                total = {k: sum(r[k] for r in selected_rows) for k in ['captured_fp', 'captured_fn', 'captured_errors', 'total_errors', 'remaining_errors', 'selected_anomaly', 'selected_normal']}
                reviewed = sum(r['k'] for r in selected_rows)
                aggregates.append(dict(arm=baseline, budget=budget, method=method, selected_decision_events=reviewed,
                                       captured_error_fraction=total['captured_errors'] / total['total_errors'],
                                       retained_risk=total['remaining_errors'] / (288 - reviewed),
                                       original_batch_remaining_burden=total['remaining_errors'] / 288, **total))
    stability = {}
    for baseline in p['baselines']:
        rows = [r for r in sources if r['arm'] == baseline]
        stability[baseline] = dict(always_wrong=sum(r['wrong_seeds'] == 3 for r in rows),
                                   sometimes_wrong=sum(r['wrong_seeds'] in (1, 2) for r in rows),
                                   always_fp=sum(r['wrong_seeds'] == 3 and r['label'] == 0 for r in rows),
                                   always_fn=sum(r['wrong_seeds'] == 3 and r['label'] == 1 for r in rows),
                                   all36_wrong=sum(r['all36_wrong'] for r in rows),
                                   all36_fn=sum(r['all36_wrong'] and r['label'] == 1 for r in rows),
                                   all36_fp=sum(r['all36_wrong'] and r['label'] == 0 for r in rows))
    summary = dict(status='COMPLETE_EXPLORATORY_DIAGNOSIS', baseline_totals=baseline_totals,
                   source_stability=stability, review=aggregates,
                   calibration_loo={a: dict(subsets=sum(r['arm'] == a for r in loo),
                                           changed_subsets=sum(r['arm'] == a and len(r['transitions']) > 0 for r in loo),
                                           rescued_fn_events=sum(r['rescued_fn'] for r in loo if r['arm'] == a),
                                           added_fp_events=sum(r['added_fp'] for r in loo if r['arm'] == a)) for a in p['baselines']},
                   unique_sources=96, reference_union=len(reference_ids),
                   reference_union_by_class={c: sum(im.split('/')[0] == c for im in reference_ids) for c in classes},
                   inference='Descriptive exposed-development diagnosis, no detector gain, no independent confirmation, no claim of human correction or calibrated deployment risk')
    compare.check(summary, load(result_dir / 'summary.json'), 'summary.json')
    assert digest(protocol) == receipt['protocol_sha256']
    for name, sha in p['input_sha256'].items():
        assert digest(src / name) == sha
    result = dict(status='INDEPENDENT_REPLAY_PASS', protocol_sha256=digest(protocol),
                  auditor_sha256=digest(__file__), producer_sha256=receipt['source_sha256'],
                  producer_receipt_sha256=digest(result_dir / 'receipt.json'), input_sha256=p['input_sha256'],
                  output_sha256=receipt['output_sha256'], counts=dict(source_decisions=3456, source_image_metric_groups=144,
                  routes=len(routes), calibration_loo=len(loo), calibration_loo_sources=len(loo_sources),
                  strata=len(strata), sources=len(sources), aggregate_review_rows=len(aggregates)),
                  scalar_and_structure_comparisons=compare.fields, numeric_comparisons=compare.numeric_fields,
                  maximum_absolute_difference=compare.maximum_absolute_difference,
                  elapsed_seconds=time.monotonic() - started, model_forwards=0, gpu_used=False, raw_gt_decodes=0,
                  independent_methods=['Sorted linear quantiles and statistics.stdev; producer uses numpy.',
                                       'Calibration LOO by max multiplicity and second order statistic.',
                                       'Independent score/hash ranking and full selected-source list comparison.',
                                       'All source image metrics recomputed using pairwise rank AUROC and tied-group AP.'],
                  limitations=['Reads frozen labels/component counts; does not independently reconstruct raw GT geometry.',
                               'Checks arithmetic/provenance, not independent confirmation or causal mechanism.',
                               'No perfect-review correction or deployment-risk claim.'])
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
    print(json.dumps(result, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.protocol, args.run, args.output)


if __name__ == '__main__':
    main()
