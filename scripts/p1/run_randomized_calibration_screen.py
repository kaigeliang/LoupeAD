"""Post-hoc development screen for a fixed randomized conformal rank mixture."""
import argparse
import collections
from fractions import Fraction
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'research/outputs/randomized_calibration_screen_v1/protocol.json'
SCORES = ROOT / 'research/outputs/source_consensus_screen_v1/attempt01/scores.json'
SELECTION = ROOT / 'research/outputs/p1_cpu_prep/selection_manifest.json'
SEEDS = (17, 29, 43)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def probabilities(score, ordered):
    if len(ordered) != 32 or any(a > b for a, b in zip(ordered, ordered[1:])):
        raise ValueError('EXPECTED_SORTED_32_CALIBRATION_SCORES')
    top, second = ordered[-1], ordered[-2]
    p_max = int(score > top)
    p_second = int(score > second)
    # Choose rank31 with independent probability 13/20, otherwise rank32.
    p_mixture = Fraction(7, 20)*p_max + Fraction(13, 20)*p_second
    return {'rank32': Fraction(p_max), 'rank31': Fraction(p_second), 'mixture': p_mixture}


def selfcheck():
    normal = list(range(32))
    assert probabilities(30, normal)['mixture'] == 0
    assert probabilities(30.5, normal)['mixture'] == Fraction(13, 20)
    assert probabilities(31, normal)['mixture'] == Fraction(13, 20)
    assert probabilities(32, normal)['mixture'] == 1
    assert probabilities(31, [0]*31+[31])['mixture'] == Fraction(13, 20)
    # Uniform random test rank under continuous exchangeability: first,
    # second largest produce probabilities 1 and .65, all others zero.
    assert (Fraction(1, 1) + Fraction(13, 20))/33 == Fraction(1, 20)
    print('SELF_CHECK_PASS')


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--selfcheck', action='store_true')
    group.add_argument('--execute', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.selfcheck:
        selfcheck()
        return
    protocol = json.loads(PROTOCOL.read_text())
    if protocol['status'] != 'FROZEN_READY_TO_RUN' or protocol['runner_sha256'] != sha(Path(__file__)):
        raise SystemExit('PROTOCOL_OR_RUNNER_HASH_MISMATCH')
    for path, expected in ((SCORES, protocol['scores_sha256']), (SELECTION, protocol['selection_sha256'])):
        if sha(path) != expected:
            raise SystemExit('FROZEN_INPUT_HASH_MISMATCH')
    if not args.output or args.output.exists():
        raise SystemExit('OUTPUT_MUST_BE_NEW')
    scores = json.loads(SCORES.read_text())
    selection = json.loads(SELECTION.read_text())
    labels = {r['image']: r['label'] for r in selection['samples']}
    cal = collections.defaultdict(list)
    query = collections.defaultdict(dict)
    for row in scores:
        if row['arm'] != 'global_1nn' or row['k'] != 4:
            continue
        key = row['class_name'], row['seed']
        if row['role'] == 'calibration':
            cal[key].append(row['score'])
        elif row['role'] == 'development_query':
            qkey = row['class_name'], row['image'], labels[row['image']]
            if row['seed'] in query[qkey]:
                raise ValueError('DUPLICATE_QUERY_SEED')
            query[qkey][row['seed']] = row['score']
    if len(cal) != 12 or any(len(v) != 32 for v in cal.values()) or len(query) != 96:
        raise ValueError('INPUT_COUNT_MISMATCH')
    cal = {key: sorted(values) for key, values in cal.items()}
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    per_image = []
    for (cls, image, label), values in sorted(query.items()):
        if set(values) != set(SEEDS):
            raise ValueError('MISSING_REFERENCE_SEED')
        for seed in SEEDS:
            p = probabilities(values[seed], cal[(cls, seed)])
            per_image.append({'class': cls, 'image': image, 'label': label, 'seed': seed,
                              'score': values[seed], 'probabilities': {k: float(v) for k, v in p.items()}})
            groups[(cls, seed)][label].append(p)
    metrics = []
    for (cls, seed), rows in sorted(groups.items()):
        if any(len(rows[label]) != 12 for label in ('normal', 'anomaly')):
            raise ValueError('UNEXPECTED_QUERY_CLASS_COUNT')
        for arm in ('rank32', 'rank31', 'mixture'):
            fp = sum(p[arm] for p in rows['normal'])
            fn = sum(1-p[arm] for p in rows['anomaly'])
            metrics.append({'class': cls, 'seed': seed, 'arm': arm,
                            'expected_fp': float(fp), 'expected_fn': float(fn),
                            'expected_fpr': float(fp/12), 'expected_fnr': float(fn/12),
                            'threshold_tied': cal[(cls,seed)][-2] == cal[(cls,seed)][-1]})
    by = collections.defaultdict(dict)
    for m in metrics: by[m['class'], m['seed']][m['arm']] = m
    per_class = {}
    for cls in sorted({key[0] for key in by}):
        fn_gain = sum(by[(cls,s)]['rank32']['expected_fn'] - by[(cls,s)]['mixture']['expected_fn'] for s in SEEDS)/3
        fp_cost = sum(by[(cls,s)]['mixture']['expected_fp'] - by[(cls,s)]['rank32']['expected_fp'] for s in SEEDS)/3
        per_class[cls] = {'expected_fn_reduction_per_12': fn_gain, 'expected_fp_increase_per_12': fp_cost}
    fn_gain = sum(v['expected_fn_reduction_per_12'] for v in per_class.values())
    fp_cost = sum(v['expected_fp_increase_per_12'] for v in per_class.values())
    qualifies = fn_gain >= 2 and fp_cost <= 1 and all(v['expected_fp_increase_per_12'] <= 1 for v in per_class.values())
    result = {'status': 'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if qualifies else 'SCREEN_CRITERIA_NOT_MET',
              'class_deltas': per_class, 'expected_fn_reduction_per_48': fn_gain,
              'expected_fp_increase_per_48': fp_cost,
              'tie_groups': sum(m['threshold_tied'] for m in metrics if m['arm'] == 'rank32'),
              'metrics': metrics, 'probabilities': per_image,
              'protocol_sha256': sha(PROTOCOL), 'input_scores_sha256': sha(SCORES),
              'scope': 'Data-driven post-hoc development screen. Fractions are exact expectations over an independent hypothetical threshold coin, not realized binary decisions. Same images recur across seeds; unknown acquisition groups and exchangeability. No localization or method/generalization claim.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','probabilities')}, indent=2))


if __name__ == '__main__':
    main()
