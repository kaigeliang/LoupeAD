#!/usr/bin/env python3
"""Finite-sample arithmetic and synthetic invariants only; no dataset/model access."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def split_rank(n, alpha):
    return math.ceil((n + 1) * (1 - Fraction(str(alpha))))


def tolerance_confidence(n, rank, tail):
    """P[Binomial(n, tail) >= n-rank+1], continuous-score exact value.

    With discrete scores/ties and a strict > threshold this is conservative.
    This is confidence over iid calibration draws, not a test FPR estimate.
    """
    require(1 <= rank <= n, 'Only finite observed order statistics')
    return math.fsum(math.comb(n, j) * tail ** j * (1 - tail) ** (n - j)
                     for j in range(n - rank + 1, n + 1))


def upper_tail(n, rank, confidence):
    lo, hi = 0., 1.
    for _ in range(100):
        mid = (lo + hi) / 2
        if tolerance_confidence(n, rank, mid) < confidence:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def minimum_maximum_rank_budget(tail, confidence):
    n = math.ceil(math.log1p(-confidence) / math.log1p(-tail))
    require(1 - (1-tail)**n >= confidence, 'Minimum budget insufficient')
    require(1 - (1-tail)**(n-1) < confidence, 'Budget is not minimum')
    return n


def synthetic_invariants():
    # Exact rational arithmetic includes tied, negative and unseen scores.
    cases = [[Fraction(7)] * 50,
             [Fraction(i) for i in range(50)],
             [Fraction(i // 3 - 8) for i in range(50)]]
    probes = [Fraction(i, 2) for i in range(-40, 121)]
    transforms = [(Fraction(1), Fraction(0)),
                  (Fraction(3, 7), Fraction(-11)),
                  (Fraction(13), Fraction(5, 2)),
                  (Fraction(1, 10**12), Fraction(0)),
                  (Fraction(10**12), Fraction(0))]
    checked = 0
    for calibration in cases:
        for alpha in [Fraction(1, 100), Fraction(1, 50), Fraction(1, 20)]:
            k = split_rank(len(calibration), alpha)
            base = sorted(calibration)[k-1] if k <= len(calibration) else None
            for a, b in transforms:
                mapped = sorted(a*s+b for s in calibration)
                threshold = mapped[k-1] if base is not None else None
                for score in probes:
                    raw_alarm = base is not None and score > base
                    mapped_alarm = threshold is not None and a*score+b > threshold
                    p = Fraction(1+sum(s >= score for s in calibration), len(calibration)+1)
                    require(raw_alarm == mapped_alarm == (p <= alpha),
                            'Strict alarm, conservative p-value or affine invariance failed')
                    checked += 1
    # Independently known closed form for the maximum order statistic.
    for n in [1, 2, 50, 59, 299]:
        for alpha in [.01, .05, .1]:
            require(abs(tolerance_confidence(n, n, alpha) - (1-(1-alpha)**n)) < 2e-14,
                    'Binomial tail disagrees with maximum closed form')
        require(abs(upper_tail(n, n, .95) - (1-.05**(1/n))) < 2e-14,
                'Inverted confidence disagrees with maximum closed form')
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    output = parser.parse_args().output.resolve()
    require(not output.exists(), 'Refusing to overwrite an existing receipt')
    checked = synthetic_invariants()
    rows = []
    for alpha in [.01, .02, .05]:
        n = 50
        k = split_rank(n, alpha)
        finite = k <= n
        rows.append({
            'calibration_n': n, 'nominal_alpha': alpha, 'rank': k,
            'finite_observed_threshold': finite,
            'threshold_if_rank_exceeds_n': None if finite else 'positive_infinity_never_alarm',
            'continuous_iid_marginal_tail': (n+1-k)/(n+1) if finite else 0.,
            'continuous_iid_confidence_fpr_le_nominal': tolerance_confidence(n, k, alpha) if finite else 1.,
            'continuous_iid_95pct_upper_fpr': upper_tail(n, k, .95) if finite else 0.,
        })
    result = {
        'status': 'PASS_THEOREM_ARITHMETIC_AND_SYNTHETIC_INVARIANTS_ONLY',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'inputs': 'No dataset, saved predictions or target samples read',
        'normal_budget_scope': '50 threshold normals per class; K4 references and 50 fit normals are separate roles',
        'rows': rows,
        'maximum_threshold_n50': {
            'confidence_fpr_le_05': tolerance_confidence(50, 50, .05),
            'fpr_upper_at_95pct_confidence': upper_tail(50, 50, .95),
        },
        'minimum_iid_n_using_sample_maximum': {
            'fpr05_confidence95': minimum_maximum_rank_budget(.05, .95),
            'fpr01_confidence95': minimum_maximum_rank_budget(.01, .95),
        },
        'synthetic_alarm_pvalue_affine_checks': checked,
        'assumptions': [
            'Scoring, fitting, aggregation and selection are fixed independently of threshold data.',
            'Marginal split-conformal statement requires exchangeable calibration and new normal scores.',
            'Binomial tolerance confidence additionally assumes iid calibration units from the same fixed normal distribution as future normals.',
            'Displayed exact probabilities assume continuous scores; ties with strict > give conservative bounds.',
            'Affine null control uses one positive scalar scale and offset within each independently calibrated class; it excludes map-level, input-dependent or cross-branch transformations.',
        ],
        'limitations': [
            'These are mathematical checks, not empirical certification of the existing adaptively studied development system.',
            'No arbitrary shift, dependence, unobserved source-group independence or simultaneous multi-class guarantee is established.',
            'An infinite threshold is a trivial zero-recall exception to finite observed-threshold sample requirements.',
            'No authorization or proposal to increase the frozen normal-data budget follows from sample-size arithmetic.',
            'Conformal p-values are not defect probabilities; FDR, per-image FPR and calibration-conditional confidence are different quantities.',
        ],
        'primary_sources': [
            'https://arxiv.org/html/2608.15090v1#S3.SS4',
            'https://doi.org/10.1214/22-AOS2244',
        ],
    }
    with output.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'rows': rows,
                      'synthetic_checks': checked, 'output': str(output)}, indent=2))


if __name__ == '__main__':
    main()
