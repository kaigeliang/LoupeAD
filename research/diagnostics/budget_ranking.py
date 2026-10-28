"""Budget screen math: finite-pool subset integration and prespecified gates."""
from functools import lru_cache
import numpy as np
from scipy.stats import hypergeom, rankdata


def level(alpha):
    if alpha == .1: return 1, 10
    if alpha == .05: return 1, 20
    raise ValueError('Unfrozen alpha')


def observed(cal, query, alpha, smoothed=False):
    cal, query = np.asarray(cal), np.asarray(query)
    g = (cal[:, None] > query[None, :]).sum(0)
    e = (cal[:, None] == query[None, :]).sum(0)
    num, den = level(alpha)
    if smoothed:
        return np.clip((num*(len(cal)+1)-den*g)/(den*(e+1)), 0, 1)
    return (den*(1+g+e) <= num*(len(cal)+1)).astype(float)


@lru_cache(None)
def subset_probability(N, n, greater, equal, alpha, smoothed):
    """Uniform size-n subset, and (if requested) an independent uniform tie rank."""
    if not 0 < n <= N or greater+equal > N:
        raise ValueError('Invalid population')
    num, den = level(alpha)
    if not smoothed:
        cut = num*(n+1)//den-1
        return float(hypergeom.cdf(cut, N, greater+equal, n))
    if n == N:
        return float(np.clip((num*(n+1)-den*greater)/(den*(equal+1)), 0, 1))
    # Select e tied scores, then g greater scores from the non-tied population.
    total = 0.
    for e in range(max(0, n-(N-equal)), min(equal, n)+1):
        pe = hypergeom.pmf(e, N, equal, n)
        if N == equal:
            total += pe*min(1., num*(n+1)/(den*(e+1)))
            continue
        g = np.arange(max(0, n-e-(N-equal-greater)), min(greater, n-e)+1)
        pg = hypergeom.pmf(g, N-equal, greater, n-e)
        alarm = np.clip((num*(n+1)-den*g)/(den*(e+1)), 0, 1)
        total += float(pe*np.dot(pg, alarm))
    return float(total)


def integrated(cal, query, n, alpha, smoothed=False):
    cal, query = np.asarray(cal), np.asarray(query)
    greater = (cal[:, None] > query[None, :]).sum(0)
    equal = (cal[:, None] == query[None, :]).sum(0)
    return np.array([subset_probability(len(cal), n, int(g), int(e), alpha, smoothed)
                     for g, e in zip(greater, equal)])


def auc(y, score):
    y = np.asarray(y, bool); n = int(y.sum()); m = int((~y).sum())
    return float((rankdata(score)[y].sum()-n*(n+1)/2)/(n*m))


def wilson(count, n):
    """Descriptive interval for integer observed FP/TP counts, not pooled repeats."""
    z = 1.959963984540054; p = count/n; d = 1+z*z/n
    mid = (p+z*z/(2*n))/d
    rad = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0., float(mid-rad)), min(1., float(mid+rad))]


def supported(summary, interval, gates):
    gap = summary['tpr_gap']; sign = int(np.sign(gap))
    risk = (max(summary['fpr']) <= gates['max_macro_fpr']+1e-12 and
            max(summary['class_fpr_max']) <= gates['max_class_fpr']+1e-12 and
            abs(summary['fpr_gap']) <= gates['max_macro_fpr_gap']+1e-12)
    direction = (abs(gap) >= gates['min_tpr_gap'] and
                 (interval[0] > 0 if sign > 0 else interval[1] < 0) and
                 sum(np.sign(summary['class_tpr_gaps']) == sign) >= gates['min_supporting_classes'] and
                 sum(np.sign(summary['seed_tpr_gaps']) == sign) >= gates['min_supporting_reference_seeds'])
    return dict(risk=bool(risk), direction=bool(direction), sign=sign)


def decide(engineering, support, summaries, intervals, stability, protocol):
    gates = protocol['gates']; budgets = [str(x) for x in protocol['budgets']]
    checks = {mode: {r: supported(s, intervals[mode][r], gates) for r, s in summaries[mode].items()}
              for mode in ('deterministic', 'smoothed')}
    qualified, excluded = {}, {}
    for mode in checks:
        old = checks[mode]['free']; qualified[mode] = []; excluded[mode] = []
        for b in budgets:
            new = checks[mode][b]
            if (old['risk'] and old['direction'] and new['risk'] and new['direction'] and
                    old['sign'] == -new['sign'] and stability[mode][b] >= gates['min_deployment_reversal_fraction']):
                qualified[mode].append(b)
            low, high = intervals[mode][b]
            excludes = low > -gates['min_tpr_gap'] if old['sign'] > 0 else high < gates['min_tpr_gap']
            if old['risk'] and old['direction'] and new['risk'] and excludes:
                excluded[mode].append(b)
    common = sorted(set(qualified['deterministic']) & set(qualified['smoothed']))
    same_old = checks['deterministic']['free']['sign'] == checks['smoothed']['free']['sign']
    if not all(engineering.values()): status = 'INVALID_STOP'
    elif not all(support.values()): status = 'INCONCLUSIVE_STOP'
    elif not same_old: status = 'INCONCLUSIVE_STOP'
    elif len(common) >= gates['min_reversal_budgets'] and same_old:
        status = 'ELIGIBLE_FOR_INDEPENDENT_CONFIRMATION_ONLY'
    elif len(qualified['deterministic']) >= gates['min_reversal_budgets']:
        status = 'DISCRETIZATION_SENSITIVE_STOP'
    elif len(set(excluded['deterministic']) & set(excluded['smoothed'])) >= 2:
        status = 'NO_STABLE_REVERSAL_STOP'
    else: status = 'INCONCLUSIVE_STOP'
    return dict(status=status, regime_checks=checks, qualified_budgets=qualified,
                reversal_excluded_budgets=excluded, next_experiment_authorized=False)
