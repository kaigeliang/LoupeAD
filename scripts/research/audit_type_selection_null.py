"""Conditional permutation diagnostic for post-hoc type selection inflation.

Fixed 10,000 within-category permutations, seed 17. No detector is fitted.
Run with numpy: --root REPO --out NEW_JSON. Never overwrites evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    started = time.monotonic()
    base = args.root / 'research/outputs/crossworktree_direction_audit_v1'
    names = ['extended_failure_details.json', 'extended_defect_type_join.json',
             'type_selection_ceiling.json']
    src = {n: json.loads((base/n).read_text()) for n in names}
    ty = {r['image']: r['types'] for r in src[names[1]]['rows']}
    rows = sorted((r for r in src[names[0]]['rows'] if r['label'] == 1
                   and len(ty[r['image']]) == 1), key=lambda r: r['image'])
    categories = sorted({r['category'] for r in rows})
    cfg = sorted(o['config'] for o in rows[0]['observations'])
    metrics = ['normal_cost_le_10pct', 'original_alert', 'original_gt_hit']
    x = np.zeros((len(rows), len(cfg), 3), dtype=np.int64)
    for i, r in enumerate(rows):
        for o in r['observations']:
            x[i, cfg.index(o['config'])] = [10*o['normal_at_or_above'] <= o['normal_comparators'],
                                           bool(o['alert']), bool(o['gt_any_hit'])]
    cat = np.array([categories.index(r['category']) for r in rows])
    cells = sorted({(r['category'], ty[r['image']][0]) for r in rows})
    labels = np.array([cells.index((r['category'], ty[r['image']][0])) for r in rows])
    subsets = [np.flatnonzero(cat == k) for k in range(len(categories))]
    cat_totals = np.zeros((len(categories), len(cfg), 3), dtype=np.int64)
    np.add.at(cat_totals, cat, x)
    base_oracle = cat_totals.max(axis=1).sum(axis=0)
    def loo_value(totals):
        best = totals.max(axis=1, keepdims=True)
        ties = totals == best
        return ((ties*x).sum(axis=1)/ties.sum(axis=1)).sum(axis=0)
    base_loo = loo_value(cat_totals[cat]-x)
    def evaluate(lab):
        totals = np.zeros((len(cells), len(cfg), 3), dtype=np.int64)
        np.add.at(totals, lab, x)
        oracle = totals.max(axis=1).sum(axis=0)
        train = totals[lab]-x
        singleton = np.bincount(lab, minlength=len(cells))[lab] == 1
        train[singleton] = (cat_totals[cat]-x)[singleton]
        return oracle, loo_value(train)
    observed, loo = evaluate(labels)
    for j, m in enumerate(metrics):
        assert int(observed[j]) == src[names[2]]['results'][m]['category_type']['oracle_coverage']
        assert int(base_oracle[j]) == src[names[2]]['results'][m]['category']['oracle_coverage']
    rng = np.random.default_rng(17)
    null = np.zeros((10000, 2, 3))
    for b in range(10000):
        shuffled = labels.copy()
        for ids in subsets:
            shuffled[ids] = rng.permutation(labels[ids])
        null[b] = evaluate(shuffled)
    summary = {}
    for j, m in enumerate(metrics):
        summary[m] = {}
        for k, (kind, actual, baseline) in enumerate([('oracle', observed, base_oracle),
                                                      ('leave_one_out', loo, base_loo)]):
            vals = null[:, k, j]
            exceed = int(np.count_nonzero(vals >= actual[j]-1e-10))
            summary[m][kind] = {'observed': float(actual[j]), 'category_baseline': float(baseline[j]),
                'gain': float(actual[j]-baseline[j]), 'null_mean': float(vals.mean()),
                'null_quantiles_025_50_975': np.quantile(vals, [.025,.5,.975]).tolist(),
                'null_ge_observed': exceed, 'permutation_p_plus_one': (exceed+1)/10001}
    out = {'status': 'CONDITIONAL_PERMUTATION_DIAGNOSTIC', 'n': len(rows),
           'permutations': 10000, 'seed': 17, 'numpy': np.__version__,
           'input_sha256': {n: hashlib.sha256((base/n).read_bytes()).hexdigest() for n in names},
           'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'summary': summary, 'seconds': time.monotonic()-started,
           'limits': ['Primary endpoint is normal-cost coverage; other endpoints descriptive.',
                     'Conditional randomization reference, not a population causal test.',
                     'All samples development; real type known to oracle and leave-one-out.',
                     'LOO breaks ties uniformly in expectation; singleton falls back to category excluding query.',
                     'No normal routing, calibrated combined FPR, new features, or deployable model.']}
    with args.out.open('x') as f:
        json.dump(out, f, indent=2)
        f.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
