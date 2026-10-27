"""Decompose frozen probe AUC by fold pairs and corrected peak GT location.

CPU-only post-hoc analysis: no model imports, fitting, prediction, new features,
threshold selection, or revised scientific gates. Run from the repository root:
  uv run --with numpy==2.4.6 python scripts/research/analyze_saved_probe_ranking.py \
    --repo . --output research/outputs/latent_ranking_diagnosis_v1

Every within-fold comparison uses the SAME positive/normal pairs in GROUP5 and
LOCO. AUC is pair-weighted within each class/seed/condition, then macro averaged.
Subgroup contributions use the parent cohort denominator, so they add exactly;
subgroup standalone AUC uses available cells only and reports missing coverage.
"""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import collections
import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

ARMS = ('RAW_HF', 'SCALAR', 'DIRECTION', 'ABS_DIRECTION', 'INSTANCE', 'RANDOM_SIGN')
LOCATIONS = ('small_GT', 'large_GT', 'outside_GT')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)) as f:
        return json.load(f)


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def table(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key(row):
    return row['class_name'], int(row['seed']), row['condition'], row['image']


def credits(pos, neg):
    return (pos[:, None] > neg[None, :]).astype(float) + .5 * (pos[:, None] == neg[None, :])


def search_credit_sum(pos, neg):
    """Second formula: sorted negative ranks, including half credit for ties."""
    neg = np.sort(neg)
    return float(np.sum((np.searchsorted(neg, pos, side='left') +
                         np.searchsorted(neg, pos, side='right')) / 2))


def run(repo, out):
    started = time.monotonic()
    assert not out.exists(), 'Fresh output required; never overwrite a receipt'
    root = repo / 'research/outputs'
    prior = root / 'cached_information_probe_v1'
    repaired = root / 'latent_information_probe_repaired_v1'
    location = root / 'defect_evidence_location_v1/corrected'
    inputs = [prior/'rows.json', repaired/'run/scores.npz', repaired/'run/metrics.csv',
              repaired/'run/split_audit.json', repaired/'run/receipt.json',
              repaired/'probe_execution.json', repaired/'request.json.gz',
              location/'rows.json.gz', location/'receipt.json']
    hashes = {str(p.relative_to(repo)): sha(p) for p in inputs}
    for base in (repaired/'run', location):
        for name, digest in read(base/'receipt.json')['artifacts'].items():
            assert sha(base/name) == digest, str(base/name)
    assert sha(prior/'rows.json') == read(repaired/'probe_execution.json')['prior_sha256']['rows.json']
    rows = read(prior/'rows.json')
    loc = {key(r): r for r in read(location/'rows.json.gz')}
    request = {key(r): r for r in read(repaired/'request.json.gz')['queries']}
    assert len(rows) == len(loc) == len(request) == len({key(r) for r in rows}) == 11520
    assert set(loc) == set(request) == {key(r) for r in rows}
    locations = []
    for r in rows:
        l = loc[key(r)]
        for field in ('label', 'has_small', 'HF_alarm'):
            assert r[field] == l[field]
        assert l['global_peak_xy'] == request[key(r)]['peak_xy']
        flags = [l['peak_in_small'], l['peak_in_large'], l['peak_in_background']]
        assert sum(flags) == 1
        if r['label'] == 0:
            assert flags == [False, False, True]
        if l['only_small']:
            assert l['has_small'] and not l['peak_in_large']
        locations.append(LOCATIONS[flags.index(True)])
    locations = np.array(locations)
    images = np.array([r['image'] for r in rows])
    fold = np.array([r['fold'] for r in rows])
    label = np.array([r['label'] for r in rows])
    classes = np.array([r['class_name'] for r in rows])
    cohorts = {'all_anomaly': label == 1,
               'has_small': np.array([r['has_small'] for r in rows]),
               'only_small': np.array([loc[key(r)]['only_small'] for r in rows])}
    for image in set(images):
        assert len(set(fold[images == image])) == 1
        assert np.sum(images == image) == 12
    for s in read(repaired/'run/split_audit.json'):
        test = fold == int(s['group']) if s['regime'] == 'GROUP5' else classes == s['group']
        assert sorted(set(images[test])) == s['test_originals']
        assert sorted(set(images[~test])) == s['train_originals']
        assert not set(s['test_originals']) & set(s['train_originals'])
    scores = dict(np.load(repaired/'run/scores.npz', allow_pickle=False))
    assert set(scores) == {'GROUP5', 'LOCO'}
    assert all(v.shape == (11520, 6) and np.isfinite(v).all() for v in scores.values())
    assert np.array_equal(scores['GROUP5'][:, 0], scores['LOCO'][:, 0])
    cells = collections.defaultdict(list)
    for i, row in enumerate(rows):
        cells[key(row)[:3]].append(i)
    assert len(cells) == 72
    out.mkdir(parents=True)
    protocol = dict(status='POST_HOC_SAVED_SCORE_ANALYSIS', source_sha256=sha(__file__),
        inputs=hashes, arms=ARMS, cohorts=list(cohorts), locations=LOCATIONS,
        fold_scopes=['all_pairs', 'within_fold', 'cross_fold'],
        aggregation='Within cell pair-weighted; then equal macro across class/seed/condition. Subgroup AUC over nonempty cells only; contributions divided by parent pairs and all parent cells.',
        definition='small means 8-connected GT component area <=196 on 448 grid; corrected global peak point, not patch content or ViT receptive field.',
        causal_limit='Descriptive partition of fixed predictions, not effect of moving peaks or correcting training supervision. No counterfactual refit.',
        resources=dict(GPU_calls=0, encoder_calls=0, model_fits=0, prediction_calls=0, CPU_threads=2),
        inference='No new significance test or independent confirmation; replicas are not independent images.',
        oracle_threshold='Reuse old per-cell test-normal rank95 thresholds for diagnostics only; no new subgroup/fold thresholds.')
    save(out/'protocol.json', protocol)
    metrics, folds, counts, decisions = [], [], [], []
    formula_checks = 0
    max_error = 0.
    for cell, indices in sorted(cells.items()):
        ii = np.array(indices)
        nn = ii[label[ii] == 0]
        metadata = dict(class_name=cell[0], seed=cell[1], condition=cell[2])
        for cohort, mask in cohorts.items():
            pp = ii[mask[ii]]
            assert len(pp) > 0 and len(nn) > 0
            same = fold[pp, None] == fold[nn][None, :]
            scope_masks = {'all_pairs': np.ones_like(same), 'within_fold': same, 'cross_fold': ~same}
            for location_name in ('all',) + LOCATIONS:
                selected = np.ones(len(pp), bool) if location_name == 'all' else locations[pp] == location_name
                counts.append(dict(**metadata, cohort=cohort, location=location_name,
                    observations=int(selected.sum()), originals=len(set(images[pp[selected]])),
                    normals=len(nn)))
            credit = {regime: [credits(s[pp, ai], s[nn, ai]) for ai in range(6)]
                      for regime, s in scores.items()}
            # Independent binary search formula per fold; sums also check cross-fold partition.
            for regime, z in scores.items():
                for ai, arm in enumerate(ARMS):
                    c = credit[regime][ai]
                    for f in range(5):
                        pidx, nidx = pp[fold[pp] == f], nn[fold[nn] == f]
                        total = search_credit_sum(z[pidx, ai], z[nidx, ai])
                        value = c[np.ix_(fold[pp] == f, fold[nn] == f)].sum()
                        max_error = max(max_error, abs(total - value)); formula_checks += 1
                        folds.append(dict(**metadata, cohort=cohort, regime=regime, arm=arm,
                            fold=f, positives=len(pidx), normals=len(nidx), pairs=len(pidx)*len(nidx),
                            AUC=total/(len(pidx)*len(nidx)) if len(pidx)*len(nidx) else None))
                    for scope, pair_mask in scope_masks.items():
                        denominator = int(pair_mask.sum())
                        for location_name in ('all',) + LOCATIONS:
                            selected = np.ones(len(pp), bool) if location_name == 'all' else locations[pp] == location_name
                            eligible = pair_mask & selected[:, None]
                            pairs = int(eligible.sum())
                            wins = float(c[eligible].sum())
                            # Full subgroup is independently checked without matrix comparison.
                            if scope == 'all_pairs':
                                expected = search_credit_sum(z[pp[selected], ai], z[nn, ai])
                                max_error = max(max_error, abs(wins-expected)); formula_checks += 1
                            metrics.append(dict(**metadata, cohort=cohort, regime=regime, arm=arm,
                                scope=scope, location=location_name, positives=int(selected.sum()),
                                normals=len(nn), pairs=pairs, parent_pairs=denominator,
                                pair_mass=pairs/denominator, wins=wins, AUC=wins/pairs if pairs else None,
                                contribution=wins/denominator))
            # Old oracle decisions; normal comparator is full same class/seed/condition.
            for regime, z in scores.items():
                for ai, arm in enumerate(ARMS):
                    threshold = np.sort(z[nn, ai])[(95*len(nn)+99)//100-1]
                    base_t = np.sort(z[nn, 0])[(95*len(nn)+99)//100-1]
                    alarm = z[pp, ai] > threshold
                    base = z[pp, 0] > base_t
                    for name in LOCATIONS:
                        sel = locations[pp] == name
                        decisions.append(dict(**metadata, cohort=cohort, regime=regime, arm=arm,
                            location=name, observations=int(sel.sum()), FN=int(np.sum(sel & ~alarm)),
                            new_FN_vs_RAW=int(np.sum(sel & base & ~alarm)),
                            rescued_FN_vs_RAW=int(np.sum(sel & ~base & alarm))))
    assert max_error < 1e-12
    # Exact reconstruction of every old AUC cell and all location/fold partitions.
    lookup = {(r['class_name'], r['seed'], r['condition'], r['cohort'], r['regime'],
               r['arm'], r['scope'], r['location']): r for r in metrics}
    reconstruction_checks = 0
    with (repaired/'run/metrics.csv').open() as f:
        for old in csv.DictReader(f):
            for cohort, field in [('all_anomaly', 'AUROC'), ('has_small', 'small_AUROC')]:
                k = old['class_name'], int(old['seed']), old['condition'], cohort, old['regime'], old['arm']
                assert abs(lookup[k+('all_pairs','all')]['AUC']-float(old[field])) < 1e-12
                reconstruction_checks += 1
    for k, r in lookup.items():
        if k[-1] != 'all':
            continue
        pieces = [lookup[k[:-1]+(name,)] for name in LOCATIONS]
        assert sum(p['pairs'] for p in pieces) == r['pairs']
        assert abs(sum(p['contribution'] for p in pieces)-r['AUC']) < 1e-12
        reconstruction_checks += 1
        if k[-2] == 'all_pairs':
            pieces = [lookup[k[:-2]+(scope,'all')] for scope in ('within_fold','cross_fold')]
            assert sum(p['pairs'] for p in pieces) == r['pairs']
            assert abs(sum(p['wins'] for p in pieces)-r['wins']) < 1e-12
            reconstruction_checks += 1
    grouped = collections.defaultdict(list)
    for r in metrics:
        for cls in ('all', r['class_name']):
            grouped[cls, r['cohort'], r['arm'], r['scope'], r['location']].append(r)
    summary = []
    for (cls, cohort, arm, scope, location_name), rr in sorted(grouped.items()):
        g = [r for r in rr if r['regime'] == 'GROUP5']
        l = [r for r in rr if r['regime'] == 'LOCO']
        assert len(g) == len(l)
        valid = [i for i in range(len(g)) if g[i]['pairs']]
        assert all(g[i]['pairs'] == l[i]['pairs'] for i in range(len(g)))
        avg = lambda name, seq: float(np.mean([r[name] for r in seq]))
        ga = avg('AUC', [g[i] for i in valid]) if valid else None
        la = avg('AUC', [l[i] for i in valid]) if valid else None
        mass = avg('pair_mass', g)
        contrib = avg('contribution', g)-avg('contribution', l)
        selected = cohorts[cohort] & ((classes == cls) if cls != 'all' else True)
        if location_name != 'all':
            selected &= locations == location_name
        summary.append(dict(class_name=cls, cohort=cohort, arm=arm, scope=scope,
            location=location_name, cells=len(g), nonempty_cells=len(valid),
            observations=int(selected.sum()), unique_originals=len(set(images[selected])),
            mean_pair_mass=mass, GROUP5_AUC=ga, LOCO_AUC=la,
            gap_pp=(ga-la)*100 if valid else None, gap_contribution_pp=contrib*100,
            mass_normalized_gap_pp=contrib/mass*100 if mass else None))
    supervision = []
    for s in read(repaired/'run/split_audit.json'):
        train = np.isin(images, s['train_originals']) & (label == 1)
        for name in LOCATIONS:
            sel = train & (locations == name)
            supervision.append(dict(regime=s['regime'], group=s['group'], location=name,
                anomalous_training_observations=int(train.sum()), selected_observations=int(sel.sum()),
                selected_unique_originals=len(set(images[sel])), fraction=float(sel.sum()/train.sum())))
    for name, records in [('cell_metrics.csv', metrics), ('fold_metrics.csv', folds),
                          ('summary.csv', summary), ('counts.csv', counts),
                          ('oracle_decisions.csv', decisions), ('training_peak_composition.csv', supervision)]:
        table(out/name, records)
    assert all(sha(repo/p) == digest for p, digest in hashes.items())
    assert not any(m in sys.modules for m in ('torch', 'sklearn', 'tensorflow'))
    save(out/'receipt.json', dict(status='COMPLETE_SAVED_PREDICTION_CPU_DIAGNOSIS',
        source_sha256=sha(__file__), input_hashes_unchanged=True, identity_rows=11520,
        originals=len(set(images)), metric_rows=len(metrics), formula_checks=formula_checks,
        max_formula_error=max_error, reconstruction_checks=reconstruction_checks,
        wall_seconds=time.monotonic()-started, numpy=np.__version__,
        GPU_calls=0, encoder_calls=0, model_fits=0, prediction_calls=0,
        review='Same-author independent formula checks; not independent reviewer verification.',
        limits=protocol['causal_limit'], artifacts={p.name:sha(p) for p in out.iterdir()}))
    print(json.dumps([r for r in summary if r['class_name']=='all' and r['cohort']=='has_small'
                      and r['arm'] in ('SCALAR','DIRECTION')], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.repo.resolve(), args.output.resolve())
