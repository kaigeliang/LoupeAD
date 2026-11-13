"""Evaluate candidate C with fixed seed discovery and matched location controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.stats import rankdata


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def top(values, valid, k=10):
    indices = np.flatnonzero(valid)
    order = np.lexsort((indices, -values[indices]))
    ranked = indices[order]
    cutoff_tie = len(ranked) > k and values[ranked[k - 1]] == values[ranked[k]]
    return ranked[:k], bool(cutoff_tie)


def analyze_class(rows, values, keep):
    n = len(rows)
    valid = keep.reshape(n, -1)
    scores = np.array([row['scores'][:2] for row in rows])
    tile_y, tile_x = np.indices((32, 32)) // 8
    tile = (tile_y * 4 + tile_x).ravel()
    rings = []
    for grid in keep:
        inner = binary_erosion(grid, structure=np.ones((3, 3), bool))
        core = binary_erosion(inner, structure=np.ones((3, 3), bool))
        rings.append((grid.astype(np.int8) + inner + core).ravel())
    rings = np.array(rings)
    discovery = {}
    for k in (5, 10):
        idx = [set(top(scores[:, s], np.ones(n, bool), k)[0]) for s in range(2)]
        discovery[k] = idx[0] & idx[1]
    tops, quantiles, consensus, ties = [], [], [], []
    for maps, support in zip(values.reshape(n, 3, -1), valid, strict=True):
        selected = [top(v, support) for v in maps]
        # Twice the average rank is integral, so equal rank sums stay exactly tied.
        ranks = np.zeros_like(maps, dtype=np.int64)
        ranks[:, support] = (2 * rankdata(maps[:, support], axis=1)).astype(np.int64)
        selected_consensus, tie = top(ranks[:2].sum(axis=0), support)
        tops.append(np.array([x[0] for x in selected]))
        quantiles.append(ranks[2] / (2 * support.sum()))
        consensus.append(selected_consensus)
        ties.append([tie, *[x[1] for x in selected]])
    tops, quantiles, consensus = map(np.asarray, (tops, quantiles, consensus))
    evaluation = np.zeros_like(valid)
    np.put_along_axis(evaluation, tops[:, 2], True, axis=1)
    results = []
    mean_score = scores.mean(axis=1)
    fractions = valid.mean(axis=1)
    for i, selected in enumerate(consensus):
        strata = 3 * tile + rings[i] - 1
        all_counts = np.bincount(strata[valid[i]], minlength=48)
        discovery_counts = np.bincount(strata[selected], minlength=48)
        held_counts = np.bincount(strata[evaluation[i]], minlength=48)
        conditional = np.divide(held_counts, all_counts, out=np.zeros(48), where=all_counts > 0)
        geometry = float(discovery_counts @ conditional / 10)
        geometry_rank = sum(quantiles[i, (strata == s) & valid[i]].mean() * discovery_counts[s]
                            for s in np.flatnonzero(discovery_counts)) / 10
        eligible = valid[:, selected].all(axis=1) & (np.abs(fractions - fractions[i]) <= .1)
        eligible &= (rings[:, selected] == rings[i, selected]).sum(axis=1) >= 8
        eligible[i] = False
        ids = np.flatnonzero(eligible)
        order = np.lexsort((ids, np.abs(mean_score[ids] - mean_score[i])))
        matches = ids[order[:5]] if len(ids) >= 5 else []
        cross = float(evaluation[np.ix_(matches, selected)].mean()) if len(matches) else None
        cross_rank = float(quantiles[np.ix_(matches, selected)].mean()) if len(matches) else None
        results.append(dict(
            image=rows[i]['image'], hard10=i in discovery[10], hard5=i in discovery[5],
            overlap=float(evaluation[i, selected].mean()), geometry=geometry, cross=cross,
            single17=float(evaluation[i, tops[i, 0]].mean()), single29=float(evaluation[i, tops[i, 1]].mean()),
            rank=float(quantiles[i, selected].mean()), geometry_rank=float(geometry_rank), cross_rank=cross_rank,
            top10_seed43=sorted(map(int, tops[i, 2])), discovery_top10=sorted(map(int, selected)),
            eligible_controls=len(ids), matches=[rows[j]['image'] for j in matches], ties=ties[i],
        ))
    return results


def summarize(rows, group):
    selected = [r for r in rows if group == 'all' or r[group]]
    matched = [r for r in selected if r['cross'] is not None]
    assert selected
    result = dict(n=len(selected), n_matched=len(matched))
    for name in ('overlap', 'geometry', 'single17', 'single29', 'rank', 'geometry_rank'):
        result[name] = float(np.mean([r[name] for r in selected]))
    result['matched'] = None
    if matched:
        result['matched'] = {name: float(np.mean([r[name] for r in matched]))
                             for name in ('overlap', 'geometry', 'cross', 'rank', 'geometry_rank', 'cross_rank')}
    return result


def bootstrap(per_class, group):
    rng = np.random.default_rng(20261113)
    samples = []
    for rows in per_class:
        matched = [r for r in rows if (group == 'all' or r[group]) and r['cross'] is not None]
        if not matched:
            return None
        matrix = np.array([[r['overlap'] - r['geometry'], r['overlap'] - r['cross']] for r in matched])
        samples.append(matrix[rng.integers(len(matched), size=(5000, len(matched)))].mean(axis=1))
    draws = np.mean(samples, axis=0)
    return dict(macro=np.mean([[(np.mean([r['overlap'] - r[k] for r in rows
                                         if (group == 'all' or r[group]) and r['cross'] is not None]))
                                 for k in ('geometry', 'cross')] for rows in per_class], axis=0).tolist(),
                interval=np.percentile(draws, [2.5, 97.5], axis=0).T.tolist())


def evaluate(protocol, replay, arrays, out):
    p = json.loads(protocol.read_text())
    receipt = json.loads(replay.read_text())
    assert receipt['status'] == 'EXACT_NORMAL_MAP_REPLAY'
    assert sha(protocol) == receipt['protocol_sha256']
    assert sha(arrays) == receipt['arrays_sha256']
    history = receipt['rows']
    assert len(history) == len({r['image'] for r in history}) == 602
    scopes = ('all', 'hard10', 'hard5')
    readouts = {}
    with np.load(arrays, allow_pickle=False) as data:
        keep = data['keep']
        assert keep.shape == (602, 32, 32) and keep.dtype == np.bool_
        for name in ('native', 'smoothed'):
            grids = data[name]
            assert grids.shape == (602, 3, 32, 32) and np.isfinite(grids).all()
            summaries = {}
            per_class = []
            for category in p['cohort']:
                ids = [i for i, r in enumerate(history) if r['category'] == category]
                rows = [history[i] for i in ids]
                results = analyze_class(rows, grids[ids], keep[ids])
                per_class.append(results)
                summaries[category] = {scope: summarize(results, scope) for scope in scopes}
            ties = np.sum([r['ties'] for rows in per_class for r in rows], axis=0)
            readouts[name] = dict(summaries=summaries, cutoff_ties=ties.tolist(),
                                  bootstrap={s: bootstrap(per_class, s) for s in scopes},
                                  rows=[r for rows in per_class for r in rows])
    summary = readouts['native']['summaries']
    recurrence_classes, hard_classes = [], []
    for category, result in summary.items():
        a, h = result['all'], result['hard10']
        am, hm = a['matched'], h['matched']
        if am and a['n_matched'] / a['n'] >= .80 and min(am['overlap'] - am['geometry'], am['overlap'] - am['cross']) >= .10:
            recurrence_classes.append(category)
            if hm and h['n_matched'] >= 3 and hm['overlap'] > max(hm['geometry'], hm['cross']):
                hard_classes.append(category)
    native_rows = readouts['native']['rows']
    rng = np.random.default_rng(20261113)
    arms = ('single17', 'single29')
    by_image = {r['image']: r for r in history}
    class_gains = []
    draws = []
    for category in p['cohort']:
        values = np.array([[r['overlap'] - r[arm] for arm in arms]
                           for r in native_rows if by_image[r['image']]['category'] == category])
        class_gains.append(values.mean(axis=0))
        draws.append(values[rng.integers(len(values), size=(5000, len(values)))].mean(axis=1))
    gains = dict(zip(arms, np.mean(class_gains, axis=0).tolist(), strict=True))
    intervals = dict(zip(arms, np.percentile(np.mean(draws, axis=0), [2.5, 97.5], axis=0).T.tolist(), strict=True))
    gates = dict(recurrence_classes=recurrence_classes, hard_classes=hard_classes,
                 recurrence_pass=len(hard_classes) >= 4, gain=gains, gain_interval=intervals,
                 gain_pass=min(gains.values()) >= .02)
    gates['advance'] = gates['recurrence_pass'] and gates['gain_pass']
    result = dict(protocol_sha256=sha(protocol), replay_sha256=sha(replay), arrays_sha256=sha(arrays),
                  analyzer_sha256=sha(Path(__file__)), gates=gates, readouts=readouts)
    with out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(gates, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'replay', 'arrays', 'out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(args.protocol, args.replay, args.arrays, args.out)
