"""Independent CPU-only Stage A reconstruction. Imports no producer modules.

Reads sealed JSON observations, never source images, test data, GT or GPU assets.
Rank correlation uses pairwise average ranks; AUC uses positive-negative pairs.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np

CONTROLS = ('image_margin', 'local_margin', 'low_contrast', 'low_gradient')
METRICS = ('rho_macro', 'rho_gain', 'auc_macro', 'auc_gain')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def ranks(x):
    a = np.asarray(x, dtype=float)
    return 1.0 + (a[:, None] > a[None, :]).sum(axis=1) + 0.5 * ((a[:, None] == a[None, :]).sum(axis=1) - 1)


def rho(x, y):
    if len(x) < 3:
        return None
    a, b = ranks(x), ranks(y)
    a -= a.mean(); b -= b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / den if den else None


def roc_auc(y, s):
    y, s = np.asarray(y, dtype=bool), np.asarray(s, dtype=float)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])).mean())


def average(values):
    return float(sum(values) / len(values)) if values and all(v is not None and math.isfinite(v) for v in values) else None


def quantile(values, q):
    """Independent linear order-statistic interpolation."""
    vals = sorted(values)
    if not vals:
        return None
    index = (len(vals) - 1) * q
    left, right = math.floor(index), math.ceil(index)
    return float(vals[left] + (index - left) * (vals[right] - vals[left]))


def metrics(cells, classes, amplitudes):
    correlations, abs_controls, aucs, auc_controls, counts = {}, {k: [] for k in CONTROLS}, {}, {k: [] for k in CONTROLS}, {}
    for cls in classes:
        subset = [c for c in cells if c['class_name'] == cls]
        target = [c['target'] for c in subset]
        correlations[cls] = rho([c['V'] for c in subset], target)
        for k in CONTROLS:
            v = rho([c[k] for c in subset], target)
            abs_controls[k].append(0.0 if v is None else abs(v))
        for amp in amplitudes:
            selected = [c for c in subset if not c['targets'][str(amp)]['base_hit']]
            labels = [not c['targets'][str(amp)]['hit'] for c in selected]
            label = f'{cls}|{amp:g}'
            counts[label] = {'miss': sum(labels), 'hit': len(labels) - sum(labels), 'censored': len(subset) - len(selected)}
            aucs[label] = roc_auc(labels, [c['U'] for c in selected])
            for k in CONTROLS:
                auc_controls[k].append(roc_auc(labels, [c[k] for c in selected]))
    macro_r, macro_a = average(list(correlations.values())), average(list(aucs.values()))
    rc = {k: average(v) for k, v in abs_controls.items()}
    ac = {k: average(v) for k, v in auc_controls.items()}
    return dict(rho_by_class=correlations, rho_macro=macro_r, rho_controls_abs=rc,
                rho_gain=macro_r-max(rc.values()) if macro_r is not None else None,
                auc_by_stratum=aucs, auc_macro=macro_a, auc_controls=ac,
                auc_gain=macro_a-max(ac.values()) if macro_a is not None and all(v is not None for v in ac.values()) else None,
                binary_counts=counts)


def main(args):
    started = time.time()
    root, dest = args.artifacts, args.output
    dest.mkdir(parents=True, exist_ok=True)
    paths = {}
    def load(relative):
        path = root / relative
        if not path.is_file():
            found = list(root.rglob(Path(relative).name))
            if len(found) != 1:
                raise RuntimeError(f'Cannot resolve unique artifact: {relative}; found {len(found)}')
            path = found[0]
        paths[relative] = path
        return read(path)
    p = read(args.protocol)
    manifest = load('manifest.json')
    probes = load('inference/probes.json')
    challenges = load('inference/challenges.json')
    fit = load('fit.json')
    receipt = load('inference/receipt.json')
    published = load('evaluation/summary.json')
    published_cells = load('evaluation/cells.json')
    published_draws = load('evaluation/bootstrap.json')
    published_excluded = load('evaluation/excluded.json')
    classes, amplitudes = p['classes'], p['edit']['challenge_amplitudes']
    g = p['evaluation']['gates']
    checks, comparisons = {}, {}
    def require(name, ok):
        checks[name] = bool(ok)
        if not ok:
            raise AssertionError(name)
    def compare(name, left, right, atol=1e-11):
        errors = []
        max_error = [0.0]
        def walk(a, b, trail):
            if isinstance(a, dict):
                if not isinstance(b, dict) or set(a) != set(b):
                    errors.append(trail + ': keys differ'); return
                for k in a: walk(a[k], b[k], trail + '.' + k)
            elif isinstance(a, (list, tuple)):
                if not isinstance(b, (list, tuple)) or len(a) != len(b):
                    errors.append(trail + ': lengths differ'); return
                for i, (aa, bb) in enumerate(zip(a, b)): walk(aa, bb, f'{trail}[{i}]')
            elif isinstance(a, bool) or a is None or isinstance(a, str):
                if a != b: errors.append(trail + ': value differs')
            else:
                if b is None or not isinstance(b, (int, float)) or not math.isfinite(float(a)) or not math.isfinite(float(b)):
                    errors.append(trail + ': nonfinite/type mismatch'); return
                delta = abs(float(a) - float(b)); max_error[0] = max(max_error[0], delta)
                if delta > atol: errors.append(trail + f': delta={delta}')
        walk(left, right, name)
        comparisons[name] = dict(pass_=not errors, maximum_absolute_error=max_error[0], discrepancies=errors[:20])
        return not errors

    require('protocol_matches_manifest', manifest['protocol_sha256'] == digest(args.protocol))
    require('fit_binds_inference_receipt', fit['inference_sha256'] == digest(paths['inference/receipt.json']))
    require('fit_source_seal_matches_receipt', fit['source_seal'] == receipt['source_seal'])
    require('summary_binds_fit', published['fit_sha256'] == digest(paths['fit.json']))
    require('summary_binds_receipt', published['inference_sha256'] == digest(paths['inference/receipt.json']))
    require('summary_source_seal_matches_receipt', published['source_seal'] == receipt['source_seal'])
    sealed_protocol = [v for k, v in receipt['source_seal'].items() if k.endswith('/protocol.json')]
    require('receipt_seals_current_protocol', sealed_protocol == [digest(args.protocol)])
    checked_files, unavailable_files = [], []
    for rel, expected in receipt['files'].items():
        loc = root / 'inference' / rel
        if not loc.is_file() and 'inference/' + rel in paths: loc = paths['inference/' + rel]
        if loc.is_file():
            require('inference_file_hash:' + rel, digest(loc) == expected); checked_files.append(rel)
        else: unavailable_files.append(rel)
    require('all_raw_row_json_hashes_checked', 'probes.json' in checked_files and 'challenges.json' in checked_files)
    samples = {(s['class_name'], s['image']): s for s in manifest['samples']}
    require('manifest_has_32_unique_sources', len(samples) == len(manifest['samples']) == 32)
    require('manifest_split_counts', all(sum(s['class_name'] == cls and s['role'] == role for s in samples.values()) == 8 for cls in classes for role in ('fit', 'screen')))
    require('record_count', len(probes) == 512 and len(challenges) == 256)
    rows = probes + challenges
    require('unique_row_ids', len({r['id'] for r in rows}) == len(rows))
    signatures = Counter()
    by_anchor = defaultdict(dict)
    for r in rows:
        src = (r['class_name'], r['image'])
        require('source_role:' + r['id'], src in samples and r['role'] == samples[src]['role'])
        key = (r['family'], r['amplitude'])
        signatures[src, r['anchor'], key] += 1
        by_anchor[src + (r['anchor'],)][key] = r
        if r['valid']:
            require('informative_energy:' + r['id'], r['informative'] == (r['energy'] > 1e-6))
            if r['informative']:
                require('response_arithmetic:' + r['id'], math.isfinite(r['response']) and math.isclose(r['response'], r['delta']/r['energy'], abs_tol=1e-12))
            threshold = manifest['thresholds'][r['class_name']]['threshold']
            require('base_hit_arithmetic:' + r['id'], r['base_hit'] == (r['image_margin'] < 0 and r['base_local_coverage'] >= .1))
            require('target_hit_arithmetic:' + r['id'], r['target_hit'] == (r['score'] > threshold and r['edit_local_coverage'] >= .1))
    expected_keys = [(fam, amp) for fam in p['edit']['families'] for amp in p['edit']['amplitudes']] + [('challenge', amp) for amp in amplitudes]
    require('complete_planned_factorial', all(signatures[src, anchor, key] == 1 for src in samples for anchor in range(4) for key in expected_keys) and len(signatures) == 768)
    pools = {}
    for cls in classes:
        for fam in p['edit']['families']:
            for amp in p['edit']['amplitudes']:
                pools[f'{cls}|{fam}|{amp:g}'] = [r['response'] for r in probes if r['role'] == 'fit' and r['class_name'] == cls and r['family'] == fam and r['amplitude'] == amp and r['valid'] and r['informative']]
    compare('fit_pools_from_probe_only', pools, fit['pools'], atol=0)
    cells, excluded = [], []
    for (cls, image, anchor), group in by_anchor.items():
        if samples[cls, image]['role'] != 'screen': continue
        pp = [group[k] for k in expected_keys if k[0] != 'challenge']
        tt = [group['challenge', amp] for amp in amplitudes]
        reason = None
        if not all(r['valid'] and r['informative'] for r in pp + tt): reason = 'geometry_or_zero_energy'
        elif any(not pools[f'{cls}|{r["family"]}|{r["amplitude"]:g}'] for r in pp): reason = 'empty_fit_pool'
        if reason:
            excluded.append(dict(class_name=cls, image=image, anchor=anchor, reason=reason)); continue
        cdf = []
        for r in pp:
            pool = sorted(pools[f'{cls}|{r["family"]}|{r["amplitude"]:g}'])
            # Mean of the left and right ECDF bounds, including tied observations.
            cdf.append(float((np.searchsorted(pool, r['response'], side='left') + np.searchsorted(pool, r['response'], side='right')) / (2 * len(pool))))
        ordered = sorted(cdf); V = .25 * ordered[0] + .75 * ordered[1]
        cells.append(dict(class_name=cls, image=image, anchor=anchor, V=V, U=1-V,
                          target=(tt[0]['response'] + tt[1]['response']) / 2,
                          targets={str(r['amplitude']):dict(hit=r['target_hit'], base_hit=r['base_hit'], response=r['response']) for r in tt},
                          **{k:pp[0][k] for k in CONTROLS}))
    sort_cell = lambda c: (c['class_name'], c['image'], c['anchor'])
    compare('cells', sorted(cells, key=sort_cell), sorted(published_cells, key=sort_cell))
    compare('excluded', sorted(excluded, key=sort_cell), sorted(published_excluded, key=sort_cell))
    point = metrics(cells, classes, amplitudes)
    compare('point_metrics', point, published['point'])
    sources = {cls: sorted(s['image'] for s in samples.values() if s['class_name'] == cls and s['role'] == 'screen') for cls in classes}
    cell_index = {(cls, image): [c for c in cells if c['class_name'] == cls and c['image'] == image] for cls in classes for image in sources[cls]}
    rng = np.random.default_rng(p['evaluation']['bootstrap_seed'])
    draws = {key: [] for key in METRICS}
    for iteration in range(p['evaluation']['bootstrap']):
        draw = []
        for cls in classes:
            # Sources with zero complete anchors remain eligible for resampling.
            for source in rng.choice(sources[cls], size=len(sources[cls]), replace=True):
                draw.extend(cell_index[cls, source])
        values = metrics(draw, classes, amplitudes)
        for key in METRICS:
            if values[key] is not None and math.isfinite(values[key]): draws[key].append(values[key])
    ci = {key: [quantile(values, .025), quantile(values, .975)] if values else None for key, values in draws.items()}
    compare('bootstrap_all_draws', draws, published_draws)
    compare('bootstrap_ci95', ci, published['ci95'])
    counts = {k: len(v) for k, v in pools.items()}
    valid_sources = {cls: sum(len(cell_index[cls, im]) >= 3 for im in sources[cls]) for cls in classes}
    informative_rows = [r for r in challenges if r['role'] == 'screen' and r['valid']]
    informative_fraction = sum(r['informative'] for r in informative_rows) / len(informative_rows) if informative_rows else 0.0
    positive = {}
    for cls in classes:
        values = [r['response'] for r in probes if r['class_name'] == cls and r['role'] == 'screen' and r['valid'] and r['informative']]
        positive[cls] = sum(v > 1e-6 for v in values) / len(values) if values else 0.0
    eng = dict(complete=receipt['forwards'] == p['compute']['max_forwards'],
               wall_budget=receipt['wall_seconds'] <= p['compute']['max_wall_seconds'],
               memory_budget=receipt['peak_allocated_bytes'] <= p['compute']['max_allocated_bytes'],
               cumulative_budget=receipt['cumulative_forwards'] <= 934,
               parity=all((r['feature_max_abs'] is None or r['feature_max_abs'] <= g['parity_feature_max_abs']) and r['distance_max_abs'] <= g['parity_distance_max_abs'] and r['full_grid_distance_max_abs'] <= g['parity_distance_max_abs'] and r['keep_equal'] for r in receipt['parity']) and sum(r['feature_max_abs'] is not None for r in receipt['parity']) == 2,
               sham=all(r['sham_map_max_abs'] <= g['sham_max_abs'] and r['sham_score_abs'] <= g['sham_max_abs'] for r in receipt['sham']))
    require('parity_and_sham_receipt_cardinality', len(receipt['parity']) == 4 and len(receipt['sham']) == 32)
    require('cumulative_forwards_accounting', receipt['cumulative_forwards'] == receipt['forwards'] + 34)
    support = dict(fit_observations=all(v >= g['min_valid_fit_anchors_per_class'] for v in counts.values()),
                   valid_sources=all(v >= g['min_valid_screen_sources_per_class'] for v in valid_sources.values()),
                   valid_anchors=len(cells) >= g['min_valid_screen_anchors_total'],
                   informative_challenges=informative_fraction >= g['min_informative_challenge_fraction'],
                   binary_each_stratum=all(v['hit'] >= g['min_binary_each_outcome_each_class_strength'] and v['miss'] >= g['min_binary_each_outcome_each_class_strength'] for v in point['binary_counts'].values()),
                   candidate_nonconstant=point['rho_macro'] is not None and point['auc_macro'] is not None,
                   bootstrap_defined=all(len(v) >= .9 * p['evaluation']['bootstrap'] for v in draws.values()))
    ge = lambda x, threshold: x is not None and x >= threshold
    points = dict(positive_probe=all(v >= g['min_positive_probe_fraction'] for v in positive.values()),
                  rho_macro=ge(point['rho_macro'], g['rho_macro_min']),
                  rho_each_class=all(v is not None and v > 0 for v in point['rho_by_class'].values()),
                  rho_gain=ge(point['rho_gain'], g['rho_vs_best_abs_control_min']),
                  auc_macro=ge(point['auc_macro'], g['auc_macro_min']),
                  auc_gain=ge(point['auc_gain'], g['auc_vs_best_control_min']))
    intervals = dict(rho_lower=ci['rho_macro'] is not None and ci['rho_macro'][0] > 0,
                     auc_lower=ci['auc_macro'] is not None and ci['auc_macro'][0] > g['auc_ci_lower_gt'],
                     auc_gain_lower=ci['auc_gain'] is not None and ci['auc_gain'][0] > 0)
    gates = [('INVALID_STOP', eng), ('INCONCLUSIVE_STOP', support), ('NO_GO_STOP', points), ('INCONCLUSIVE_STOP', intervals)]
    decision = next((label for label, group in gates if not all(group.values())), 'STAGE_A_GO_FOR_STAGE_B_ONLY')
    summary = dict(status=decision, engineering=eng, support=support, point_gates=points, interval_gates=intervals,
                   valid_sources=valid_sources, complete_anchors=len(cells), fit_counts=counts,
                   informative_challenge_fraction=informative_fraction, positive_probe_fraction=positive,
                   bootstrap_valid={k: len(v) for k, v in draws.items()}, stage_b_allowed=decision == 'STAGE_A_GO_FOR_STAGE_B_ONLY')
    for key, value in summary.items(): compare('summary_' + key, value, published[key])
    result = dict(audit_status='PASS' if all(c['pass_'] for c in comparisons.values()) and all(checks.values()) else 'FAIL',
                  audit_script_sha256=digest(Path(__file__)), producer_imports=False, gpu_used=False, real_test_or_gt_read=False,
                  artifact_root=str(root), protocol_sha256=digest(args.protocol),
                  inputs={name: dict(path=str(path), sha256=digest(path)) for name, path in paths.items()},
                  integrity_checks_passed=len(checks), integrity_failures=[k for k, v in checks.items() if not v],
                  inference_hash_files_checked=checked_files, inference_files_not_locally_available=unavailable_files,
                  comparisons=comparisons, independently_recomputed=summary, point=point, ci95=ci,
                  limitations=['Recomputes JSON observation statistics, not GPU features/maps or source-pixel measurements.',
                               'Integrity of unavailable remote arrays is not re-hashed locally.',
                               'Cumulative 934-forward engineering recovery is reviewed as disclosed; it is not the initial 900-forward budget.'],
                  elapsed_seconds=time.time()-started)
    (dest/'independent_receipt.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (dest/'independent_cells.json').write_text(json.dumps(cells, indent=2, allow_nan=False)+'\n')
    (dest/'independent_bootstrap.json').write_text(json.dumps(draws, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'audit_status':result['audit_status'], 'decision':decision, 'point':point, 'ci95':ci, 'receipt':str(dest/'independent_receipt.json')}, indent=2))
    return 0 if result['audit_status'] == 'PASS' else 1


def self_test():
    assert np.array_equal(ranks([3, 1, 1, 2]), [4, 1.5, 1.5, 3])
    assert rho([1, 2, 3], [3, 2, 1]) == -1
    assert rho([1, 1, 1], [1, 2, 3]) is None
    assert roc_auc([0, 1], [1, 1]) == .5
    assert roc_auc([0, 1, 0, 1], [0, 1, 1, 2]) == .875
    assert quantile([0, 1, 2, 3], .25) == .75
    print('INDEPENDENT_CPU_SELF_TEST_PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--artifacts', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not args.artifacts or not args.protocol: parser.error('--artifacts and --protocol are required')
        sys.exit(main(args))
