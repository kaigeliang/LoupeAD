"""CPU-only label-free audit of raw-distance error propagated through normal IQR.

Does not modify frozen source, scores, maps, normal parameters, or thresholds.
The raw tolerance is the producer's existing2e-5 guard, not fitted to P errors.
"""
import os
import argparse
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

RAW_EPS = 2e-5
SEEDS = (17, 29, 43)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(value, message):
    if not value:
        raise ValueError(message)


def fit(x):
    q1, med, q3 = np.quantile(x, [.25, .5, .75], axis=0)
    return med, q3 - q1


def top(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    k = max(1, len(x) // 100)
    return float(np.partition(x, len(x) - k)[-k:].mean())


def propagated(old, new, fit_indices, eps):
    m, s = fit(old[fit_indices]); mn, sn = fit(new[fit_indices])
    require(np.all(s > 2 * eps) and np.all(sn > 0), 'IQR too small for positive propagated denominator')
    require(np.all(np.abs(mn - m) <= eps) and np.all(np.abs(sn - s) <= 2 * eps), 'Quantile propagation exceeded raw budget')
    z = (old - m) / s; zn = (new - mn) / sn
    observed = np.abs(zn - z)
    # Exact numerator/denominator perturbation inequality; per-record raw delta.
    tight = (np.abs(new - old) + np.abs(mn - m)) / sn + np.abs(old - m) * np.abs(sn - s) / (s * sn)
    # Prior2e-5 raw budget with quantile Lipschitz bounds, using only old scale.
    conservative = 2 * eps / (s - 2 * eps) + 2 * eps * np.abs(old - m) / (s * (s - 2 * eps))
    roundoff = 64 * np.finfo(np.float64).eps * np.maximum(1, np.maximum(np.abs(z), np.abs(zn)))
    require(np.all(observed <= tight + roundoff), 'Exact standardized propagation failed')
    require(np.all(observed <= conservative + roundoff), 'Raw-budget propagation failed')
    return dict(old_median=m, old_iqr=s, new_median=mn, new_iqr=sn, old_z=z, new_z=zn,
                observed=observed, tight=tight + roundoff, conservative=conservative + roundoff)


def audit(root, cls, seed):
    started = time.monotonic(); cv2.setNumThreads(1)
    group = root / 'groups' / f'{cls}_s{seed}'
    receipt = read(group / 'score_receipt.json')
    require(receipt['status'] == 'SCORES_SEALED', 'Group scores must already be sealed')
    hashes = {}
    for name in ('rawmaps.npy', 'native_top.npy', 'index.json', 'scores.json', 'parameters.json'):
        hashes[name] = sha(group / name)
        require(hashes[name] == receipt['artifacts'][name], 'Frozen group artifact hash mismatch:' + name)
    protocol = read(root / 'protocol.json')
    require(receipt['protocol_sha256'] == sha(root / 'protocol.json'), 'Group receipt protocol mismatch')
    basepath = root / 'assets/clean_baseline' / f'{cls}.npz'
    require(sha(basepath) == protocol['input_files'][str(basepath.relative_to(root))], 'Frozen clean baseline hash mismatch')
    with np.load(basepath, allow_pickle=False) as base:
        images = base['images'].tolist(); stored_seeds = base['seeds'].tolist()
        require(stored_seeds == list(SEEDS), 'Seed axis differs')
        si = SEEDS.index(seed)
        old = np.column_stack([base['historical_ad'][si], base['historical_map_max'][si]])
        old_export = base['historical_ad_p'][si].copy()
        cached = np.asarray([[top(g), float(gaussian_filter(cv2.resize(g, (448, 448), interpolation=cv2.INTER_LINEAR), 4).max())] for g in base['nativeAD'][si]], dtype=np.float64)
    index = read(group / 'index.json'); scores = read(group / 'scores.json'); params = read(group / 'parameters.json')
    local = {r['image']: i for i, r in enumerate(index) if r['condition'] == 'clean'}
    require(set(local) == set(images), 'Clean image cohort differs')
    selected = np.asarray([local[im] for im in images], dtype=int)
    fi = np.asarray([j for j, i in enumerate(selected) if index[i]['group'] == 'normal_fit'], dtype=int)
    ti = np.asarray([j for j, i in enumerate(selected) if index[i]['group'] == 'normal_threshold'], dtype=int)
    require(np.array_equal(fi, np.arange(50)) and np.array_equal(ti, np.arange(50, 100)), 'Calibration order or budget differs')
    maps = np.load(group / 'rawmaps.npy', mmap_mode='r', allow_pickle=False)
    native = np.load(group / 'native_top.npy', allow_pickle=False)
    new = np.asarray([[float(native[i]), float(maps[i, 0].max())] for i in selected], dtype=np.float64)
    del maps
    new_export = np.asarray([scores[i]['scores']['AD_P'] for i in selected], dtype=np.float64)
    raw_error = np.abs(new - cached)
    require(np.all(raw_error < RAW_EPS), 'New scalar exceeds original raw2e-5 guard')
    legacy_scalar_anchor = np.max(np.abs(cached - old), axis=0)
    eps = RAW_EPS + legacy_scalar_anchor
    require(np.all(np.abs(new - old) <= eps), 'Raw+legacy scalar error budget exceeded')
    proof = propagated(old, new, fi, eps)
    reconstructed_old = proof['old_z'].max(axis=1); reconstructed_new = proof['new_z'].max(axis=1)
    old_anchor = np.abs(reconstructed_old - old_export)
    new_anchor = np.abs(reconstructed_new - new_export)
    # Legacy export roundoff is disclosed; a large unidentified score-definition
    # mismatch must not be rationalized by the new raw-distance tolerance.
    require(float(old_anchor.max()) < 2e-5, 'Legacy P reconstruction is not a small numerical anchor error')
    require(float(new_anchor.max()) < 1e-10, 'New P export does not reproduce its actual scalar inputs')
    bound = proof['conservative'].max(axis=1) + old_anchor + new_anchor
    tight = proof['tight'].max(axis=1) + old_anchor + new_anchor
    score_error = np.abs(new_export - old_export)
    require(np.all(score_error <= tight) and np.all(score_error <= bound), 'Exported P error exceeds propagated bound')
    old_tau = float(np.sort(old_export[ti])[48]); new_tau = float(params['arms']['AD_P']['threshold'])
    require(new_tau == float(np.sort(new_export[ti])[48]), 'New threshold differs from frozen rank49 rule')
    threshold_bound = float(bound[ti].max())
    require(abs(new_tau - old_tau) <= threshold_bound, 'Threshold exceeds rank-order Lipschitz error bound')
    decisions_differ = np.flatnonzero((new_export > new_tau) != (old_export > old_tau))
    require(len(decisions_differ) == 0, 'Clean strict-threshold decisions changed')
    worst = int(np.argmax(score_error))
    return {'status': 'PASS_PROPAGATED_NUMERICAL_PARITY', 'created_unix': time.time(), 'class_name': cls, 'seed': seed,
            'rows': len(images), 'raw_scalar_order': ['native_top10_mean', 'rendered_W_max'],
            'existing_raw_tolerance': RAW_EPS, 'new_vs_cached_scalar_max_error': raw_error.max(axis=0).tolist(),
            'cached_vs_legacy_scalar_anchor_max_error': legacy_scalar_anchor.tolist(), 'raw_budget_including_legacy_anchor': eps.tolist(),
            'old_median': proof['old_median'].tolist(), 'new_median': proof['new_median'].tolist(), 'old_iqr': proof['old_iqr'].tolist(), 'new_iqr': proof['new_iqr'].tolist(),
            'legacy_P_reconstruction_max_error': float(old_anchor.max()), 'new_P_reconstruction_max_error': float(new_anchor.max()),
            'P_max_error': float(score_error.max()), 'P_max_tight_bound': float(tight.max()), 'P_max_original_raw_budget_bound': float(bound.max()),
            'worst_record': {'image': images[worst], 'old_P': float(old_export[worst]), 'new_P': float(new_export[worst]), 'actual_error': float(score_error[worst]), 'tight_bound': float(tight[worst]), 'raw_budget_bound': float(bound[worst])},
            'thresholds': {'old': old_tau, 'new': new_tau, 'absolute_error': abs(new_tau - old_tau), 'raw_budget_bound': threshold_bound},
            'decision_mismatches': len(decisions_differ), 'all_record_bounds_pass': True,
            'formula': '|z_new-z_old| <= (|x_new-x_old|+|m_new-m_old|)/s_new + |x_old-m_old|*|s_new-s_old|/(s_old*s_new); median<=epsilon and IQR<=2epsilon; max of two z is1-Lipschitz; rank49 is1-Lipschitz.',
            'raw_budget_formula': '2epsilon/(s_old-2epsilon) + 2epsilon*abs(x_old-m_old)/(s_old*(s_old-2epsilon)), plus exact exported-P reconstruction anchors',
            'limitations': 'Numerical parity audit, not a performance metric. Scalar rawguard complements producer already-passed full native-grid guard. No scientific parameters or scores changed.',
            'input_hashes': {'score_receipt.json': sha(group / 'score_receipt.json'), 'protocol.json': sha(root / 'protocol.json'), 'clean_baseline.npz': sha(basepath), **hashes},
            'script_sha256': sha(__file__), 'CPU_only': True, 'GT_read': False, 'metric_results_read': False, 'score_or_protocol_mutation': False, 'elapsed_seconds': time.monotonic() - started}


def clean_adp_parity(seed, index, directory, base, loc):
    """Drop-in numerical-check adapter; original scores/thresholds stay intact."""
    directory = Path(directory)
    cls = index[0]['class_name']
    require(all(r['class_name'] == cls and int(r['seed']) == seed for r in index), 'Adapter group identity mismatch')
    require(list(base['images']) == list(loc), 'Adapter baseline image order mismatch')
    proof = audit(directory.parent.parent, cls, seed)
    require(proof['rows'] == sum(r['condition'] == 'clean' for r in index), 'Adapter clean row count mismatch')
    return dict(seed=seed, rows=proof['rows'], score_max_error=proof['P_max_error'],
                threshold_error=proof['thresholds']['absolute_error'], decision_mismatches=proof['decision_mismatches'],
                numerical_rule='original_raw_tolerance_propagated_through_normal_IQR', propagated_audit=proof)


def pilot_parity(cls, seed, index, raw, directory):
    """Pilot parity: only AD_P uses propagated tolerance; every other guard stays.

    The pilot AD_P exports must be exactly the same legacy exports audited above,
    so this cannot substitute a different reference score definition.
    """
    if cls not in ('capsules', 'cashew') or seed != 17:
        return None
    directory = Path(directory); root = directory.parent.parent
    protocol = read(root / 'protocol.json'); pilot = Path(protocol['pilot_root'])
    anchor = protocol['pilot_anchor']; require(sha(pilot / 'score_receipt.json') == anchor['receipt_sha256'], 'Pilot receipt differs from anchor')
    for name in ('rawmaps.npy', 'index.json', 'parameters.json', 'scores.json', 'protocol.json'):
        require(sha(pilot / name) == anchor['artifacts'][name], 'Pilot artifact differs from anchor: ' + name)
    proof = audit(root, cls, seed)
    oldindex = read(pilot / 'index.json'); oldscore = read(pilot / 'scores.json'); oldparams = read(pilot / 'parameters.json')[cls]
    oldmaps = np.load(pilot / 'rawmaps.npy', mmap_mode='r', allow_pickle=False)
    scores = read(directory / 'scores.json'); params = read(directory / 'parameters.json')
    oldloc = {r['image']: i for i, r in enumerate(oldindex) if r['class_name'] == cls}
    with np.load(root / 'assets/clean_baseline' / f'{cls}.npz', allow_pickle=False) as base:
        baseline = dict(zip(base['images'].tolist(), base['historical_ad_p'][SEEDS.index(seed)].tolist()))
    map_errors, other_score_errors, adp_errors = [], [], []
    mismatches = 0
    for i, row in enumerate(index):
        if row['condition'] != 'clean':
            continue
        j = oldloc[row['image']]
        require(oldscore[j]['scores']['AD_P'] == baseline[row['image']], 'Pilot AD_P is not the same audited legacy score')
        map_errors.append(float(np.max(np.abs(raw[i] - oldmaps[j]))))
        for arm, value in scores[i]['scores'].items():
            previous = oldscore[j]['scores'][arm]
            (adp_errors if arm == 'AD_P' else other_score_errors).append(abs(value - previous))
            mismatches += int((value > params['arms'][arm]['threshold']) != (previous > oldparams['arms'][arm]['threshold']))
    require(max(map_errors) < 2e-5, 'Pilot raw map parity failed')
    require(max(other_score_errors) < 2e-4, 'Non-AD_P pilot P parity failed; unchanged tolerance')
    require(mismatches == 0, 'Pilot strict-threshold decisions changed')
    return dict(class_name=cls, seed=seed, rows=len(map_errors), map_max_error=max(map_errors),
                P_max_error=max(max(other_score_errors), max(adp_errors)), non_ADP_P_max_error=max(other_score_errors),
                ADP_P_max_error=max(adp_errors), decision_mismatches=mismatches,
                pilot_score_receipt_sha256=anchor['receipt_sha256'], ADP_propagated_audit=proof,
                unchanged_guards='maps<2e-5, allnonADP_P<2e-4, allarms strictdecisions identical')


if __name__ == '__main__':
    # CLI audit is CPU-only. Importing this module into a GPU worker must never
    # change its selected GPU or threading environment.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--class-name', required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Do not overwrite audit evidence')
    result = audit(args.root, args.class_name, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2))
