#!/usr/bin/env python3
"""Independent scalar audit. Reads only; JSON receipt to stdout.

No imports from producer/evaluator. No model forward or pixel-map recomputation.
Run after results.json exists; optionally pin protocol SHA from local frozen copy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

COUNTS = {}
MAX_ERROR = 0.0

def require(value, message):
    if not value:
        raise AssertionError(message)

def load(path):
    with Path(path).open() as handle:
        return json.load(handle)

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def count(kind):
    COUNTS[kind] = COUNTS.get(kind, 0) + 1

def equal(actual, expected, name, tolerance=1e-10):
    global MAX_ERROR
    require(isinstance(actual, (int, float)) and isinstance(expected, (int, float)), name + ': nonnumeric')
    require(math.isfinite(actual) and math.isfinite(expected), name + ': nonfinite')
    error = abs(actual - expected)
    MAX_ERROR = max(MAX_ERROR, error)
    require(error <= tolerance, f'{name}: {actual!r} != {expected!r}, abs error {error}')
    count('scalar_comparisons')

def verify_hash(path, expected):
    require(sha(path) == expected, 'HASH_MISMATCH: ' + str(path))
    count('file_hashes')

def metrics(labels, scores, threshold):
    require(len(labels) == len(scores) and len(scores) > 0, 'shape/empty')
    require(all(label in (0, 1, False, True) for label in labels), 'nonbinary label')
    require(all(math.isfinite(v) for v in scores) and math.isfinite(threshold), 'nonfinite score/threshold')
    positives = [s for y, s in zip(labels, scores) if y]
    negatives = [s for y, s in zip(labels, scores) if not y]
    require(positives and negatives, 'both labels needed')
    # Pairwise Mann-Whitney probability, with half credit for exact ties.
    twice_wins = sum(2 if p > n else 1 if p == n else 0 for p in positives for n in negatives)
    auc = twice_wins / (2 * len(positives) * len(negatives))
    # Independent AP by explicit threshold groups, including all tie members.
    ap = 0.0
    for cutoff in sorted(set(positives), reverse=True):
        positive_at_cutoff = sum(p == cutoff for p in positives)
        retrieved = sum(s >= cutoff for s in scores)
        true_retrieved = sum(p >= cutoff for p in positives)
        ap += positive_at_cutoff / len(positives) * true_retrieved / retrieved
    tp = sum(p > threshold for p in positives)
    fp = sum(n > threshold for n in negatives)
    return {'auroc': auc, 'ap': ap, 'TP': tp, 'FP': fp,
            'TN': len(negatives) - fp, 'FN': len(positives) - tp,
            'recall': tp / len(positives), 'fpr': fp / len(negatives), 'threshold': threshold}

def transitions(labels, scores, threshold, reference, reference_threshold):
    out = dict(new_fp=0, removed_fp=0, gained_tp=0, lost_tp=0)
    for y, s, r in zip(labels, scores, reference):
        before, after = r > reference_threshold, s > threshold
        if before == after:
            continue
        if y:
            out['gained_tp' if after else 'lost_tp'] += 1
        else:
            out['new_fp' if after else 'removed_fp'] += 1
    return out

def self_test():
    r = metrics([0, 1], [0.0, 1.0], .5)
    for key, value in {'auroc': 1., 'ap': 1., 'TP': 1, 'FP': 0}.items():
        equal(r[key], value, 'selftest perfect ' + key)
    r = metrics([0, 1], [1., 0.], .5)
    equal(r['auroc'], 0., 'selftest reverse AUC')
    equal(r['ap'], .5, 'selftest reverse AP')
    r = metrics([0, 1, 1, 0], [2., 2., 2., 2.], 2.)
    equal(r['auroc'], .5, 'selftest tied AUC')
    equal(r['ap'], .5, 'selftest tied AP')
    equal(r['TP'], 0, 'selftest strict greater TP')
    equal(r['FP'], 0, 'selftest strict greater FP')
    r = transitions([0, 0, 1, 1], [1, 0, 1, 0], .5, [0, 1, 0, 1], .5)
    require(r == dict(new_fp=1, removed_fp=1, gained_tp=1, lost_tp=1), 'selftest transitions')
    return {'auc_pairwise': True, 'ap_ties': True, 'strict_threshold': True, 'transitions': True}

def main(args):
    start = time.monotonic()
    tests = self_test()
    if args.self_test:
        return {'status': 'SELF_TEST_PASS', 'checks': tests}
    require(args.root is not None, '--root is required')
    root, source = Path(args.root).resolve(), Path(args.source).resolve()
    protocol = load(root / 'protocol.json')
    phash = sha(root / 'protocol.json')
    if args.expected_protocol_sha256:
        require(phash == args.expected_protocol_sha256, 'external protocol pin mismatch')
    classes = protocol['classes']; seeds = protocol['seeds']; conditions = protocol['conditions']
    candidates = protocol['arms']; names = ['Whole', 'HiFusion', 'LoFusion'] + candidates
    require(classes == ['capsules', 'chewinggum', 'candle'], 'class scope changed')
    require(seeds == [17, 29, 43] and conditions == ['clean', 'shift_12_m8'], 'seed/condition scope changed')
    require(candidates == ['ContextHaloUniform', 'ContextHaloWeighted'], 'candidate scope changed')
    seal = load(root / 'score_seal.json'); result = load(root / 'results.json')
    require(seal['status'] == 'SEALED' and seal['protocol_sha256'] == phash, 'score seal protocol')
    equal(seal['effective_forward_images'], 8412, 'retained effective forward count', 0)
    require(seal['forward_images'] is None and seal['actual_forward_images_exact'] is None, 'interrupted total must remain unknown')
    equal(seal['actual_forward_images_lower_bound'], 9787, 'actual compute lower bound', 0)
    verify_hash(root / 'gpu_seal.json', seal['gpu_seal_sha256'])
    verify_hash(root / 'migration_protocol.json', seal['migration_protocol_sha256'])
    verify_hash(root / 'capsules_partial_seal.json', seal['capsules_partial_seal_sha256'])
    migration = load(root / 'migration_protocol.json')
    require(migration['original_protocol_sha256'] == phash, 'migration original protocol')
    for name, h in migration['code_hashes'].items(): verify_hash(root / name, h)
    partial = load(root / 'capsules_partial_seal.json')
    require(partial['status'] == 'CLASS_COMPLETE_NOT_FULL_EXPERIMENT_SEAL', 'partial status')
    require(partial['source_protocol_sha256'] == phash, 'partial original protocol')
    equal(partial['effective_forward_images'],2714,'capsules effective forwards',0)
    gpu = load(root / 'gpu_seal.json')
    require(gpu['migration_protocol_sha256'] == sha(root / 'migration_protocol.json'), 'gpu migration binding')
    verify_hash(root / 'cross_machine_parity.json',gpu['cross_machine_parity_sha256'])
    cross = load(root / 'cross_machine_parity.json')
    require(cross['status'] == 'PASS' and cross['shift_keep_exact'] is True, 'cross machine parity')
    equal(cross['forward_images'],397,'cross machine parity forwards',0)
    require(all(x['grid_max_error'] <= 2e-4 for x in cross['checks']), 'grid parity limit')
    equal(gpu['forward_images'],6095,'kg actual forwards',0)
    equal(gpu['candidate_remaining_forward_images'],5698,'kg effective forwards',0)
    equal(gpu['cross_machine_parity_forward_images'],397,'kg parity forwards',0)
    for name, h in gpu['files'].items(): verify_hash(root / name, h)
    for name, h in load(root / 'capsules_partial_seal.json')['files'].items(): verify_hash(root / 'capsules' / name, h)
    equal(protocol['expected_forward_images'], 8412, 'protocol forward count', 0)
    equal(seal['training_updates'], 0, 'training count', 0)
    require(seal['test_GT_read'] is False, 'producer GT declaration')
    require(result['score_seal_sha256'] == sha(root / 'score_seal.json'), 'result score seal binding')
    preflight = load(root / 'preflight.json')
    require(preflight['status'] == 'PASS' and preflight['protocol_sha256'] == phash, 'preflight binding')
    for name, expected in protocol['code_hashes'].items():
        verify_hash(root / name, expected)
    for name, expected in protocol['source_hashes'].items():
        verify_hash(source / name, expected)
    for name, expected in protocol['evaluation_hashes'].items():
        verify_hash(source / name, expected)
    for name, expected in seal['files'].items():
        require(not Path(name).is_absolute() and '..' not in Path(name).parts, 'bad seal relative path')
        verify_hash(root / name, expected)
    manifest = load(source / 'assets/manifest.json')
    gt = load(source / 'evaluation/index.json')
    labels = {(r['class_name'], r['image'], r['condition']): r['label'] for r in gt}
    require(len(labels) == len(gt), 'duplicate GT identity')
    reported = {(r['class'], r['seed'], r['condition']): r for r in result['cells']}
    expected_keys = {(c, s, t) for c in classes for s in seeds for t in conditions}
    require(len(result['cells']) == 18 and set(reported) == expected_keys, 'cell coverage')
    independent = {}
    threshold_checks = []
    unique_test = set()
    for cls in classes:
        data = load(root / cls / 'index.json'); rows = data['rows']; selected = data['source_indices']
        new = load(root / cls / 'scores.json'); spec = manifest['classes'][cls]
        require(len(rows) == len(selected) == len(set(selected)), cls + ' index length/duplicates')
        require(all(r['class_name'] == cls and r['condition'] in conditions for r in rows), cls + ' row scope')
        identities = [(r['image'], r['condition']) for r in rows]
        require(len(identities) == len(set(identities)), cls + ' duplicate row identity')
        fit = [j for j,r in enumerate(rows) if r['group'] == 'normal_fit']
        cal = [j for j,r in enumerate(rows) if r['group'] == 'normal_threshold']
        require(len(fit) == len(cal) == 50, cls + ' normal group size')
        require({rows[j]['image'] for j in fit} == set(spec['normal_fit']), cls + ' fit IDs')
        require({rows[j]['image'] for j in cal} == set(spec['normal_threshold']), cls + ' calibration IDs')
        require(all(rows[j]['condition'] == 'clean' for j in fit + cal), cls + ' normal conditions')
        for cond in conditions:
            ids = [r['image'] for r in rows if r['group'] == 'test' and r['condition'] == cond]
            require(len(ids) == len(spec['test']) and set(ids) == set(spec['test']), cls + ' test IDs ' + cond)
            unique_test.update((cls, im) for im in ids)
        for seed in seeds:
            group = f'{cls}_s{seed}'; d = source / 'groups' / group
            verify_hash(d / 'score_receipt.json', protocol['group_receipts'][group])
            receipt = load(d / 'score_receipt.json')
            for name in ['index.json', 'parameters.json', 'scores.json']:
                verify_hash(d / name, receipt['artifacts'][name])
            old = load(d / 'scores.json'); oldindex = load(d / 'index.json'); params = load(d / 'parameters.json')
            require(len(old) == len(oldindex), group + ' old score/index length')
            for j, k in enumerate(selected):
                for field in ['class_name', 'image', 'group', 'condition']:
                    require(old[k][field] == oldindex[k][field] == rows[j][field], group + ' mapped identity ' + field)
            scores = {a: new[str(seed)][a]['scores'] for a in candidates}
            thresholds = {a: new[str(seed)][a]['threshold'] for a in candidates}
            for arm, key in [('Whole', 'W_same_readout'), ('HiFusion', 'HiFusion'), ('LoFusion', 'LoFusion')]:
                scores[arm] = [old[k]['scores'][key] for k in selected]
                thresholds[arm] = params['arms'][key]['threshold']
            for arm in names:
                require(len(scores[arm]) == len(rows), group + ' score length ' + arm)
                require(all(math.isfinite(x) for x in scores[arm]), group + ' nonfinite ' + arm)
                rank49 = sorted(scores[arm][j] for j in cal)[48]
                equal(thresholds[arm], rank49, group + ' rank49 ' + arm)
                threshold_checks.append([cls, seed, arm])
            for cond in conditions:
                key = cls, seed, cond
                inds = [j for j,r in enumerate(rows) if r['group'] == 'test' and r['condition'] == cond]
                y = [labels[(cls, rows[j]['image'], cond)] for j in inds]
                independent[key] = {}
                for arm in names:
                    vals = [scores[arm][j] for j in inds]
                    m = metrics(y, vals, thresholds[arm])
                    tr = transitions(y, vals, thresholds[arm], [scores['HiFusion'][j] for j in inds], thresholds['HiFusion'])
                    observed = reported[key]['arms'][arm]
                    for metric, value in m.items():
                        equal(observed['image'][metric], value, f'{key} {arm} {metric}')
                    for metric, value in tr.items():
                        equal(observed['transitions_vs_HiFusion'][metric], value, f'{key} {arm} transition {metric}', 0)
                    # Paired conservation identities, independently checked.
                    ref = metrics(y, [scores['HiFusion'][j] for j in inds], thresholds['HiFusion'])
                    equal(m['FP'] - ref['FP'], tr['new_fp'] - tr['removed_fp'], f'{key} {arm} FP conservation', 0)
                    equal(m['TP'] - ref['TP'], tr['gained_tp'] - tr['lost_tp'], f'{key} {arm} TP conservation', 0)
                    independent[key][arm] = {'image': m, 'transitions': tr}
                    count('confusion_tables'); count('paired_transition_tables'); count('pairwise_auc'); count('threshold_group_ap')
    means = {}
    for cond in conditions:
        keys = [key for key in expected_keys if key[2] == cond]
        require(len(keys) == 9, 'macro cells')
        means[cond] = {}
        for arm in names:
            image = {m: math.fsum(independent[k][arm]['image'][m] for k in keys) / 9 for m in ['auroc', 'ap', 'fpr', 'recall']}
            tr = {m: sum(independent[k][arm]['transitions'][m] for k in keys) for m in ['new_fp', 'removed_fp', 'gained_tp', 'lost_tp']}
            for m, value in image.items():
                equal(result['summary'][cond][arm]['image'][m], value, f'summary {cond} {arm} {m}')
            for m, value in tr.items():
                equal(result['summary'][cond][arm]['transitions'][m], value, f'summary transitions {cond} {arm} {m}', 0)
            for mode in ['independent', 'image_gated']:
                for metric in ['pixel_ap', 'aupro_005']:
                    value = math.fsum(reported[k]['arms'][arm]['pixels'][mode][metric] for k in keys) / 9
                    equal(result['summary'][cond][arm]['pixels'][mode][metric], value, f'pixel aggregation only {cond} {arm} {mode} {metric}')
                    count('pixel_summary_arithmetic_only')
            means[cond][arm] = {'image': image, 'transitions': tr}
    return {'status': 'PASS', 'audit_kind': 'independent_scalar_and_identity_audit',
            'claim_boundary': 'No encoder, feature matching, map construction, mask decoding, pixel ranking or histogram recomputation. Pixel summary arithmetic only; not independent model reproduction or human review.',
            'self_tests': tests, 'checks': COUNTS, 'max_scalar_absolute_error': MAX_ERROR,
            'classes': classes, 'seeds': seeds, 'conditions': conditions, 'cells': 18,
            'unique_test_images': len(unique_test), 'thresholds_checked': len(threshold_checks),
            'effective_forward_images': seal['effective_forward_images'], 'actual_forward_images_exact': None, 'actual_forward_images_lower_bound':seal['actual_forward_images_lower_bound'], 'summary': means,
            'protocol_sha256': phash, 'score_seal_sha256': sha(root / 'score_seal.json'),
            'results_sha256': sha(root / 'results.json'), 'audit_script_sha256': sha(__file__),
            'elapsed_seconds': time.monotonic() - start}

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root')
    parser.add_argument('--source', default='/mnt/data/kaigeliang/p3_native_crop6_v1_20261023')
    parser.add_argument('--expected-protocol-sha256')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    try:
        receipt = main(args)
    except Exception as error:
        print(json.dumps({'status':'FAIL', 'error': repr(error), 'checks_completed': COUNTS}, indent=2), file=sys.stderr)
        raise
    print(json.dumps(receipt, indent=2, allow_nan=False))
