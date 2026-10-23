#!/usr/bin/env python3
"""CPU-only B1 full-map adapter for authenticated server-v2 reproduction.

The frozen B1 numerical evaluator is reused unchanged. Rebuilt bytes receive new
identities; all six groups and all 737 input assets must qualify before the
capsules-only five-arm analysis. Any missing proof or stricter B1 pixel/count
parity failure is BLOCKED, with no tolerance relaxation or original overwrite.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import types

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'research/outputs/p3_crop_boundary_v1'
OLD = ENTRY / 'evidence/crop6_v1'
PROTOCOL = ENTRY / 'member_b/server_v2/b1_full_protocol.json'
REBUILD_PROTOCOL = ENTRY / 'member_b/server_v2/rebuild_protocol.json'
OLD_EVALUATOR = ROOT / 'scripts/crop_boundary_b/evaluate_b1.py'
GROUPS = {f'{c}_s{s}' for c in ('capsules', 'chewinggum') for s in (17, 29, 43)}
ARTIFACTS = {'rawmaps.npy', 'native_top.npy', 'index.json', 'parameters.json', 'scores.json'}
ARMS = {'AD_P', 'W_same_readout', 'HiCrop', 'LoCrop', 'HiFusion', 'LoFusion'}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def safe_file(root, name):
    p = Path(name)
    require(not p.is_absolute() and '..' not in p.parts, 'UNSAFE_ARTIFACT_PATH:' + name)
    result = root / p
    require(result.is_file(), 'MISSING_ARTIFACT:' + str(result))
    return result


def hash_check(path, expected):
    require(Path(path).is_file(), 'MISSING_ARTIFACT:' + str(path))
    actual = sha(path)
    require(actual == expected, 'HASH_MISMATCH:' + str(path))
    return actual


def source_check(freeze_commit):
    protocol = read(PROTOCOL)
    # Freeze the adapter and rebuild source together; runtime documentation-only
    # commits may follow, but numerical source/protocol bytes must be unchanged.
    names = [PROTOCOL, REBUILD_PROTOCOL, Path(__file__), ROOT / 'scripts/crop_boundary_server_v2/rebuild_cache.py']
    for path in names:
        previous = subprocess.check_output(['git', 'show', f'{freeze_commit}:{path.relative_to(ROOT)}'], cwd=ROOT)
        require(previous == path.read_bytes(), 'SOURCE_CHANGED_AFTER_FREEZE:' + str(path))
    subprocess.run(['git', 'merge-base', '--is-ancestor', freeze_commit, 'HEAD'], cwd=ROOT, check=True)
    for name, digest in protocol['input_sha256'].items():
        hash_check(ROOT / name, digest)
    spec = importlib.util.spec_from_file_location('_server_v2_frozen_b1', OLD_EVALUATOR)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.checked_protocol(freeze_commit)
    return protocol, legacy


def normal_gate(receipt, protocol_sha, adapter_sha):
    require(receipt['status'] == 'PASS' and receipt['test_forward_calls'] == 0, 'NORMAL_GATE_NOT_PRETEST_PASS')
    require(receipt['protocol_sha256'] == protocol_sha and receipt['adapter_sha256'] == adapter_sha, 'NORMAL_GATE_IDENTITY')
    features = receipt['feature_checks']
    require(len(features) == 4 and len({r['image'] for r in features}) == 4, 'NORMAL_FEATURE_COHORT')
    require(all(0 <= r['feature_max_error'] < 2e-5 and r['mask_disagreement'] == 0 for r in features), 'NORMAL_FEATURE_OR_KEEP_PARITY')
    require(0 <= receipt['clean_native_max_error'] < 2e-5, 'NORMAL_NATIVE_PARITY')
    parities = receipt['parities']
    require(len(parities) == 6 and {f"{r['class_name']}_s{r['seed']}" for r in parities} == GROUPS, 'NORMAL_SIX_GROUPS')
    for p in parities:
        require(p['normal_rows'] == 100 and 0 <= p['score_max_error'] < 2e-4 and
                0 <= p['threshold_max_error'] < 2e-4 and p['decision_mismatches'] == 0, 'NORMAL_SCORE_OR_THRESHOLD_PARITY')


def compare_group(new_index, new_scores, new_params, old_index, old_scores, old_params):
    require(new_index == old_index, 'GROUP_INDEX_NOT_ORIGINAL_IDENTITY')
    require(len(new_index) == len(new_scores) == len(old_scores), 'SCORE_MATRIX_LENGTH')
    errors, tau_errors, mismatches = [], [], 0
    for arm in ARMS:
        require(all(math.isfinite(p['arms'][arm]['threshold']) for p in (new_params,old_params)), 'NONFINITE_THRESHOLD')
        tau_errors.append(abs(new_params['arms'][arm]['threshold'] - old_params['arms'][arm]['threshold']))
    for idx, new, old in zip(new_index, new_scores, old_scores):
        require(set(new['scores']) == set(old['scores']) == ARMS, 'SIX_ARM_SCORE_MATRIX')
        require(all(new[k] == old[k] == v for k, v in idx.items()), 'SCORE_IDENTITY_OR_ORDER')
        require(new['index'] == old['index'], 'SCORE_ROW_INDEX')
        for arm in ARMS:
            require(math.isfinite(new['scores'][arm]) and math.isfinite(old['scores'][arm]), 'NONFINITE_SCORE')
            errors.append(abs(new['scores'][arm] - old['scores'][arm]))
            mismatches += ((new['scores'][arm] > new_params['arms'][arm]['threshold']) !=
                           (old['scores'][arm] > old_params['arms'][arm]['threshold']))
    require(max(errors) < 2e-4 and max(tau_errors) < 2e-4 and mismatches == 0, 'FINAL_SCORE_THRESHOLD_DECISION_PARITY')
    return dict(records=len(new_scores), score_max_error=max(errors), threshold_max_error=max(tau_errors), decision_mismatches=mismatches)


def authenticate(run_root):
    run_root = run_root.resolve()
    require(not (run_root / 'failure.json').exists(), 'REBUILD_HAS_FAILURE_RECEIPT')
    rp = read(REBUILD_PROTOCOL)
    protocol_sha, adapter_sha = sha(REBUILD_PROTOCOL), sha(ROOT / 'scripts/crop_boundary_server_v2/rebuild_cache.py')
    require(rp['adapter_sha256'] == adapter_sha, 'REBUILD_SOURCE_PIN')
    for name, digest in rp['pinned_files'].items():
        hash_check(ROOT / name, digest)
    hash_check(run_root / 'protocol.json', protocol_sha)
    result = read(run_root / 'rebuild_receipt.json')
    require(result['status'] == 'CACHES_SEALED_NOT_NEW_METHOD_EVALUATION', 'REBUILD_NOT_SEALED')
    require(result['records'] == 4320 and set(result['groups']) == GROUPS, 'REBUILD_MATRIX_INCOMPLETE')
    require(result['protocol_sha256'] == protocol_sha and result['adapter_sha256'] == adapter_sha, 'REBUILD_ROOT_IDENTITY')
    require(result['training_updates'] == 0, 'UNEXPECTED_TRAINING')
    require(len(rp['input_files']) == 737, 'INPUT_IDENTITY_COUNT')
    checked = {}
    for name, digest in rp['input_files'].items():
        checked[name] = hash_check(safe_file(run_root, name), digest)
    preflight = read(run_root / 'preflight.json')
    require(preflight['status'] == 'READY_FOR_NORMAL_PARITY_NOT_EVALUATED' and
            preflight['required_files'] == preflight['verified_files'] == 737 and
            not preflight['missing_files'] and not preflight['invalid_files'] and not preflight['blockers'], 'PREFLIGHT_NOT_737_PASS')
    hash_check(run_root / 'normal_parity_receipt.json', result['normal_parity_sha256'])
    normal = read(run_root / 'normal_parity_receipt.json')
    normal_gate(normal, protocol_sha, adapter_sha)
    matrix = {}
    for name in sorted(GROUPS):
        group = run_root / 'groups' / name
        hash_check(group / 'score_receipt.json', result['groups'][name])
        seal = read(group / 'score_receipt.json')
        require(seal['status'] == 'SCORES_SEALED' and set(seal['artifacts']) == ARTIFACTS, 'GROUP_NOT_SEALED:' + name)
        require(seal['protocol_sha256'] == protocol_sha, 'GROUP_PROTOCOL:' + name)
        require(seal['source_sha256'] == {**rp['pinned_files'], 'adapter': adapter_sha}, 'GROUP_SOURCE:' + name)
        for artifact, digest in seal['artifacts'].items():
            checked[f'groups/{name}/{artifact}'] = hash_check(safe_file(group, artifact), digest)
        prior = OLD / 'groups' / name
        matrix[name] = compare_group(*(read(group / n) for n in ('index.json','scores.json','parameters.json')),
                                     *(read(prior / n) for n in ('index.json','scores.json','parameters.json')))
        require(seal['records'] == matrix[name]['records'] == (740 if name.startswith('capsules') else 700), 'GROUP_RECORDS')
    require(sum(x['records'] for x in matrix.values()) == 4320, 'FINAL_4320_MATRIX')
    numerical = OLD / 'numerical_parity_audit.py'
    require(result['numerical_audit_sha256'] == sha(numerical), 'RAW_PROPAGATION_SOURCE')
    proofs = result['clean_adp_audits']
    require(len(proofs) == 6 and {f"{r['class_name']}_s{r['seed']}" for r in proofs} == GROUPS, 'SIX_RAW_PROPAGATION_PROOFS')
    for item in proofs:
        path = safe_file(run_root, item['path'])
        hash_check(path, item['sha256'])
        proof = read(path)['propagated_audit']
        name = f"{item['class_name']}_s{item['seed']}"
        require(proof['status'] == 'PASS_PROPAGATED_NUMERICAL_PARITY' and proof['all_record_bounds_pass'] is True and
                proof['decision_mismatches'] == 0 and proof['existing_raw_tolerance'] == 2e-5 and
                proof['script_sha256'] == sha(numerical), 'RAW_PROPAGATION_NOT_PASS:' + name)
        require(proof['class_name'] == item['class_name'] and proof['seed'] == item['seed'] and
                proof['rows'] == (260 if item['class_name'] == 'capsules' else 250), 'RAW_PROPAGATION_IDENTITY')
        require(proof['GT_read'] is False and proof['score_or_protocol_mutation'] is False, 'RAW_PROPAGATION_SCOPE')
        inputs = proof['input_hashes']
        require(inputs['score_receipt.json'] == result['groups'][name] and inputs['protocol.json'] == protocol_sha and
                inputs['clean_baseline.npz'] == checked[f"assets/clean_baseline/{item['class_name']}.npz"], 'RAW_PROPAGATION_INPUTS')
        require(all(inputs[a] == checked[f'groups/{name}/{a}'] for a in ARTIFACTS), 'RAW_PROPAGATION_GROUP_HASHES')
        checked[item['path']] = item['sha256']
    checked.update({'rebuild_receipt.json':sha(run_root/'rebuild_receipt.json'),
                    'normal_parity_receipt.json':result['normal_parity_sha256'],
                    'preflight.json':sha(run_root/'preflight.json'), 'protocol.json':protocol_sha})
    return dict(status='PASS_COMPLETE_737_6GROUP_4320_IDENTITY_PARITY', group_checks=matrix, artifact_sha256=checked,
                old_rawmap_byte_parity='NOT_CLAIMED', H_L_full_map_numerical_equivalence='NOT_ESTABLISHED_BY_SCALAR_PARITY',
                meaning='Authenticated new reproduction. B1 full evaluation additionally requires its unchanged stricter score/pixel/count checks.')


class InputRoots:
    """Route two precise read-only namespaces without copying or writing maps."""
    def __init__(self, run_root, gt_path):
        self.run_root, self.gt_path = Path(run_root), Path(gt_path)

    def __truediv__(self, name):
        if name == 'evaluation/masks.npz':
            return self.gt_path
        require(name in {f'groups/capsules_s{s}/rawmaps.npy' for s in (17,29,43)}, 'UNEXPECTED_PIXEL_INPUT_PATH')
        return self.run_root / name


def recording_metrics(metrics):
    """Retain BOTH histogram estimates while delegating every calculation."""
    recorded = []
    class Histogram:
        def __init__(self, lower, upper, bins):
            self.inner = metrics.PixelHistogram(lower, upper, bins)
            self.bins, self.lower, self.upper = bins, lower, upper

        def add(self, *args, **kwargs):
            return self.inner.add(*args, **kwargs)

        def result(self):
            result = self.inner.result()
            recorded.append(dict(bins=self.bins, lower=self.lower, upper=self.upper, metrics=dict(result)))
            return result
    wrapped = types.SimpleNamespace(**vars(metrics))
    wrapped.PixelHistogram = Histogram
    return wrapped, recorded


def join_histograms(sensitivities, recorded):
    require(len(recorded) == 2 * len(sensitivities), 'HISTOGRAM_ESTIMATE_COUNT')
    result = []
    for i, cell in enumerate(sensitivities):
        lo, hi = recorded[2*i:2*i+2]
        require(lo['bins'] == 65536 and hi['bins'] == 131072, 'HISTOGRAM_ESTIMATE_ORDER')
        result.append(dict(**cell, estimates=[lo,hi]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-commit', required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--gt-masks', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--details-out', type=Path, required=True)
    args = parser.parse_args()
    for path in (args.out, args.details_out):
        require(not path.exists(), 'OUTPUT_EXISTS_NO_OVERWRITE:' + str(path))
        for protected in (ENTRY, args.run_root, ROOT/'report', ROOT/'research/outputs/writing_20261020'):
            require(not path.resolve().is_relative_to(protected.resolve()), 'PROTECTED_OUTPUT_PATH')
    require(not args.out.resolve().is_relative_to(args.details_out.resolve()) and
            not args.details_out.resolve().is_relative_to(args.out.resolve()), 'OUTPUT_PATHS_MUST_BE_DISJOINT')
    args.out.mkdir(parents=True)
    args.details_out.mkdir(parents=True)
    start = time.monotonic()
    try:
        protocol, legacy = source_check(args.freeze_commit)
        auth = authenticate(args.run_root)
        dump(args.out/'input_authentication.json', auth)
        mask_sha = hash_check(args.gt_masks, protocol['gt_masks_sha256'])
        # No relaxation: the old core enforces score<1e-5, pixel tau<1e-6,
        # unchanged strict decisions and EXACT prior per-image GT/TP counts.
        groups, gt, boundary = legacy.load_compact()
        metrics = legacy.kernel()
        predictions, images, localization, changes = legacy.compact_results(groups, gt, boundary, metrics)
        wrapped, recorded = recording_metrics(metrics)
        pixels, details, sensitivities = legacy.full_pixel_results(InputRoots(args.run_root, args.gt_masks), groups, predictions, wrapped)
        require(len(pixels) == len(sensitivities) == 120, 'FULL_FIVE_ARM_TWO_VIEW_MATRIX')
        sensitivities = join_histograms(sensitivities, recorded)
        localization = [dict(class_name='capsules', seed=p['seed'], condition=p['condition'], arm=p['arm'], view=p['view'],
                             verification='VERIFIED', scope='Authenticated rebuilt maps; complete five-arm counts',
                             **legacy.summarize_counts([r for r in details if all(r[k] == p[k] for k in ('seed','condition','arm','view'))]))
                        for p in pixels]
        accepted = legacy.gates(images, localization, pixels, predictions)
        for name, rows in [('image_metrics', images), ('localization_counts', localization), ('paired_decision_changes', changes),
                           ('case_062',[r for r in predictions if r['image'] == legacy.SENTINEL]), ('pixel_metrics',pixels)]:
            legacy.csv_write(args.out/(name+'.csv'), rows)
        for name, rows in [('predictions', predictions),('pixel_per_image',details)]:
            legacy.csv_write(args.details_out/(name+'.csv'),rows)
        dump(args.out/'acceptance.json',accepted)
        dump(args.out/'histogram_sensitivity.json',sensitivities)
        qualified = all(x['passed'] for x in sensitivities)
        dump(args.out/'receipt.json',dict(evidence_id='CBS2-B1-FULL-001',type='OUR_EXPERIMENT',
             verification='VERIFIED' if qualified else 'BLOCKED',
             status='COMPLETE_REBUILT_MAP_DEVELOPMENT_ANALYSIS' if qualified else 'HISTOGRAM_SENSITIVITY_FAILED',
             acceptance=accepted['status'], original_NO_GO_preserved=True, CPU_only=True, training_updates=0,
             freeze_commit=args.freeze_commit, source_sha256=sha(__file__),protocol_sha256=sha(PROTOCOL),
             rebuild_receipt_sha256=sha(args.run_root/'rebuild_receipt.json'), gt_masks_sha256=mask_sha,
             source_input_sha256=protocol['input_sha256'], cells=len(pixels), seconds=time.monotonic()-start,
             limitations=protocol['limitations'],
             external_artifacts={p.name:dict(path=str(p),sha256=sha(p)) for p in args.details_out.iterdir()},
             outputs={p.name:sha(p) for p in args.out.iterdir()}))
        print(json.dumps(dict(status='COMPLETE' if qualified else 'BLOCKED',acceptance=accepted['status'],out=str(args.out))))
    except Exception as error:
        dump(args.out/'failure_receipt.json',dict(evidence_id='CBS2-B1-FULL-001',type='OUR_EXPERIMENT',verification='BLOCKED',
             status='FAIL_CLOSED_NO_RETUNING',error=repr(error),seconds=time.monotonic()-start,source_sha256=sha(__file__),
             original_NO_GO_preserved=True,full_pixel_verification='NOT_QUALIFIED',CPU_only=True))
        raise


if __name__ == '__main__':
    main()
