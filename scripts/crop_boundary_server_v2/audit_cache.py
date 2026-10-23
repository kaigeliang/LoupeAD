#!/usr/bin/env python3
"""CPU evidence audit of authenticated new caches and available frozen originals.

Never starts models, edits existing artifacts, changes parity gates, or declares
full-map equivalence from equal scalar scores. Historical files are compared
only after their complete SHA256 matches the original frozen receipt.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ENTRY = ROOT / 'research/outputs/p3_crop_boundary_v1'
EVALUATOR = ROOT / 'scripts/crop_boundary_server_v2/evaluate_b1.py'
CHANNELS = ('W', 'H', 'L')


def require(value, message):
    if not value:
        raise ValueError(message)


def load_adapter():
    spec = importlib.util.spec_from_file_location('_server_v2_cache_authentication', EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def counters():
    return {c: dict(rows=0, pixels=0, max_abs_difference=0., changed_value_pixels=0,
                    changed_float32_bit_patterns=0) for c in CHANNELS}


def accumulate(target, channel, row):
    z = target[channel]
    z['rows'] += 1
    z['pixels'] += row['pixels']
    z['max_abs_difference'] = max(z['max_abs_difference'], row['max_abs_difference'])
    z['changed_value_pixels'] += row['changed_value_pixels']
    z['changed_float32_bit_patterns'] += row['changed_float32_bit_patterns']


def compare_maps(fresh_path, historical_path, index, writer, group_name):
    """Stream one image/channel at a time; no tolerance or pass/fail selection."""
    fresh = np.load(fresh_path, mmap_mode='r', allow_pickle=False)
    historical = np.load(historical_path, mmap_mode='r', allow_pickle=False)
    expected = (len(index), 3, 448, 448)
    require(fresh.shape == historical.shape == expected, 'ORIGINAL_OR_NEW_MAP_SHAPE:' + group_name)
    require(fresh.dtype == historical.dtype == np.float32, 'ORIGINAL_OR_NEW_MAP_DTYPE:' + group_name)
    by_cohort = {'normal': counters(), 'test': counters()}
    by_split_condition = {}
    total = counters()
    for i, item in enumerate(index):
        require(item['group'] in ('normal_fit', 'normal_threshold', 'test'), 'UNEXPECTED_SPLIT')
        cohort = 'test' if item['group'] == 'test' else 'normal'
        key = item['group'] + '/' + item['condition']
        by_split_condition.setdefault(key, counters())
        for j, channel in enumerate(CHANNELS):
            a, b = np.asarray(fresh[i, j]), np.asarray(historical[i, j])
            require(np.isfinite(a).all() and np.isfinite(b).all(), 'NONFINITE_MAP:' + group_name)
            row = dict(group_name=group_name, row_index=i, image=item['image'],
                       split=item['group'], condition=item['condition'], channel=channel,
                       pixels=int(a.size), max_abs_difference=float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))),
                       changed_value_pixels=int(np.count_nonzero(a != b)),
                       changed_float32_bit_patterns=int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))))
            writer.writerow(row)
            accumulate(total, channel, row)
            accumulate(by_cohort[cohort], channel, row)
            accumulate(by_split_condition[key], channel, row)
    del fresh, historical
    return dict(status='COMPARED_ONLY_TO_HASH_VERIFIED_ORIGINAL', rows=len(index),
                all=total, normal_and_test=by_cohort, split_condition=by_split_condition,
                interpretation='Descriptive exact value/bit differences only. No new tolerance or H/L equivalence verdict.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-commit', required=True, help='Frozen B1/rebuild adapter commit, e.g. d1b3109')
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--historical-root', type=Path, required=True)
    parser.add_argument('--gt-masks', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='NEW independent audit directory')
    args = parser.parse_args()
    for candidate in (args.out,):
        require(not candidate.exists() and not candidate.is_symlink(), 'OUTPUT_EXISTS_NO_OVERWRITE')
        for protected in (args.run_root, args.historical_root, args.gt_masks.parent, ENTRY,
                          ROOT / 'report', ROOT / 'research/outputs/writing_20261020'):
            require(not candidate.resolve().is_relative_to(protected.resolve()), 'PROTECTED_OUTPUT_PATH')
    relative = str(Path(__file__).resolve().relative_to(ROOT))
    committed = subprocess.check_output(['git', 'show', 'HEAD:' + relative], cwd=ROOT)
    require(committed == Path(__file__).read_bytes(), 'AUDIT_SOURCE_MUST_BE_COMMITTED_BEFORE_RUN')
    args.out.mkdir(parents=True)
    started = time.monotonic()
    adapter = load_adapter()
    receipt = dict(evidence_id='CBS2-CACHE-INDEPENDENT-AUDIT-001', evidence_type='OUR_EXPERIMENT',
                   verification='UNVERIFIED', status='RUNNING', CPU_only=True, model_forward_calls=0,
                   created_utc=datetime.now(timezone.utc).isoformat(), source_sha256=adapter.sha(__file__),
                   source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                   numerical_freeze_commit=args.freeze_commit, run_root=str(args.run_root.resolve()),
                   historical_root=str(args.historical_root.resolve()), python=platform.python_version(), numpy=np.__version__,
                   interpretation='Authenticate all new inputs/proofs, then compare only complete hash-verified original maps; differing file hashes are not evidence that an interrupted cache was used.',
                   changed_thresholds=False, new_H_L_tolerance=None)
    adapter.dump(args.out / 'receipt.json', receipt)
    try:
        plan, _ = adapter.source_check(args.freeze_commit)
        authenticated = adapter.authenticate(args.run_root)
        mask_sha = adapter.hash_check(args.gt_masks, plan['gt_masks_sha256'])
        adapter.dump(args.out / 'new_cache_authentication.json', authenticated)
        original_seal = adapter.read(adapter.OLD / 'evaluationinput_seal.json')
        require(mask_sha == original_seal['artifacts']['evaluation/masks.npz'], 'GT_NOT_ORIGINAL_SEALED_MASKS')
        result = adapter.read(args.run_root / 'rebuild_receipt.json')
        groups = []
        fields = ('group_name', 'row_index', 'image', 'split', 'condition', 'channel', 'pixels',
                  'max_abs_difference', 'changed_value_pixels', 'changed_float32_bit_patterns')
        detail_path = args.out / 'per_image_map_differences.csv'
        with detail_path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for name in sorted(adapter.GROUPS):
                fresh_group = args.run_root / 'groups' / name
                original_receipt = adapter.read(adapter.OLD / 'groups' / name / 'score_receipt.json')
                fresh_receipt = adapter.read(fresh_group / 'score_receipt.json')
                expected = original_receipt['artifacts']['rawmaps.npy']
                current = fresh_receipt['artifacts']['rawmaps.npy']
                comparison = dict(group_name=name, new_rawmap_sha256=current, expected_original_rawmap_sha256=expected,
                                  new_rawmap_bytes_equal_original=current == expected,
                                  new_vs_original_artifact_hash_equal={n: fresh_receipt['artifacts'][n] == original_receipt['artifacts'][n]
                                                                      for n in sorted(adapter.ARTIFACTS)},
                                  new_score_parity=authenticated['group_checks'][name],
                                  original_receipt_sha256=adapter.sha(adapter.OLD / 'groups' / name / 'score_receipt.json'))
                historical_path = args.historical_root / 'groups' / name / 'rawmaps.npy'
                comparison['historical_rawmap_path'] = str(historical_path.resolve())
                if not historical_path.is_file():
                    comparison.update(historical_status='MISSING_NOT_COMPARED', numerical_comparison=None)
                else:
                    observed = adapter.sha(historical_path)
                    comparison['historical_observed_sha256'] = observed
                    comparison['historical_bytes'] = historical_path.stat().st_size
                    if observed != expected:
                        comparison.update(historical_status='HASH_MISMATCH_NOT_COMPARED', numerical_comparison=None,
                                          historical_limitation='Unverified or interrupted file; not treated as a complete original or input to numerical comparison.')
                    else:
                        comparison['historical_status'] = 'VERIFIED_COMPLETE_ORIGINAL'
                        comparison['numerical_comparison'] = compare_maps(
                            fresh_group / 'rawmaps.npy', historical_path, adapter.read(fresh_group / 'index.json'), writer, name)
                        # Preserve evidence if a concurrent process changed a historical file during the pass.
                        require(adapter.sha(historical_path) == expected, 'HISTORICAL_CHANGED_DURING_READ:' + name)
                        require(adapter.sha(fresh_group / 'rawmaps.npy') == current, 'NEW_MAP_CHANGED_DURING_READ:' + name)
                groups.append(comparison)
                print(json.dumps(dict(group=name, new_rawmap_bytes_equal_original=current == expected,
                                      historical_status=comparison['historical_status'])), flush=True)
        # The final seal itself must remain the one authenticated at the start.
        require(adapter.sha(args.run_root / 'rebuild_receipt.json') == authenticated['artifact_sha256']['rebuild_receipt.json'],
                'NEW_ROOT_SEAL_CHANGED_DURING_AUDIT')
        receipt.update(status='COMPLETE_AUTHENTICATED_CACHE_EVIDENCE_AUDIT', verification='VERIFIED',
                       gt_masks_sha256=mask_sha, new_cache_authentication_sha256=adapter.sha(args.out / 'new_cache_authentication.json'),
                       groups=groups, records=sum(x['new_score_parity']['records'] for x in groups),
                       verified_historical_map_groups=sum(x['historical_status'] == 'VERIFIED_COMPLETE_ORIGINAL' for x in groups),
                       unavailable_historical_map_groups=[x['group_name'] for x in groups if x['historical_status'] != 'VERIFIED_COMPLETE_ORIGINAL'],
                       all_new_inputs_and_score_proofs_authenticated=True,
                       map_equivalence='No full H/L numerical equivalence or historical byte continuity inferred for missing/unverified originals.',
                       performance_metrics='NOT_RUN; this audit neither replaces nor relaxes B1 full-map metric/count gates.')
    except Exception as error:
        receipt.update(status='BLOCKED_AUTHENTICATION_OR_COMPARISON_FAILURE', verification='BLOCKED', error=repr(error))
        raise
    finally:
        receipt.update(elapsed_seconds=time.monotonic() - started, completed_utc=datetime.now(timezone.utc).isoformat(),
                       outputs={p.name: adapter.sha(p) for p in args.out.iterdir() if p.is_file() and p.name != 'receipt.json'})
        adapter.dump(args.out / 'receipt.json', receipt)


if __name__ == '__main__':
    main()
