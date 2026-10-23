"""CPU-only, read-only source export for a separate region-readout experiment.

Default mode exports clean AD native grids, never labels or masks. --masks is
an explicit, separate evaluation-stage action requiring a frozen score receipt.
No imports from experiment runners: these may initialize Torch or write logs.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import platform
import time

import numpy as np

MANIFEST = 'research/outputs/course_p1p2/manifest.json'
SPLIT = 'research/outputs/p3_design_20261022/normal_split_design.json'
AF = 'research/outputs/course_p3_af_v1'
SEEDS = (17, 29, 43)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_sources(args):
    root = args.root.resolve()
    source_hashes = {MANIFEST: sha(root / MANIFEST), SPLIT: sha(root / SPLIT)}
    check(source_hashes[MANIFEST] == args.manifest_sha256, 'MANIFEST_HASH_MISMATCH')
    check(source_hashes[SPLIT] == args.split_sha256, 'SPLIT_HASH_MISMATCH')
    manifest, split = read(root / MANIFEST), read(root / SPLIT)
    check(split['source_manifest_sha256'] == source_hashes[MANIFEST], 'SPLIT_SOURCE_MISMATCH')
    check(len(manifest['classes']) == 6, 'EXPECTED_SIX_CLASSES')
    for cls, spec in manifest['classes'].items():
        groups = split['classes'][cls]
        fit, threshold, test = (groups['normal_fit'], groups['normal_threshold'], spec['test'])
        check(len(fit) == len(threshold) == 50, 'EXPECTED_50_50_NORMALS')
        check(not set(fit) & set(threshold), 'NORMAL_SPLIT_OVERLAP')
        check(set(fit + threshold) == set(spec['calibration']), 'NORMAL_SPLIT_INCOMPLETE')
        check(not set(fit + threshold) & set(test), 'NORMAL_TEST_OVERLAP')
        for seed in SEEDS:
            check(not set(spec['references'][str(seed)]['4']) & set(fit + threshold + test),
                  'REFERENCE_OVERLAP')
    return root, manifest, split, source_hashes


def export_grids(root, manifest, split, source_hashes, output):
    inventory_path = root / AF / 'raw_inventory.json.gz'
    artifact_path = root / AF / 'artifact_manifest.json'
    source_hashes[str(inventory_path.relative_to(root))] = sha(inventory_path)
    source_hashes[str(artifact_path.relative_to(root))] = sha(artifact_path)
    check(sha(inventory_path) == read(artifact_path)['sha256']['raw_inventory.json.gz'],
          'FROZEN_INVENTORY_HASH_MISMATCH')
    with gzip.open(inventory_path, 'rt') as handle:
        inventory = json.load(handle)
    grids, index = [], []
    source_bytes = 0
    largest_score_difference = 0.0
    for cls, spec in manifest['classes'].items():
        groups = split['classes'][cls]
        for seed in SEEDS:
            for role, images in [('normal_fit', groups['normal_fit']),
                                 ('normal_threshold', groups['normal_threshold']),
                                 ('test', spec['test'])]:
                for image in images:
                    name = digest((image + '|clean').encode())[:20]
                    rel = f'runs/course_p3_af_v1/raw/{seed}/{cls}/{name}.npz'
                    path = root / rel
                    payload, metadata_bytes = path.read_bytes(), path.with_suffix('.json').read_bytes()
                    metadata = json.loads(metadata_bytes)
                    original_role = 'test' if role == 'test' else 'calibration'
                    expected = dict(image=image, class_name=cls, seed=seed,
                                    condition='clean', role=original_role)
                    check(all(metadata.get(k) == v for k, v in expected.items()),
                          f'METADATA_IDENTITY_MISMATCH {rel}')
                    actual_hash = digest(payload)
                    check(actual_hash == metadata['sha256'] == inventory[rel],
                          f'FROZEN_GRID_HASH_MISMATCH {rel}')
                    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
                        grid = archive['AD'].copy()
                    check(grid.shape == (32, 32) and grid.dtype == np.float32,
                          f'UNEXPECTED_GRID {rel}')
                    check(np.isfinite(grid).all(), f'NONFINITE_GRID {rel}')
                    k = max(1, int(.01 * grid.size))
                    recomputed = float(np.sort(grid.ravel().astype(np.float64))[-k:].mean())
                    original = float(metadata['scores']['AD'])
                    difference = abs(recomputed - original)
                    check(difference <= 2e-7, f'NATIVE_SCORE_MISMATCH {rel}')
                    largest_score_difference = max(largest_score_difference, difference)
                    index.append(dict(bundle_row=len(grids), image=image, class_name=cls,
                                      seed=seed, condition='clean', role=role, group=role,
                                      original_role=original_role, source=rel,
                                      source_sha256=actual_hash,
                                      metadata_sha256=digest(metadata_bytes),
                                      native_top1_score=original, metadata_score=original,
                                      recomputed_native_top1_score=recomputed))
                    grids.append(grid)
                    source_bytes += len(payload) + len(metadata_bytes)
        print(f'exported {cls}: {len(grids)} cumulative grids', flush=True)
    check(len(grids) == 4680, 'EXPECTED_4680_GRIDS')
    np.savez_compressed(output / 'bundle.npz', grids=np.stack(grids))
    write(output / 'index.json', index)
    return dict(records=len(index), shape=[len(grids), 32, 32], dtype='float32',
                source_bytes_read=source_bytes, frozen_inventory_entries_checked=len(index),
                metadata_hashes_recorded=len(index), labels_exported=False,
                gt_masks_read=0, native_score_max_abs_difference=largest_score_difference,
                payloads=['bundle.npz', 'index.json'])


def export_masks(root, manifest, source_hashes, output, frozen_scores_receipt):
    # Kept separate so score generation can complete before any mask is decoded.
    from PIL import Image
    check(frozen_scores_receipt is not None and frozen_scores_receipt.is_file(),
          '--masks requires --frozen-scores-receipt pointing to the sealed score receipt')
    materialization = root / 'data/visa_course/materialization.json'
    material = read(materialization)
    known = {entry['path']: entry['sha256'] for entry in material['files']}
    source_hashes['data/visa_course/materialization.json'] = sha(materialization)
    rows = sorted((sample for sample in manifest['samples'] if sample['role'] == 'test'),
                  key=lambda sample: (sample['class_name'], sample['image']))
    check(len(rows) == 960 and len({r['image'] for r in rows}) == 960, 'EXPECTED_960_TEST_IMAGES')
    masks, index = [], []
    for sample in rows:
        path = root / 'data/visa_course/raw' / sample['mask'] if sample['mask'] else None
        if path:
            payload = path.read_bytes()
            actual_hash = digest(payload)
            check(actual_hash == known[sample['mask']], f'MASK_SOURCE_HASH_MISMATCH {path}')
            with Image.open(io.BytesIO(payload)) as im:
                original_hw = [im.height, im.width]
                mask = np.asarray(im.convert('L').resize((448, 448), Image.Resampling.NEAREST)) > 0
        else:
            actual_hash, original_hw = None, None
            mask = np.zeros((448, 448), dtype=bool)
        index.append(dict(bundle_row=len(masks), image=sample['image'],
                          class_name=sample['class_name'], mask=sample['mask'],
                          source_sha256=actual_hash, original_hw=original_hw,
                          label=sample['label']))
        masks.append(mask.astype(np.uint8))
    np.savez_compressed(output / 'masks.npz', masks=np.stack(masks))
    write(output / 'mask_index.json', index)
    return dict(records=len(index), shape=[len(masks), 448, 448], dtype='uint8',
                labels_exported=True, gt_masks_read=sum(r['mask'] is not None for r in rows),
                geometry='PIL Image.Resampling.NEAREST; matches scripts/course/evaluate.py',
                frozen_scores_receipt_sha256=sha(frozen_scores_receipt),
                payloads=['masks.npz', 'mask_index.json'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--split-sha256', required=True)
    parser.add_argument('--masks', action='store_true')
    parser.add_argument('--frozen-scores-receipt', type=Path)
    args = parser.parse_args()
    start = time.monotonic()
    root, manifest, split, source_hashes = load_sources(args)
    check(not args.output.exists(), 'OUTPUT_ALREADY_EXISTS; never overwrite an export')
    if args.masks:
        check(args.frozen_scores_receipt is not None and args.frozen_scores_receipt.is_file(),
              '--masks requires an existing --frozen-scores-receipt')
    args.output.mkdir(parents=True)
    if args.masks:
        info = export_masks(root, manifest, source_hashes, args.output, args.frozen_scores_receipt)
    else:
        info = export_grids(root, manifest, split, source_hashes, args.output)
    payloads = info.pop('payloads')
    receipt = dict(status='VERIFIED_EXPORT', mode='masks' if args.masks else 'clean_native_grids',
                   source_root=str(root), source_sha256=source_hashes,
                   script_sha256=sha(__file__), output_sha256={name: sha(args.output / name) for name in payloads},
                   output_bytes={name: (args.output / name).stat().st_size for name in payloads},
                   elapsed_seconds=time.monotonic() - start, gpu_used=False, model_forward=0,
                   numpy_version=np.__version__, platform=platform.platform(),
                   finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **info)
    write(args.output / 'receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
