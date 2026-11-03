#!/usr/bin/env python3
"""Frozen-cache Delta-Memory pilot. No encoder, RGB or GT reader is imported.

Reuses the sealed BNM cohort and unit features. Baseline predictions are copied
exactly; new full-bank distances are streamed in FP32 with TF32 disabled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback

for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np

ARMS = ['official', 'independent_mean', 'delta_only', 'delta_mean', 'shuffled_delta_mean']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')


def child(root, relative):
    target = (Path(root) / relative).resolve()
    if not target.is_relative_to(Path(root).resolve()):
        raise ValueError('Path escaped source root: ' + relative)
    return target


def transform(protocol):
    q = protocol['q_transform']
    perm, sign = np.asarray(q['perm'], dtype=np.int64), np.asarray(q['sign'], dtype=np.float32)
    body = json.dumps({'perm': q['perm'], 'sign': q['sign']}, sort_keys=True, separators=(',', ':'))
    assert hashlib.sha256(body.encode()).hexdigest() == q['sha256']
    assert sorted(perm.tolist()) == list(range(384)) and set(sign.tolist()) <= {-1, 1}
    rng = np.random.default_rng(q['seed'])
    assert np.array_equal(perm, rng.permutation(384))
    assert np.array_equal(sign, rng.choice([-1, 1], size=384))
    return perm, sign


def top1(grid):
    x = np.asarray(grid, dtype=np.float64).reshape(-1)
    k = int(len(x) * .01)
    return float(x.max() if k == 0 else np.sort(x)[-k:].mean())


def exhaustive(query, bank, torch, qchunk=256, bchunk=8192):
    """Non-unit squared L2 / 8. First index wins exact FP32 ties."""
    values, indices = [], []
    bn = (bank * bank).sum(1)
    for start in range(0, len(query), qchunk):
        q = query[start:start + qchunk]
        qn = (q * q).sum(1, keepdim=True)
        best = torch.full((len(q),), float('inf'), device=q.device)
        arg = torch.zeros(len(q), dtype=torch.int64, device=q.device)
        for off in range(0, len(bank), bchunk):
            b = bank[off:off + bchunk]
            d = ((qn + bn[None, off:off + bchunk] - 2 * q @ b.T) / 8).clamp_min(0)
            v, j = d.min(1)
            update = v < best
            arg[update] = off + j[update]
            best = torch.minimum(best, v)
        values.append(best.cpu().numpy())
        indices.append(arg.cpu().numpy())
    return np.concatenate(values), np.concatenate(indices)


def unit_pair(z):
    deep, mid = z['deep'], z['mid']
    assert deep.dtype == mid.dtype == np.float32 and deep.shape == mid.shape
    assert deep.ndim == 2 and deep.shape[1] == 384
    for x in (deep, mid):
        assert np.isfinite(x).all() and np.max(np.abs(np.linalg.norm(x, axis=1) - 1)) < 2e-5
    return deep, mid


def verify_parent(p):
    source = Path(p['source_run'])
    for name, expected in p['parent_hashes'].items():
        assert sha(child(source, name)) == expected, name
    seal = read(source / 'prediction_seal.json')
    for key, rel in [('protocol_sha256', 'protocol.json'), ('cohort_sha256', 'cohort.json'),
                     ('manifest_sha256', 'predictions/manifest.json'),
                     ('feature_manifest_sha256', 'feature_manifest.json'),
                     ('bank_manifest_sha256', 'bank_manifest.json'), ('parity_sha256', 'parity.json')]:
        assert seal[key] == p['parent_hashes'][rel]
    assert seal['gt_masks_decoded'] == 0
    parent = read(source / 'protocol.json')
    for key in ('classes', 'seeds', 'shots', 'layers_one_based', 'data_root'):
        assert p[key] == parent[key], key
    cohort = read(source / 'cohort.json')
    samples = {r['id']: r for r in cohort['samples']}
    assert len(samples) == 168
    features = read(source / 'feature_manifest.json')
    banks = read(source / 'bank_manifest.json')
    rows = read(source / 'predictions/manifest.json')
    assert len(features) == 360 and len(banks) == 6 and len(rows) == 504
    feature_lookup = {r['file']: r for r in features}
    assert len(feature_lookup) == 360
    checked = 0
    for manifest, prefix in ((features, ''), (banks, ''), (rows, 'predictions/')):
        for row in manifest:
            assert sha(child(source, prefix + row['file'])) == row['sha256'], row['file']
            checked += 1
    keys = set()
    for row in rows:
        key = (row['id'], row['seed'])
        assert key not in keys and row['seed'] in p['seeds']
        keys.add(key)
        for field in ('id', 'image', 'class_name', 'role', 'label', 'mask', 'mask_sha256'):
            assert row[field] == samples[row['id']][field], (row['id'], field)
        assert feature_lookup[row['feature_file']]['reason'] == row['image']
    for cls in p['classes']:
        for seed in p['seeds']:
            group = [r for r in rows if r['class_name'] == cls and r['seed'] == seed]
            assert sum(r['role'] == 'cal' for r in group) == 20
            assert [sum(r['role'] == 'query' and r['label'] == lab for r in group) for lab in (0, 1)] == [32, 32]
            refs = cohort['references'][cls][str(seed)]
            assert len(refs) == 4 and not set(refs).intersection(samples)
            bank = [b for b in banks if b['class_name'] == cls and b['seed'] == seed]
            assert len(bank) == 1
            expected = [(image, angle) for image in refs for angle in range(0, 360, 45)]
            assert [(b['image'], b['angle']) for b in bank[0]['blocks']] == expected
    return source, cohort, rows, banks, checked


def infer(protocol_path, run):
    import torch
    p = read(protocol_path)
    assert p['status'] == 'FROZEN' and p['arms'] == ARMS
    assert p['runner_sha256'] == sha(__file__) and p['forward_cap'] == 0
    assert p['qchunk'] == 256 and p['bchunk'] == 8192
    assert sha(run / 'protocol.json') == sha(protocol_path)
    assert not (run / 'predictions').exists(), 'Do not overwrite an existing execution'
    source, cohort, rows, banks, checked = verify_parent(p)
    perm, sign = transform(p)
    for name in ('cohort.json', 'feature_manifest.json', 'bank_manifest.json'):
        assert not (run / name).exists()
        shutil.copyfile(source / name, run / name)
    save(run / 'input_verification.json', dict(status='PASS', parent_hashes=p['parent_hashes'],
         parent_artifacts_verified=checked, gt_masks_decoded=0, new_encoder_forwards=0,
         cache_paths_relative_to='source_run, not this run'))
    assert torch.cuda.is_available()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.reset_peak_memory_stats()
    pred = run / 'predictions'
    pred.mkdir()
    start = time.monotonic()
    records, parity, costs = [], [], []

    def guard():
        assert time.monotonic() - start < p['gpu_seconds'], 'WALL_BUDGET'
        assert torch.cuda.max_memory_allocated() < p['gpu_bytes'], 'GPU_BUDGET'

    for bank_row in banks:
        cls, seed = bank_row['class_name'], bank_row['seed']
        with np.load(source / bank_row['file']) as bank:
            bd, bm = unit_pair(bank)
            bdelta = torch.from_numpy(bd - bm).cuda()
            bshuffle = torch.from_numpy(bd - bm[:, perm] * sign).cuda()
            assert len(bd) == bank_row['rows']
        group = [r for r in rows if r['class_name'] == cls and r['seed'] == seed]
        for row in group:
            guard()
            with np.load(source / row['feature_file']) as feature:
                qd, qm = unit_pair(feature)
                grid_hw, native_hw = feature['grid_hw'], feature['native_hw']
            with np.load(source / 'predictions' / row['file']) as old:
                keep = old['keep']
                assert keep.dtype == np.bool_ and keep.shape == (len(qd),) and keep.any()
                assert np.array_equal(grid_hw, old['grid_hw']) and np.array_equal(native_hw, old['native_hw'])
                old_grids, old_scores = old['grid_scores'][:2].copy(), old['image_scores'][:2].copy()
            qdelta = torch.from_numpy(qd[keep] - qm[keep]).cuda()
            qshuffle = torch.from_numpy(qd[keep] - qm[keep][:, perm] * sign).cuda()
            torch.cuda.synchronize()
            t0 = time.monotonic()
            distance, index = exhaustive(qdelta, bdelta, torch, p['qchunk'], p['bchunk'])
            shuffled, shuffled_index = exhaustive(qshuffle, bshuffle, torch, p['qchunk'], p['bchunk'])
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t0
            grids = np.zeros((5, len(qd)), dtype=np.float64)
            grids[:2] = old_grids.reshape(2, -1)
            grids[2, keep] = distance
            grids[3, keep] = (grids[0, keep] + distance) / 2
            grids[4, keep] = (grids[0, keep] + shuffled) / 2
            assert np.isfinite(grids).all() and grids.min() >= 0 and grids.max() <= 2
            assert np.all(grids[:, ~keep] == 0)
            scores = np.array([top1(g) for g in grids])
            # The two baseline scores preserve their exact original arithmetic.
            assert np.max(np.abs(scores[:2] - old_scores)) < 1e-14
            scores[:2] = old_scores
            path = pred / row['file']
            np.savez_compressed(path, grid_scores=grids.reshape(5, *grid_hw), image_scores=scores,
                                native_hw=native_hw, grid_hw=grid_hw, keep=keep,
                                delta_index=index, shuffled_delta_index=shuffled_index)
            records.append({**row, 'sha256': sha(path), 'parent_prediction_sha256': row['sha256']})
            parity.append(dict(id=row['id'], seed=seed, official_grid_error=0.0,
                               independent_mean_grid_error=0.0, official_score_error=0.0,
                               independent_mean_score_error=0.0, parent_sha256=row['sha256']))
            costs.append(dict(id=row['id'], seed=seed, class_name=cls, role=row['role'],
                              shared_two_search_seconds=elapsed, kept_tokens=int(keep.sum()),
                              delta_mean_distance=float(distance.mean()),
                              shuffled_mean_distance=float(shuffled.mean())))
            del qdelta, qshuffle
            if len(records) % 28 == 0:
                print(json.dumps(dict(completed=len(records), total=504, seconds=time.monotonic() - start)), flush=True)
        del bdelta, bshuffle
        torch.cuda.empty_cache()
    guard()
    assert len(records) == 504
    save(pred / 'manifest.json', records)
    save(run / 'parity.json', parity)
    save(run / 'costs.json', costs)
    save(run / 'execution.json', dict(status='COMPLETE_PREDICTIONS', forwards=0, training_updates=0,
         gt_masks_decoded=0, records=504, elapsed_seconds=time.monotonic() - start,
         shared_search_seconds=sum(c['shared_two_search_seconds'] for c in costs),
         peak_gpu_bytes=torch.cuda.max_memory_allocated(), gpu_name=torch.cuda.get_device_name(0),
         shared=True, note='Cached-feature, two-search shared runtime; not full method inference latency.'))
    save(run / 'prediction_seal.json', dict(protocol_sha256=sha(protocol_path),
         cohort_sha256=sha(run / 'cohort.json'), manifest_sha256=sha(pred / 'manifest.json'),
         feature_manifest_sha256=sha(run / 'feature_manifest.json'),
         bank_manifest_sha256=sha(run / 'bank_manifest.json'), parity_sha256=sha(run / 'parity.json'),
         parent_hashes=p['parent_hashes'], gt_masks_decoded=0, new_encoder_forwards=0))
    print(json.dumps(dict(status='SEALED', records=len(records), new_encoder_forwards=0)), flush=True)


def selftest():
    import torch
    rng = np.random.default_rng(913)
    arrays = [rng.normal(size=(n, 384)).astype(np.float32) for n in (11, 11, 23, 23)]
    qd, qm, bd, bm = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in arrays]
    perm = rng.permutation(384)
    sign = rng.choice([-1, 1], size=384).astype(np.float32)
    max_error = 0.0
    for q, b, q64, b64 in (
        (qd-qm, bd-bm, qd.astype(float)-qm, bd.astype(float)-bm),
        (qd-qm[:, perm]*sign, bd-bm[:, perm]*sign,
         qd.astype(float)-qm[:, perm]*sign, bd.astype(float)-bm[:, perm]*sign)):
        full = ((q64[:, None] - b64[None]) ** 2).sum(2) / 8
        got, arg = exhaustive(torch.from_numpy(q), torch.from_numpy(b), torch, 3, 7)
        max_error = max(max_error, float(np.max(np.abs(got - full.min(1)))))
        assert max_error < 2e-6 and np.array_equal(arg, full.argmin(1))
    # Orthogonal Q preserves middle-layer distances, not necessarily Delta.
    before = ((qm[:, None] - bm[None]) ** 2).sum(2)
    after = ((qm[:, perm, None] - bm[:, perm].T[None]) ** 2).sum(1)
    assert np.allclose(before, after, atol=2e-6)
    zero = torch.zeros((5, 384))
    distances, indices = exhaustive(zero, torch.zeros((17, 384)), torch, 2, 3)
    assert np.all(distances == 0) and np.all(indices == 0)
    # Same-layer common changes vanish; no L2 normalization of tiny Delta.
    got, _ = exhaustive(torch.from_numpy(qd-qd), torch.from_numpy(bd-bd), torch, 4, 8)
    assert np.all(got == 0)
    assert top1(np.zeros(12)) == 0 and top1(np.arange(200)) == 198.5
    print(json.dumps(dict(status='SELFTEST_PASS', maximum_error=max_error,
         cases=['float64_direct_distance', 'Q_distance_invariance', 'chunk_ties', 'common_change_cancellation', 'top1'])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['selftest', 'infer'])
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.stage == 'selftest':
        selftest()
        return
    try:
        infer(args.protocol, args.run)
    except Exception as exc:
        if args.run and args.run.is_dir() and not (args.run / 'failure.json').exists():
            save(args.run / 'failure.json', dict(status='FAILED', error=repr(exc),
                 traceback=traceback.format_exc(), new_encoder_forwards=0,
                 policy='Preserve outputs; no automatic retry or parameter change'))
        raise


if __name__ == '__main__':
    main()
