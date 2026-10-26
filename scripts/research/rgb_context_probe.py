"""CPU-only normal RGB context/center pairing probe; no GT access or decisions.

Use --root AUTHENTICATED_CACHE --request request.json --output FRESH_DIRECTORY.
The output contains the normal preflight, all-blob scores and gallery cache.
This descriptor qualification is not an image detector or semantic classifier.
"""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import argparse
import gzip
import hashlib
import importlib.util
import json
import resource
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


MASK = np.ones((8, 8), dtype=bool)
MASK[3:5, 3:5] = False


def describe(rgb, xy):
    """56px patches, 14px held-out centers; RGB normalization uses context only."""
    assert rgb.shape == (448, 448, 3) and rgb.dtype == np.uint8
    padded = np.pad(rgb, ((28, 28), (28, 28), (0, 0)), mode='reflect')
    patches = np.stack([padded[y:y+56, x:x+56] for x, y in xy]).astype(np.float32) / 255
    blocks = patches.reshape(-1, 8, 7, 8, 7, 3).mean(axis=(2, 4))
    ring = blocks[:, MASK, :]
    mean = ring.mean(axis=1, keepdims=True)
    scale = np.maximum(np.sqrt(((ring-mean)**2).mean(axis=(1, 2), keepdims=True)), .05)
    context = ((ring-mean)/scale).reshape(len(xy), -1)
    whole = ((blocks.reshape(len(xy), 64, 3)-mean)/scale).reshape(len(xy), -1)
    center = ((patches[:, 21:35, 21:35].reshape(len(xy), 196, 3)-mean)/scale)
    return context, whole, center


def best_by_image(query, gallery, excluded):
    """Exact exhaustive squared distance; five distinct image witnesses."""
    d = np.maximum((query*query).sum(1)[:, None] + (gallery*gallery).sum(1)[None, :] - 2*query@gallery.T, 0)
    d = d.reshape(len(query), 50, 1024)
    for i, image_id in enumerate(excluded):
        if image_id >= 0:
            d[i, image_id] = np.inf
    patch = d.argmin(axis=2)
    per_image = np.take_along_axis(d, patch[:, :, None], axis=2)[:, :, 0]
    images = np.argsort(per_image, axis=1, kind='stable')[:, :5]
    indices = images*1024 + np.take_along_axis(patch, images, axis=1)
    distance = np.take_along_axis(per_image, images, axis=1) / gallery.shape[1]
    return indices, distance


def residual(center, bank_centers, indices):
    error = np.sqrt(((center[:, None]-bank_centers[indices])**2).mean(axis=-1))
    return np.partition(error, -20, axis=-1)[:, :, -20:].mean(axis=-1)


def checks():
    rng = np.random.default_rng(20261026)
    rgb = rng.integers(0, 256, (448, 448, 3), dtype=np.uint8)
    c, w, z = describe(rgb, [(224, 224)])
    changed = rgb.copy()
    changed[217:231, 217:231] = 0
    c2, w2, z2 = describe(changed, [(224, 224)])
    assert np.array_equal(c, c2), 'center leaked into context descriptor'
    assert not np.array_equal(w, w2) and not np.array_equal(z, z2)
    edge = describe(rgb, [(0, 0), (447, 447)])
    assert all(np.isfinite(a).all() for a in edge)
    assert np.allclose(residual(z, z, np.array([[0]])), 0)
    # Distance and distinct-image/exclusion tests independent of image content.
    gallery = rng.normal(size=(50*1024, 3)).astype(np.float32)
    q = gallery[[1, 1025]].copy()
    ids, dist = best_by_image(q, gallery, [-1, 1])
    assert ids[0, 0] == 1 and all(i//1024 != 1 for i in ids[1])
    assert all(len(set(i//1024 for i in row)) == 5 for row in ids)
    direct = ((gallery-q[0])**2).sum(axis=1).reshape(50, 1024)
    expected = np.argsort(direct.min(axis=1), kind='stable')[:5]
    assert np.array_equal(ids[0]//1024, expected)
    assert np.allclose(dist[0], direct.min(axis=1)[expected]/3, atol=2e-6)
    return ['center_exclusion', 'edge_padding_finite', 'identity_zero_residual',
            'distinct_image_witnesses', 'leave_one_image_out', 'direct_distance_parity']


def run(root, request_path, output):
    start = time.monotonic()
    assert not output.exists()
    with (gzip.open(request_path, 'rt') if request_path.suffix == '.gz' else request_path.open()) as f:
        request = json.load(f)
    assert sha(__file__) == request['source_sha256']
    for path, digest in request['root_pins'].items():
        assert sha(root/path) == digest, path
    spec = importlib.util.spec_from_file_location('frozen_rgb_geometry', root/'geometry.py')
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)
    import cv2
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    checks_passed = checks()
    output.mkdir(parents=True)
    banks_dir = output/'galleries'
    banks_dir.mkdir()
    verified = {}
    gallery_receipts = {}
    normal_scores = []
    test_scores = []
    grid = [(x, y) for y in range(7, 448, 14) for x in range(7, 448, 14)]
    assert len(grid) == 1024

    def budget():
        assert time.monotonic()-start < 1800, 'wall budget exceeded'
        assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 < 2147483648, 'RSS budget exceeded'

    def load_rgb(image, condition):
        path = root/'assets/rgb'/image
        if image not in verified:
            digest = sha(path)
            assert digest == request['rgb_sha256'][image], image
            verified[image] = digest
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB'))
        stressed = geometry.stress_rgb(rgb, condition)
        return np.asarray(Image.fromarray(stressed).resize((448, 448), Image.Resampling.BILINEAR))

    def predict(rows, fit_images, bank):
        results = []
        by_image = {}
        for row in rows:
            by_image.setdefault((row['image'], row['condition']), []).append(row)
        # Decode once per image/condition, descriptors for all seeds and blobs.
        qrows, ctxs, fulls, centers = [], [], [], []
        for (image, condition), rr in sorted(by_image.items()):
            budget()
            rgb = load_rgb(image, condition)
            c, f, z = describe(rgb, [r['peak_xy'] for r in rr])
            qrows.extend(rr); ctxs.append(c); fulls.append(f); centers.append(z)
        if not qrows:
            return results
        ctxs, fulls, centers = map(np.concatenate, (ctxs, fulls, centers))
        for offset in range(0, len(qrows), 32):
            budget()
            rr = qrows[offset:offset+32]
            excluded = [fit_images.index(r['image']) if r['image'] in fit_images else -1 for r in rr]
            c, f, z = ctxs[offset:offset+32], fulls[offset:offset+32], centers[offset:offset+32]
            ic, dc = best_by_image(c, bank['context'], excluded)
            iw, dw = best_by_image(f, bank['whole'], excluded)
            rc = residual(z, bank['center'], ic)
            rw = residual(z, bank['center'], iw)
            # Permutation stays within each image, preserving LOO exclusion.
            shuffled = (ic//1024)*1024 + bank['permutation'][ic % 1024]
            rs = residual(z, bank['center'], shuffled)
            for i, row in enumerate(rr):
                j = int(rc[i].argmin())
                witness = int(ic[i, j])
                results.append(dict(**{k: row[k] for k in ('class_name', 'seed', 'condition', 'image', 'group', 'blob_id')},
                    scores=dict(CTX_RESID=float(rc[i].min()), FULL_RESID=float(rw[i].min()),
                                SHUFFLED_RESID=float(rs[i].min()), FULL_DISTANCE=float(dw[i, 0]), CONTEXT_DISTANCE=float(dc[i, 0])),
                    witness_image=fit_images[witness//1024], witness_xy=grid[witness % 1024],
                    witness_context_distance=float(dc[i, j]),
                    nearest_context_distance=float(dc[i, 0]),
                    center_choice_uses_query_center=True))
        return results

    for cls, item in sorted(request['classes'].items()):
        budget()
        fit = item['fit_images']
        assert len(fit) == len(set(fit)) == 50
        fit_set = set(fit)
        assert not fit_set & set(item['threshold_images'])
        assert not fit_set & {r['image'] for r in item['queries'] if r['group'] == 'test'}
        pieces = [describe(load_rgb(image, 'clean'), grid) for image in fit]
        bank = {name: np.concatenate([p[i] for p in pieces]) for i, name in enumerate(('context', 'whole', 'center'))}
        del pieces
        bank['permutation'] = np.random.default_rng(20261026).permutation(1024)
        dest = banks_dir/(cls+'.npz')
        np.savez(dest, **bank)
        gallery_receipts[cls] = dict(images=50, patches=51200, bytes=dest.stat().st_size, sha256=sha(dest))
        normal_scores.extend(predict([r for r in item['queries'] if r['group'] != 'test'], fit, bank))
        del bank
        print(json.dumps(dict(stage='normal_preflight', class_name=cls, elapsed=time.monotonic()-start)), flush=True)
    save(output/'normal_scores.json', normal_scores)
    save(output/'preflight.json', dict(status='PASS_NORMAL_ONLY_CPU_PREFLIGHT', checks=checks_passed,
         gallery=gallery_receipts, normal_blob_scores=len(normal_scores), test_scores=0,
         GT_read=False, GPU_calls=0, source_sha256=sha(__file__), request_sha256=sha(request_path)))
    for cls, item in sorted(request['classes'].items()):
        budget()
        with np.load(banks_dir/(cls+'.npz')) as loaded:
            bank = {name: loaded[name] for name in loaded.files}
        scores = predict([r for r in item['queries'] if r['group'] == 'test'], item['fit_images'], bank)
        test_scores.extend(scores)
        save(output/(cls+'_scores.json'), scores)
        del bank
        print(json.dumps(dict(stage='test_scoring', class_name=cls, rows=len(scores), elapsed=time.monotonic()-start)), flush=True)
    assert len(normal_scores) == 66 and len(test_scores) == 11671
    assert not any(name in sys.modules for name in ('torch', 'cupy'))
    save(output/'receipt.json', dict(status='SEALED_CPU_RGB_BLOB_SCORES_NOT_EVALUATED',
         source_sha256=sha(__file__), request_sha256=sha(request_path),
         normal_rows=len(normal_scores), test_rows=len(test_scores), gallery=gallery_receipts,
         RGB_files_verified=len(verified), verified_rgb_sha256=verified, GT_read=False,
         GPU_calls=0, encoder_calls=0, torch_imported=False,
         wall_seconds=time.monotonic()-start, peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
         artifacts={p.name:sha(p) for p in output.iterdir() if p.is_file()}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('root', 'request', 'output'):
        p.add_argument('--'+arg, type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.request, args.output)
