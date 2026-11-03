"""GT-only diagnosis of saved template residuals at corresponding normal locations.

Usage: python probe_expected_location.py PROTOCOL MANIFEST PROJECT OUTPUT
No fitting, thresholds, or encoder inference. Uses historical query-to-reference warps.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['OMP_NUM_THREADS'] = '4'
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np
import scipy
from PIL import Image
from scipy.ndimage import gaussian_filter

start = time.monotonic()
protocol_path, manifest_path, project, output = map(Path, sys.argv[1:])
read = lambda p: json.loads(p.read_text())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
p = read(protocol_path)
assert sha(manifest_path) == p['manifest_sha256']
manifest = {r['image']: r for r in read(manifest_path)['samples']}
detail_path = project / 'runs/course_p1p2_visa12_v1/metrics/template_common448/pcb3.json'
assert sha(detail_path) == p['input_detail_sha256']
detail = read(detail_path)
predictions = {r['image']: r for r in detail['predictions']}
normals = [r for r in detail['predictions'] if r['label'] == 0]
assert len(normals) == 101 and len(p['images']) == 20
cache, maps, sources, errors = {}, {}, {}, {}
cv2.setNumThreads(4)

def rgb(name):
    if name not in cache:
        f = project / 'data/visa12/raw' / name
        assert sha(f) == manifest[name]['image_audit']['sha256']
        sources[name] = sha(f)
        cache[name] = np.asarray(Image.open(f).convert('RGB').resize(
            (448, 448), Image.Resampling.BILINEAR)).astype(np.float32) / 255
        assert len(cache) <= p['budget']['rgb_sources_max']
    return cache[name]

def warp(r):
    assert r['extra']['ecc_failure'] is None
    return np.vstack([np.asarray(r['extra']['warp'], np.float64), [0, 0, 1]])

for name in [r['image'] for r in normals] + p['images']:
    assert time.monotonic() - start < p['budget']['wall_seconds']
    r = predictions[name]
    q, ref = rgb(name), rgb(r['extra']['reference'])
    aligned = cv2.warpAffine(ref, warp(r)[:2].astype(np.float32), (448, 448),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
    m = gaussian_filter(np.abs(q - aligned).mean(2), sigma=4)
    flat = m.ravel()
    n = int(flat.size * .01)
    score = float(np.partition(flat, len(flat) - n)[-n:].mean())
    errors[name] = abs(score - r['score'])
    assert errors[name] < 1e-6, (name, errors[name])
    maps[name] = m
assert len(maps) == p['budget']['maps']
rows = []
for name in p['images']:
    r = predictions[name]
    f = project / 'data/visa12/raw' / r['mask']
    assert sha(f) == manifest[name]['mask_audit']['sha256']
    sources[r['mask']] = sha(f)
    gt = np.asarray(Image.open(f).convert('L').resize((448,448),Image.Resampling.NEAREST)) > 0
    peak = float(maps[name][gt].max())
    matches = []
    for normal in normals:
        if normal['extra']['reference'] != r['extra']['reference']:
            continue
        transform = np.linalg.inv(warp(normal)) @ warp(r)
        # Algebraic point round-trip checks transport direction independently of mask resampling.
        points = np.array([[0,0,1],[224,224,1],[447,447,1]],np.float64).T
        assert np.max(np.abs(warp(normal) @ transform @ points - warp(r) @ points)) < 1e-9
        roi = cv2.warpAffine(gt.astype(np.uint8), transform[:2], (448,448),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        area_ratio = float(roi.sum() / gt.sum())
        matches.append(dict(image=normal['image'], area_ratio=area_ratio,
            peak=float(maps[normal['image']][roi].max()) if roi.any() else None,
            whole_score=normal['score']))
    valid = len(matches) >= 10 and all(x['area_ratio'] >= .95 for x in matches)
    rows.append(dict(image=name, reference=r['extra']['reference'], gt_pixels=int(gt.sum()),
        peak=peak, whole_score=r['score'], complete=valid, matched_normals=matches,
        local_normal_cost=sum(x['peak'] >= peak for x in matches)/len(matches) if valid else None,
        whole_normal_cost=sum(x['whole_score'] >= r['score'] for x in matches)/len(matches)))
result = dict(status='DIAGNOSTIC_COMPLETE_NOT_METHOD_EVALUATION', rows=rows,
    protocol_sha256=sha(protocol_path), script_sha256=sha(Path(__file__)),
    sources=sources, parity_errors=errors, elapsed_seconds=time.monotonic()-start,
    environment=dict(opencv=cv2.__version__,numpy=np.__version__,scipy=scipy.__version__),
    limits=['GT-defined ROIs are not available to a detector.',
            'Same normal images reused across cases; pair counts are not independent images.',
            'Affine geometry and successful ECC do not certify semantic part correspondence.'])
output.write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(dict(status=result['status'], cases=len(rows), complete=sum(r['complete'] for r in rows),
    max_parity_error=max(errors.values()),elapsed=result['elapsed_seconds'])))
