"""CPU template baseline on course identities, with AnomalyDINO input geometry.

Creates new isolated files, never overwrites old outputs. No test labels or
ground-truth masks are read. Fixed nearest-template RGB residual, no ECC.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision.transforms import InterpolationMode, Resize

home = Path.home()
root = home / 'projects/related_baselines_setup_20261117/course_runtime'
input_root = home / 'runs/visa12_shot_comparison_20261116/source/assets/rgb'
full_file = home / 'runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'
manifest_file = root / 'course_manifest.json'
manifest_sha = 'b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
full_sha = '044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

assert sha(manifest_file) == manifest_sha and sha(full_file) == full_sha
m = json.loads(manifest_file.read_text())
# Pull only image hashes; neither masks nor labels are used in the producer.
hashes = {x['image']: x['image_audit']['sha256'] for x in json.loads(full_file.read_text())['samples']}
resize = Resize(448, interpolation=InterpolationMode.BICUBIC, antialias=True)
cv2.setNumThreads(2)

def image(name):
    path = input_root / name
    assert sha(path) == hashes[name], f'IMAGE_HASH {name}'
    with Image.open(path) as original:
        a = np.asarray(resize(original.convert('RGB'))).copy()
    h, w = a.shape[:2]
    return a[:h-h % 14, :w-w % 14]

def top1(a):
    x = a.reshape(-1)
    n = max(1, x.size // 100)
    return float(np.partition(x, x.size-n)[-n:].mean())

def compute(query, refs):
    h, w = query.shape[:2]
    desc = cv2.resize(query, (56, 56), interpolation=cv2.INTER_AREA).astype(np.float32)/255
    selected = []
    for seed, k, names in refs:
        diffs = [float(np.mean((desc - descriptors[r])**2)) for r in names]
        selected.append(names[int(np.argmin(diffs))])
    cache = {}
    for ref in set(selected):
        ref_img = cached[ref]
        if ref_img.shape != query.shape:
            ref_img = cv2.resize(ref_img, (w, h), interpolation=cv2.INTER_LINEAR)
        diff = np.mean(np.abs(query.astype(np.float32) - ref_img.astype(np.float32)), axis=2)/255
        diff = cv2.resize(diff, (448, 448), interpolation=cv2.INTER_LINEAR)
        amap = gaussian_filter(diff, 4).astype(np.float32)
        cache[ref] = (top1(amap), amap.astype(np.float16))
    return selected, cache

ap = argparse.ArgumentParser()
ap.add_argument('--smoke', action='store_true')
args = ap.parse_args()
out = root / ('template_course_smoke' if args.smoke else 'template_course_common')
if out.exists():
    raise RuntimeError(f'Existing output, refusing overwrite: {out}')
assert shutil.disk_usage(root).free > 25*1024**3
out.mkdir()
protocol = {'manifest_sha256': manifest_sha, 'full_manifest_sha256': full_sha, 'producer_sha256': sha(Path(__file__)),
 'method': 'nearest reference by 56x56 RGB MSE, no alignment; mean RGB absolute residual; 448 output Gaussian sigma4 and top1 percent mean',
 'input_geometry': 'PIL bicubic resize shorter edge 448, crop bottom/right to multiple of 14 as AnomalyDINO; reference resampled to query shape for pixel difference',
 'normalization': 'RGB [0,1] for differences; DINO model-specific ImageNet normalization is not used by this non-neural baseline',
 'mask': 'none', 'additional_fit': 0, 'calibration': '20 fixed normal images only for later q95',
 'map_dtype': 'float16', 'score_dtype': 'float32', 'score_before_map_quantization': True,
 'test_ground_truth_read': False, 'seeds': m['seeds'], 'shots': m['shots'],
 'mode': 'smoke first 3 calibration queries only' if args.smoke else 'full VisA12',
 'status': 'FROZEN_BEFORE_SCORING'}
(out/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
classes = ['candle'] if args.smoke else ['candle','capsules','cashew','chewinggum','fryum','pipe_fryum','macaroni1','macaroni2','pcb1','pcb2','pcb3','pcb4']
start = time.monotonic()
for cls in classes:
    assert time.monotonic()-start < 72*3600 and shutil.disk_usage(root).free > 20*1024**3
    v = m['classes'][cls]
    configs = [(s, k, v['seeds'][str(s)][str(k)]['references']) for s in m['seeds'] for k in m['shots']]
    refs = sorted({x for _,_,lst in configs for x in lst})
    cached = {r: image(r) for r in refs}
    descriptors = {r: cv2.resize(a, (56,56), interpolation=cv2.INTER_AREA).astype(np.float32)/255 for r,a in cached.items()}
    cal = v['seeds']['0']['1']['calibration']
    ids = cal[:3] if args.smoke else cal + v['test']
    assert len(ids) == len(set(ids))
    dest = out/cls
    dest.mkdir()
    maps = np.lib.format.open_memmap(dest/'maps.npy', mode='w+', dtype=np.float16, shape=(len(ids),12,448,448))
    scores = np.empty((len(ids),12), np.float32)
    chosen = []
    for i, im in enumerate(ids):
        q = image(im)
        sel, computed = compute(q, configs)
        for j, ref in enumerate(sel):
            scores[i,j] = computed[ref][0]
            maps[i,j] = computed[ref][1]
        chosen.append(sel)
        if i % 20 == 0:
            print('TEMPLATE_PROGRESS', cls, i+1, len(ids), 'elapsed_s', round(time.monotonic()-start,1), flush=True)
    maps.flush()
    del maps
    assert np.isfinite(scores).all()
    np.save(dest/'scores.npy', scores)
    (dest/'index.json').write_text(json.dumps({'manifest_sha256':manifest_sha,'class':cls,'ids':ids,
       'configs':[{'seed':s,'k':k,'references':r} for s,k,r in configs], 'selected_references':chosen,
       'scores_sha256':sha(dest/'scores.npy'),'maps_sha256':sha(dest/'maps.npy')},indent=2)+'\n')
    (dest/'complete.json').write_text(json.dumps({'status':'COMPLETE','queries':len(ids),'configs':12},indent=2)+'\n')
    print('TEMPLATE_CLASS_COMPLETE',cls,flush=True)
(out/'complete.json').write_text(json.dumps({'status':'SCORES_COMPLETE','manifest_sha256':manifest_sha,
 'classes':classes,'elapsed_s':time.monotonic()-start,'mode':protocol['mode']},indent=2)+'\n')
print('TEMPLATE_COMPLETE',flush=True)
