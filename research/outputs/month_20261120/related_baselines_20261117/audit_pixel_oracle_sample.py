"""CPU-only exact-ranking check on frozen, saved maps; no model inference.

Run on kliang-server with the existing hiad-env. Fixed sample: for each of
three classes, the first lexicographically sorted normal and abnormal test
image, K=4 seed=0. This is a diagnostic subset, not a whole-class re-score.
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

parent = Path.home() / 'projects/related_baselines_setup_20261117'
root = parent / 'course_runtime'
source = Path.home() / 'runs/visa12_shot_comparison_20261116/source'
sys.path.insert(0, str(source))
import pilot_core as core

spec = importlib.util.spec_from_file_location('crop_eval', parent / 'crop6_evaluate.py')
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
m = json.loads((root / 'course_manifest.json').read_text())
full = json.loads((source.parent / 'inputs/full_manifest.json').read_text())
rows = {r['image']: r for r in full['samples']}
wc = json.loads((root / 'winclip_course_results.json').read_text())
wcells = {(x['class'], x['seed'], x['k']): x for x in wc['cells']}

def exact(maps, masks):
    # Sort individual pixels; merge exact tied scores before integrating.
    vals = np.concatenate([a.ravel().astype(np.float64) for a in maps])
    truth = np.concatenate([a.ravel() for a in masks])
    mass = []
    region_count = 0
    for gt in masks:
        _, n, _, weights = ev.components(gt)
        region_count += n
        z = np.zeros(gt.shape, np.float64)
        z[gt] = weights
        mass.append(z.ravel())
    weights = np.concatenate(mass)
    order = np.argsort(vals, kind='stable')[::-1]
    sv, y, w = vals[order], truth[order], weights[order]
    ends = np.r_[np.flatnonzero(sv[1:] != sv[:-1]), len(sv) - 1]
    tp = np.cumsum(y, dtype=np.int64)[ends]
    fp = ends + 1 - tp
    pro = np.cumsum(w, dtype=np.float64)[ends] / region_count
    tpr = np.r_[0., tp / tp[-1]]
    fpr = np.r_[0., fp / fp[-1]]
    pro = np.r_[0., pro]
    auc = float(np.sum(np.diff(fpr) * (tpr[:-1] + tpr[1:]) * .5))
    ap = float(np.sum(np.diff(tpr) * tp / (tp + fp)))
    dx = np.diff(fpr)
    use = (dx > 0) & (fpr[:-1] < .3)
    left, right = fpr[:-1][use], np.minimum(fpr[1:][use], .3)
    y0 = pro[:-1][use]
    y1 = y0 + np.diff(pro)[use] * (right-left) / dx[use]
    au = float(np.sum((right-left) * (y0+y1) * .5) / .3)
    return {'pixel_auroc': auc, 'pixel_ap': ap, 'aupro_030': au}

results = []
for cls in ('candle', 'capsules', 'cashew'):
    test = m['classes'][cls]['test']
    selected = [sorted(x for x in test if bool(rows[x]['label']) == label)[0]
                for label in (False, True)]
    gts = []
    for im in selected:
        gt = np.zeros((448, 448), dtype=bool)
        if rows[im]['label']:
            with Image.open(source / 'assets/rgb' / rows[im]['mask']) as img:
                gt = np.asarray(img.convert('L').resize((448, 448), Image.Resampling.NEAREST)) > 0
        gts.append(gt)
    maps = {'anomalydino': [], 'hifusion_nofit': [], 'winclip_anomalib': []}
    cell = wcells[cls, 0, 4]
    with np.load(parent / cell['source'], allow_pickle=False) as z:
        ids = z['ids'].tolist()
        winmaps = {im: z['maps'][ids.index(im)].astype(np.float32) for im in selected}
    meta = json.loads((root / 'hifusion_matched_budget' / f'{cls}_s0_k4.json').read_text())
    for im in selected:
        key = hashlib.sha256(im.encode()).hexdigest()[:20] + '.npz'
        with np.load(root / 'anomalydino_native' / cls / key, allow_pickle=False) as z:
            a = z['native'][0, 2]
            h, w = z['original_hw']
            a = gaussian_filter(cv2.resize(a, (int(w), int(h)), interpolation=cv2.INTER_LINEAR), sigma=4)
            maps['anomalydino'].append(cv2.resize(a, (448, 448), interpolation=cv2.INTER_LINEAR))
        with np.load(root / 'hifusion_native_grids' / cls / key, allow_pickle=False) as z:
            w = core.render_whole(z['W'][0, 2])
            h = core.stitch(z['H'][0, 2], tuple(z['wh'].tolist()), z['keep'])
            maps['hifusion_nofit'].append((.5*w + .5*h).astype(np.float32))
        maps['winclip_anomalib'].append(cv2.resize(winmaps[im], (448, 448), interpolation=cv2.INTER_LINEAR))
    for method, group in maps.items():
        if method == 'anomalydino': lo, hi = 0., 2.0001
        elif method == 'hifusion_nofit':
            lo, hi = meta['map_range_calibration_and_test']
            pad = 1e-6 * max(1., abs(lo), abs(hi)); lo -= pad; hi += pad
        else:
            # Same range as full-cell evaluation, derived from saved test maps.
            with np.load(parent / cell['source'], allow_pickle=False) as z:
                allmaps = z['maps'][20:]
                lo, hi = float(allmaps.min()), float(allmaps.max())
                hi += max((hi-lo)*1e-6, 1e-7)
        hists = [ev.PixelHistogram(lo, hi, bins) for bins in (65536, 131072)]
        for a, gt in zip(group, gts):
            _, n, _, weights = ev.components(gt)
            for hist in hists: hist.add(a, gt, weights, n)
        oracle = exact(group, gts)
        approx = [h.result() for h in hists]
        delta = [{key: abs(x[key]-oracle[key]) for key in oracle} for x in approx]
        results.append({'class': cls, 'method': method, 'images': selected, 'k': 4, 'seed': 0,
                        'exact': oracle, 'hist_65536': approx[0], 'hist_131072': approx[1],
                        'abs_errors': delta})
        print(json.dumps(results[-1]), flush=True)
print('AUDIT_DONE', json.dumps({'sample_cells': len(results), 'status': 'complete'}), flush=True)
