"""Compute clean image and pixel metrics from sealed 1-shot residual grids."""
import csv
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

here=Path(__file__).resolve().parent
rt=Path.home()/'projects/related_baselines_setup_20261117/course_runtime'
base=Path.home()/'runs/visa12_shot_comparison_20261116'
sys.path[:0]=[str(base/'source'),str(rt.parent)]
import pilot_core as core
import crop6_evaluate as ev
sys.path.insert(0,str(Path.home()/'runs/subspacead_comparison_20261114/code/src'))
from subspacead.post_process.scoring import aggregate_image_score,post_process_map
arm=int(sys.argv[1])

def read(path):
    return json.loads(path.read_text())

manifest=read(rt/'course_manifest.json')
assert core.sha(rt/'course_manifest.json')=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
assert all((here/(c+'.npz')).is_file() for c in manifest['classes'])
samples={x['image']:x for x in read(base/'inputs/full_manifest.json')['samples']}
cells=[]
for c,g in manifest['classes'].items():
    ims=g['test']
    with np.load(here/(c+'.npz')) as z:
        assert z['ids'].tolist()==g['seeds']['0']['1']['calibration']+ims
        scores=z['scores'][:,arm::2]
        grids=z['grids'][20:,arm::2]
    y=np.array([samples[im]['label'] for im in ims],bool)
    hist=[]
    for s in manifest['seeds']:
        old=read(rt/'hifusion_matched_budget'/f'{c}_s{s}_k1.json')
        hi=float(grids[:,s].max())+1e-6
        hist.append([ev.PixelHistogram(-1e-6,hi,b) for b in (65536,131072)])
    for j,im in enumerate(ims):
        gt=np.zeros((448,448),bool)
        if y[j]:
            path=base/'source/assets/rgb'/samples[im]['mask']
            assert core.sha(path)==samples[im]['mask_audit']['sha256']
            with Image.open(path) as pic:
                gt=np.asarray(pic.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
        _,n,_,weights=ev.components(gt)
        for si in range(3):
            mp=post_process_map(grids[j,si],448)
            assert abs(aggregate_image_score(mp,'mtop1p')-scores[j+20,si])<1e-7
            for h in hist[si]:
                h.add(mp,gt,weights,n)
    for si,s in enumerate(manifest['seeds']):
        v=scores[20:,si]
        hit=v>np.quantile(scores[:20,si],.95)
        lo,hi=[h.result() for h in hist[si]]
        keys=['pixel_auroc','pixel_ap','aupro_030']
        cells.append(dict(category=c,seed=s,image_auroc=roc_auc_score(y,v),recall=hit[y].mean(),fpr=hit[~y].mean(),
                          **{k:lo[k] for k in keys},bin_delta=max(abs(lo[k]-hi[k]) for k in keys)))
    print(c,flush=True)
assert len(cells)==36
with (here/f'cells_{arm}.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(cells[0]));w.writeheader();w.writerows(cells)
