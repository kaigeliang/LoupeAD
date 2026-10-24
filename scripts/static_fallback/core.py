"""Single frozen raw-crop routing intervention; shared normal calibration."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scripts.p3_diagnosis.common import ROOT,ENTRY,read,save,sha,csvwrite
from scripts.moving_crop.geometry_v2 import fuse
DEST=ENTRY/'static_fallback_v1'
SEEDS=(17,29,43)
CONDITIONS=('clean','dim_070','bright_130','shift_12_m8')
ARM='MovingStaticFallback'
CONTROLS=('MovingHi','StaticHi','HiFusion','MovingLo')
def top(a):
    a=np.asarray(a,dtype=np.float64).ravel();n=max(1,len(a)//100)
    return float(np.partition(a,len(a)-n)[-n:].mean())
def fit(x):
    x=np.asarray(x,dtype=np.float64);assert x.shape==(50,) and np.isfinite(x).all()
    lo,med,hi=np.quantile(x,[.25,.5,.75]);scale=float(hi-lo)
    assert scale>1e-6*max(1.,float(np.abs(x).max())),'DEGENERATE_IQR'
    return dict(median=float(med),iqr=scale)
def score(top_value,max_value,p):
    return np.maximum((np.asarray(top_value)-p['top']['median'])/p['top']['iqr'],(np.asarray(max_value)-p['max']['median'])/p['max']['iqr'])
def routes(geometry):
    choices=[]
    for g in geometry:
        static,moving=g['geometry']
        assert static['mode']=='static' and moving['mode']=='moving'
        assert not static['reasons'] and static['boxes'] is not None,'STATIC_BRANCH_NOT_QUALIFIED'
        accepted=not moving['reasons'] and moving['boxes'] is not None
        choices.append(2 if accepted else 0)
    return np.array(choices,np.int8)
def amap(whole,crop,support,i,choice,p):
    j=int(choice[i]);return fuse(whole[i,0],crop[i,j],support[i,j//2],p['whole_iqr'],p['crop_iqr'])
def check_plan():
    plan=read(DEST/'plan.json')
    for group in ['source_sha256','input_sha256']:
        for n,h in plan[group].items():assert sha(ROOT/n)==h,n
    return plan
def authenticate(run,anchor):
    seal=read(run/'score_receipt.json');assert sha(run/'score_receipt.json')==sha(ENTRY/'moving_v1/run_results/score_receipt.json')
    for n,h in seal['artifacts'].items():assert sha(run/n)==h,n
    pins=read(ENTRY/'member_b/server_v2/rebuild_results/rebuild_receipt.json')['groups']
    for seed in SEEDS:
        folder=anchor/'groups'/f'chewinggum_s{seed}';assert sha(folder/'score_receipt.json')==pins[f'chewinggum_s{seed}']
        for n,h in read(folder/'score_receipt.json')['artifacts'].items():assert sha(folder/n)==h,n
    idx=read(run/'index.json')
    for seed in SEEDS:assert [(r['image'],r['condition'],r['group']) for r in idx]==[(r['image'],r['condition'],r['group']) for r in read(anchor/'groups'/f'chewinggum_s{seed}'/'index.json')]
    assert len(idx)==700 and all(r['group']=='normal_fit' for r in idx[:50]) and all(r['group']=='normal_threshold' for r in idx[50:100])
    return idx
