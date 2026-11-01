"""Fixed raw-RGB diagnostic. Usage: script PROTOCOL SOURCE_PROTOCOL RAW_DIR NEW_OUT."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys
import json
import hashlib
import time
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score

protocol, source, raw, out = map(Path, sys.argv[1:])
assert not out.exists()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
p = json.loads(protocol.read_text())
assert sha(source) == p['source_sha256']
cases = json.loads(source.read_text())['cases']
assert len(cases) == p['budget']['rgb_images']
start = time.monotonic()

def corners(a):
    return np.concatenate([a[y:y+16,x:x+16].reshape(-1,*a.shape[2:])
                           for y,x in ((0,0),(0,432),(432,0),(432,432))])

def descriptor(a):
    a = a.reshape(-1,3)
    return np.r_[*[np.histogram(a[:,c],bins=16,range=(0,256))[0]/len(a)
                   for c in range(3)],a.mean(0)/255,a.std(0)/255]

features = {arm:[] for arm in p['arms']}
overlap = []
for r in cases:
    path = raw/r['image']
    assert sha(path) == r['image_sha256']
    with Image.open(path) as im:
        a = np.asarray(im.convert('RGB').resize((448,448),Image.Resampling.BILINEAR))
    features['pooled_four_corners'].append(descriptor(corners(a)))
    features['whole_image'].append(descriptor(a))
    n = 0
    if r['label']:
        path = raw/r['mask']
        assert sha(path) == r['mask_sha256']
        with Image.open(path) as im:
            mask = np.asarray(im.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
        n = int(corners(mask).sum())
    overlap.append(n)
    assert time.monotonic()-start < p['budget']['cpu_wall_seconds']
features = {k:np.asarray(v) for k,v in features.items()}
rows, models, summaries = [], [], []
for cat in sorted({r['category'] for r in cases}):
    ids = np.array([i for i,r in enumerate(cases) if r['category']==cat])
    y = np.array([cases[i]['label'] for i in ids])
    folds = np.array([cases[i]['fold'] for i in ids])
    for arm, all_x in features.items():
        x = all_x[ids]
        scores = np.zeros(len(ids))
        fold_aucs = []
        current = []
        for fold in range(5):
            tr, te = folds!=fold, folds==fold
            mean, scale = x[tr].mean(0), x[tr].std(0)
            scale[scale<1e-12] = 1
            z = (x[tr]-mean)/scale
            ym = y[tr].mean()
            matrix = z.T@z/tr.sum()+.01*np.eye(x.shape[1])
            rhs = z.T@(y[tr]-ym)/tr.sum()
            coef = np.linalg.solve(matrix,rhs)
            assert np.max(np.abs(matrix@coef-rhs))<1e-8
            scores[te] = ((x[te]-mean)/scale)@coef+ym
            fold_aucs.append(float(roc_auc_score(y[te],scores[te])))
            models.append(dict(category=cat,arm=arm,fold=fold,mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=float(ym)))
            normal = scores[te & (y==0)]
            for j in np.flatnonzero(te):
                i = ids[j]; r = cases[i]
                current.append(dict(image=r['image'],category=cat,arm=arm,label=r['label'],fold=fold,persistent_miss=r['persistent_miss'],score=float(scores[j]),corner_gt_pixels=overlap[i],normal_count=len(normal),normal_at_or_above=int((normal>=scores[j]).sum()) if y[j] else None))
        rows.extend(current)
        summaries.append(dict(category=cat,arm=arm,auc=float(roc_auc_score(y,scores)),ap=float(average_precision_score(y,scores)),fold_aucs=fold_aucs,mean_fold_auc=float(np.mean(fold_aucs)),corner_gt_overlap_images=sum(overlap[i]>0 for i in ids),persistent_low_cost=sum(r['persistent_miss'] and r['normal_at_or_above']*10<=r['normal_count'] for r in current if r['label'])))
        print(json.dumps(summaries[-1]),flush=True)
        assert time.monotonic()-start < p['budget']['cpu_wall_seconds']
eligible = [r['category'] for r in summaries if r['arm']=='pooled_four_corners' and r['auc']>=.8 and r['mean_fold_auc']>=.75 and r['corner_gt_overlap_images']==0]
result = dict(status='DIAGNOSTIC_FOLLOWUP' if len(eligible)>=3 else 'FIXED_RECIPE_STOP',eligible_categories=eligible,protocol_sha256=sha(protocol),source_sha256=sha(source),script_sha256=sha(__file__),elapsed_seconds=time.monotonic()-start,rows=rows,summaries=summaries,models=models,features={k:v.tolist() for k,v in features.items()},feature_image_order=[r['image'] for r in cases],limits=p['limits'])
with out.open('x') as f:
    json.dump(result,f,indent=2); f.write('\n')
