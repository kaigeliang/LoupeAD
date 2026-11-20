"""Fixed continuous foreground fusion, with identities and normal-only calibration."""
from pathlib import Path
from collections import defaultdict
import json
import sys
import numpy as np

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(here.parents[3] / 'scripts/cross_layer_audit'))
from hifusion_foreground_score import rankings, roc_threshold

def read(path):
    return json.loads(path.read_text())

def normalize(a):
    lo, med, hi = np.nanquantile(a[:50], [.25,.5,.75])
    assert hi > lo
    return (a-med)/(hi-lo)

def score(row):
    h = normalize(np.array(row['old_HF_scores']))
    branch = row['arms']['QueryOnly']
    q = normalize(np.array(branch['q'], dtype=float))
    q = np.where(np.array(branch['valid']) & np.isfinite(q),q,h)
    # Equal support from fused map and matched foreground. Smooth evidence
    # in log space to keep either extreme positive residual from dominating.
    return {'HiFusion': np.array(row['old_HF_scores']),
            'HN015': np.array(row['arms']['MaskedReference']['scores']),
            'QueryOnly': np.array(branch['scores']),
            'mean': (h+q)/2,
            'asinh_mean': (np.arcsinh(h)+np.arcsinh(q))/2}

features = read(root/'foreground_response/feature_summary/features.json')
sealed = []
for row in features:
    assert row['groups']==['normal_fit']*50+['normal_threshold']*50+['test']*(len(row['images'])-100)
    arms = score(row)
    sealed.append((row,arms))
labels = {(r['image'],r['seed']): r['label'] for r in read(root/'foreground_response/evaluation/per_image.json')}
cells = []
for row,arms in sealed:
    y = np.array([labels[im,row['seed']] for im in row['images'][100:]],bool)
    for name,a in arms.items():
        threshold = {'HiFusion':row['old_HF_threshold'],'HN015':0.,'QueryOnly':0.}.get(name,np.sort(a[50:100])[48])
        s = a[100:]
        hit = s>threshold
        roc = s>roc_threshold(y,s)
        cells.append(dict(method=name,category=row['class_name'],seed=row['seed'],**rankings(y,s),
                          recall=float(roc[y].mean()),roc_fp=int(roc[~y].sum()),
                          cal_recall=float(hit[y].mean()),cal_fpr=float(hit[~y].mean()),
                          tp=int(hit[y].sum()),fp=int(hit[~y].sum())))
(here/'cells.json').write_text(json.dumps(cells,indent=2)+'\n')
for name in arms:
    rows=[r for r in cells if r['method']==name]
    print(name,[round(100*np.mean([r[k] for r in rows]),3) for k in ['auroc','image_ap','recall','cal_recall','cal_fpr']],sum(r['fp'] for r in rows))
