import csv
import json
import sys
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
repo=here.parents[3]
sys.path.insert(0,str(repo/'scripts/cross_layer_audit'))
from hifusion_foreground_score import rankings
runtime=repo.parents[1]/'outputs/related_baselines_20261117/course_runtime'
def read(f):
    return json.loads((runtime/f).read_text())
m=read('course_manifest.json')
labels={v['image']:v['label'] for v in read('full_manifest.json')['samples']}
files={'HiFusion':'hifusion_matched_image_results.json','SubspaceAD':'subspace_tai_results.json'}
rows=[]
for name,f in files.items():
    for x in read(f)['cells']:
        if x['k']==1:
            rows.append(dict(method=name,category=x['class'],seed=x['seed'],auroc=x['image_auroc'],recall=x['tp']/x['positives'],fpr=x['fp']/x['negatives']))
for cls,g in m['classes'].items():
    with np.load(here/'scores'/(cls+'.npz')) as z:
        ids=z['ids'].tolist()
        assert ids==g['seeds']['0']['1']['calibration']+g['test']
        scores=z['scores']
    y=np.array([labels[i] for i in ids[20:]],bool)
    for si,seed in enumerate(m['seeds']):
        v=scores[:,si]
        hit=v[20:]>np.quantile(v[:20],.95)
        rows.append(dict(method='context_match',category=cls,seed=seed,auroc=rankings(y,v[20:])['auroc'],recall=hit[y].mean(),fpr=hit[~y].mean()))
assert len(rows)==108
with (here/'cells.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for name in (*files,'context_match'):
    rr=[r for r in rows if r['method']==name]
    print(name,[round(100*np.mean([r[m] for r in rr]),3) for m in ['auroc','recall','fpr']])
