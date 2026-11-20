"""Use the clean course-matched labels only after all score files are present."""
from pathlib import Path
import csv
import json
import numpy as np
import sys

here=Path(__file__).resolve().parent
repo=here.parents[3]
sys.path.insert(0,str(repo/'scripts/cross_layer_audit'))
from hifusion_foreground_score import rankings
runtime=repo.parents[1]/'outputs/related_baselines_20261117/course_runtime'
def read(path):
    return json.loads(path.read_text())
m=read(runtime/'course_manifest.json')
sub=read(runtime/'subspace_tai_results.json')
labels={x['image']:x['label'] for x in read(runtime/'full_manifest.json')['samples']}
arms=['original','foreground_contrast','local_contrast','combined_contrast']
assert all((here/'scores'/(c+'.npz')).is_file() for c in m['classes'])
rows=[]
for c,g in m['classes'].items():
    with np.load(here/'scores'/(c+'.npz')) as z:
        assert z['ids'].tolist()==g['seeds']['0']['1']['calibration']+g['test']
        a=z['scores']
    y=np.array([labels[im] for im in g['test']],bool)
    for si,seed in enumerate(m['seeds']):
        for ki,k in enumerate(m['shots']):
            for j,arm in enumerate(arms):
                v=a[:,si,ki,j]
                hit=v[20:]>np.quantile(v[:20],.95)
                rows.append(dict(category=c,k=k,seed=seed,arm=arm,**rankings(y,v[20:]),recall=hit[y].mean(),fpr=hit[~y].mean()))
with (here/'cells.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for k in m['shots']:
    for arm in arms:
        rs=[r for r in rows if r['k']==k and r['arm']==arm]
        print(k,arm,*[round(100*np.mean([r[t] for r in rs]),2) for t in ['auroc','recall','fpr']])
