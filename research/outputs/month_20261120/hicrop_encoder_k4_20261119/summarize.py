"""Category-paired comparison for the four-shot VisA backbone control."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
base=here.parent
def read(p):
    return json.loads(p.read_text())

keys=('image_auroc','pixel_auroc','pixel_ap','aupro_030')
v3=read(here/'v3_cells.json')
assert v3['script_sha256']==hashlib.sha256((here/'replay.py').read_bytes()).hexdigest()
old=read(base/'hifusion_backbone_k4_20261119/main_results.json')
assert v3['source_seal_sha256']==old['seal_sha']
q=base/'hifusion_query_reference_factorial_20261118/k4_results.json'
assert hashlib.sha256(q.read_bytes()).hexdigest()==old['v2_inputs'][0]
pix=read(base/'related_baselines_20261117/course_runtime/hifusion_pixel_results.json')['cells']
v2={}
for file in sorted((base/'hicrop_full_bank_20261119').glob('visa_*.json')):
    for r in read(file)['cells']:
        if r['k']==4:v2[read(file)['category'],r['seed']]=r.copy()
for r in pix:
    if r['arm']=='HiCrop' and r['k']==4:
        v2[r['class'],r['seed']].update(r['metrics'])
rows = {('v2','HiCrop'):v2,('v3','HiCrop'):{(r['category'],r['seed']):r for r in v3['cells']}}
for enc,records,arms in [('v2',read(q)['records'],{'q0r0':'Whole','original_hi_full':'HiFusion'}),('v3',old['fresh_records'],{'v3_whole':'Whole','v3_hi':'HiFusion'})]:
    for arm,method in arms.items():
        rows[enc,method]={(r['class'],r['seed']):r for r in records if r['arm']==arm}
ids=sorted(v2)
assert len(ids)==36 and all(sorted(cells)==ids for cells in rows.values())
arrays={k:100*np.array([[cells[id][m] for m in keys] for id in ids]).reshape(12,3,len(keys)) for k,cells in rows.items()}
with (here/'summary.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['encoder','readout',*keys]);w.writerows([*k,*a.mean(axis=(0,1))] for k,a in sorted(arrays.items()))
effects={enc+' HiCrop minus Whole':arrays[enc,'HiCrop']-arrays[enc,'Whole'] for enc in ('v2','v3')}
effects['v3 minus v2 change in crop gain']=effects['v3 HiCrop minus Whole']-effects['v2 HiCrop minus Whole']
effects['HiCrop v3 minus v2']=arrays['v3','HiCrop']-arrays['v2','HiCrop']
draws=np.random.default_rng(20261119).integers(12,size=(10000,12))
with (here/'effects.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['contrast','metric','points','low','high'])
    for k,a in effects.items():
        classes=a.mean(axis=1);low,high=np.quantile(classes[draws].mean(axis=1),[.025,.975],axis=0)
        for i,m in enumerate(keys):w.writerow([k,m,classes[:,i].mean(),low[i],high[i]])
print('V3 maximum AP histogram sensitivity in pp:',max(abs(r['pixel_ap']-r['high_bins']['pixel_ap'])*100 for r in v3['cells']))
