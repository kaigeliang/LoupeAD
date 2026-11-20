import json,csv,hashlib
from pathlib import Path
import numpy as np
r=Path('/data/disk1/home/kgliang033/runs/product_attributed_rescue_l2_v1_20261103/results');p=json.loads((r.parent/'source/protocol.json').read_text())
assert (r/'prediction_seal.json').exists() and (r/'evaluation/receipt.json').exists()
parent=Path(p['source_run']);sp=Path(p['spatial_run']);meta={(x['id'],x['seed']):x for x in json.loads((parent/'predictions/manifest.json').read_text())}
records=json.loads((r/'predictions.json').read_text());ths=json.loads((r/'thresholds.json').read_text());rows=[]
for x in records:
 if x['role']!='query':continue
 m=meta[x['id'],x['seed']];key=x['class_name']+('_A_' if m['label'] else '_N_')+Path(x['id']).stem
 with np.load(sp/'arrays'/(key+'.npz')) as z:gt=z['gt_fraction_'+str(x['seed'])].ravel()
 for j,i in enumerate(x['top_indices']):
  label='GT_SUPPORTED' if gt[i]>0 else ('ANOMALY_NON_GT' if m['label'] else 'NORMAL')
  rows.append(dict(id=x['id'],seed=x['seed'],class_name=x['class_name'],rank=j,index=i,label=label,gt_fraction=float(gt[i]),
   alpha=x['alpha'][j],shifted_alpha=x['shifted_alpha'][j],total_gradient=x['total_mass'][j],support_area=x['support_fraction'],location_fraction=x['location_at_top'][j]))
summary=[]
for cls in p['classes']:
 for label in ['GT_SUPPORTED','ANOMALY_NON_GT','NORMAL']:
  for loc in ['all','estimated_product','estimated_background']:
   rr=[x for x in rows if x['class_name']==cls and x['label']==label and (loc=='all' or ((x['location_fraction']>=.5)==(loc=='estimated_product')))]
   if not rr:continue
   summary.append(dict(class_name=cls,label=label,location=loc,n=len(rr),unique_images=len({x['id'] for x in rr}),
     alpha_quantiles=np.quantile([x['alpha'] for x in rr],[.1,.5,.9]).tolist(),wrong_quantiles=np.quantile([x['shifted_alpha'] for x in rr],[.1,.5,.9]).tolist()))
tails=[]
for t in ths:
 cc=[x for x in records if x['role']=='cal' and x['class_name']==t['class_name'] and x['seed']==t['seed']]
 for j,a in enumerate(p['arms']):
  if a=='location_old_threshold':continue
  peak=max(cc,key=lambda x:x['scores'][j]);tails.append(dict(class_name=t['class_name'],seed=t['seed'],arm=a,threshold=t['rescue'][a],cal_tail_source=peak['id']))
out=r/'evaluation'
with (out/'mechanism_tokens.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(out/'mechanism_diagnosis.json').write_text(json.dumps(dict(status='POST_HOC_DESCRIPTION_NOT_METHOD_SELECTION',gradient_groups=summary,calibration_tails=tails,
 notes=['Location groups use estimated RGB support, not object GT.','Normal hotspots can be product-sensitive too.','Tokens/seeds repeat source images; quantiles are descriptive, not independent inference.']),indent=2)+'\n')
print(json.dumps(summary,indent=2))
