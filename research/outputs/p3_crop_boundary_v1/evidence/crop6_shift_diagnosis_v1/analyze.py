import csv,json,hashlib,time,importlib.util
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
R=Path(__file__).resolve().parent; S=R.parent/'crop6_v1'
spec=importlib.util.spec_from_file_location('sealed_analysis',R.parent/'crop6_fpr_analysis_v1/analyze.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
# Only verifies and loads existing CPU arrays; no inference.
cells,hashes,reproduced=a.load_inputs()
def save(name,data):
 with (R/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
rows=[]; paired=[]; events=[]
for cls in ['capsules','chewinggum']:
 for seed in [17,29,43]:
  records=json.loads((S/f'groups/{cls}_s{seed}/scores.json').read_text());p=json.loads((S/f'groups/{cls}_s{seed}/parameters.json').read_text())
  c=next(c for c in cells if c['cls']==cls and c['seed']==seed and c['condition']=='clean');y=c['y'];ids=c['ids']
  lookup={(r['image'],r['condition']):r for r in records if r['group']=='test'}
  for method in ['AD_P','W_same_readout','HiCrop','LoCrop','HiFusion','LoFusion']:
   s={co:np.array([lookup[(im,co)]['scores'][method] for im in ids]) for co in a.CONDITIONS};tau=p['arms'][method]['threshold']
   for co in a.CONDITIONS:
    v=s[co];base=dict(class_name=cls,seed=seed,method=method,condition=co)
    out=a.counts(y,v,tau);r=a.roc_at(y,v,.05)
    rows.append(dict(**base,**out,auroc=roc_auc_score(y,v),recall_at5=r['recall'],normal_median=np.median(v[y==0]),normal_q95=np.quantile(v[y==0],.95),normal_max=max(v[y==0]),anomaly_median=np.median(v[y==1]),threshold=tau))
   x,z=s['clean'],s['shift_12_m8'];px,pz=x>tau,z>tau
   for label in [0,1]:
    mask=y==label;d=z[mask]-x[mask]
    paired.append(dict(class_name=cls,seed=seed,method=method,label=label,n=int(mask.sum()),median_delta=float(np.median(d)),mean_delta=float(np.mean(d)),q10_delta=float(np.quantile(d,.1)),q90_delta=float(np.quantile(d,.9)),fraction_score_increased=float(np.mean(d>0)),rank_spearman=float(spearmanr(x[mask],z[mask]).statistic),negative_to_positive=int(np.sum(mask & ~px & pz)),positive_to_negative=int(np.sum(mask & px & ~pz))))
   for i,im in enumerate(ids):
    events.append(dict(class_name=cls,seed=seed,method=method,image=im,label=int(y[i]),clean_score=x[i],shift_score=z[i],delta=z[i]-x[i],threshold=tau,clean_positive=bool(px[i]),shift_positive=bool(pz[i])))
save('cell_metrics.csv',rows);save('paired_changes.csv',paired);save('image_transitions.csv',events)
# All examples retained; reference-supported event frequency identifies repeatable errors.
case=[]
for cls in ['capsules','chewinggum']:
 for im in sorted({r['image'] for r in events if r['class_name']==cls}):
  rr=[r for r in events if r['image']==im and r['method']=='HiFusion'];assert len(rr)==3
  case.append(dict(class_name=cls,image=im,label=rr[0]['label'],new_positive_seeds=sum(not r['clean_positive'] and r['shift_positive'] for r in rr),lost_positive_seeds=sum(r['clean_positive'] and not r['shift_positive'] for r in rr),mean_score_delta=np.mean([r['delta'] for r in rr])))
save('cases.csv',case)
# Pure interior translation algebra for moving crop coordinates; does not model padding/clipping.
img=np.arange(100*100).reshape(100,100);dx,dy=3,-2;shifted=np.roll(img,(dy,dx),(0,1));box=(25,25,65,65)
x0,y0,x1,y1=box
assert np.array_equal(img[y0:y1,x0:x1],shifted[y0+dy:y1+dy,x0+dx:x1+dx])
assert not np.array_equal(img[y0:y1,x0:x1],shifted[y0:y1,x0:x1])
for rel,h in hashes.items():assert a.sha(S/rel)==h
receipt=dict(status='COMPLETE_CPU_SCORE_DIAGNOSIS',source_hashes=hashes,script_sha256=a.sha(__file__),original_cells_replayed=reproduced,rows=len(rows),paired_rows=len(paired),transition_rows=len(events),GPU_used=False,model_inference=False,raw_maps_available_locally=False,RGB_available_in_compact_package=False,geometry_test='PASS: translating an interior crop box cancels integer image translation exactly; fixed box does not. Not a real-data invariance validation.',outputs={p.name:a.sha(p) for p in R.glob('*.csv')})
(R/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
for cls in ['capsules','chewinggum']:
 print('\nCLASS',cls)
 for m in ['AD_P','W_same_readout','HiCrop','LoCrop','HiFusion','LoFusion']:
  out=[]
  for co in ['clean','shift_12_m8']:
   rr=[r for r in rows if r['class_name']==cls and r['method']==m and r['condition']==co]
   out.append([co]+[round(np.mean([r[k] for r in rr])*100,2) for k in ['recall','fpr','auroc','recall_at5']])
  print(m,out)
 for label in [0,1]:
  rr=[r for r in paired if r['class_name']==cls and r['method']=='HiFusion' and r['label']==label]
  print('HF paired',label,{k:round(np.mean([r[k] for r in rr]),3) for k in ['median_delta','fraction_score_increased','rank_spearman']},'new/lost',sum(r['negative_to_positive'] for r in rr),sum(r['positive_to_negative'] for r in rr))
 print('normal newFP all3',sum(r['class_name']==cls and r['label']==0 and r['new_positive_seeds']==3 for r in case))
 print('TOP CASES', sorted([r for r in case if r['class_name']==cls and r['label']==0],key=lambda r:(r['new_positive_seeds'],r['mean_score_delta']),reverse=True)[:3])
