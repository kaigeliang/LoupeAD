"""Full-grid label-prior controls on frozen budget-matched folds; no encoder."""
import json,hashlib,time
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
root=Path(__file__).resolve().parents[2];out=root/'research/outputs/crossworktree_direction_audit_v1';pp=out/'spatial_label_prior_protocol.json';p=json.loads(pp.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for n,h in p['inputs'].items():assert sha(out/n)==h
proto=json.loads((out/'budget_matched_transfer_protocol.json').read_text());readout=json.loads((out/'budget_matched_transfer_result.json').read_text());maps=json.loads((out/'spatial_candidate_gap_result.json').read_text())['records'];gt={};start=time.monotonic()
for r in maps:
 f=root/'cache/spatial_candidate_gap'/r['file'];assert sha(f)==r['sha256']
 with np.load(f) as z:gt[r['image']]=(z['gt_fraction'].ravel()>0).astype(float)
rows=[];templates=[]
for m in proto['models']:
 if m['arm']!='within':continue
 ys=np.stack([gt[k] for k in m['train']]);ws=np.ones_like(ys)/ys.shape[1]
 for i,y in enumerate(ys):
  if y.any():ws[i,y>0]=.5/y.sum();ws[i,y==0]=.5/(len(y)-y.sum())
 scores={'frequency':ys.mean(0),'balanced':(ys*ws).sum(0)/ws.sum(0)}
 for arm,v in scores.items():
  templates.append(dict(category=m['category'],fold=m['fold'],arm=arm,values=v.tolist()))
  for key in m['test']:
   y=gt[key];rows.append(dict(image=key,category=m['category'],fold=m['fold'],arm=arm,label=int(y.any()),token_ap=float(average_precision_score(y,v)) if y.any() else None,token_auc=float(roc_auc_score(y,v)) if y.any() else None,score=float(np.sort(v)[-10:].mean())))
summary=[]
for c in sorted({r['category'] for r in rows}):
 means={a:float(np.mean([r['token_ap'] for r in rows if r['category']==c and r['arm']==a and r['label']])) for a in ['frequency','balanced']}
 local=float(np.mean([r['token_ap'] for r in readout['rows'] if r['category']==c and r['arm']=='within' and r['label']]))
 gap=local-max(means.values());summary.append(dict(category=c,template_mean_ap=means,local_mean_ap=local,gap_over_stronger_template=gap,passes=gap>=.10))
d=dict(status='SPATIAL_PRIOR_DIAGNOSTIC_ONLY',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),source_maps_verified=len(maps),elapsed_seconds=time.monotonic()-start,rows=rows,templates=templates,summaries=summary,pass_count=sum(s['passes'] for s in summary),method_go=False)
with (out/'spatial_label_prior_result.json').open('x') as f:json.dump(d,f,indent=2)
print(json.dumps(summary))
