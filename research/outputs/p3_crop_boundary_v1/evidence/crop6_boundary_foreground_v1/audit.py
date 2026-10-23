import csv,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
R=Path(__file__).resolve().parent;D=R/'map_results';errors=[];checks=0;trans=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for cls in ['capsules','chewinggum']:
 rec=json.loads((D/f'{cls}_receipt.json').read_text())
 for f,h in rec['outputs'].items():assert sha(D/f)==h,f
 rr=list(csv.DictReader((D/f'{cls}_predictions.csv').open()));metrics=list(csv.DictReader((D/f'{cls}_metrics.csv').open()));lookup={(r['seed'],r['condition'],r['image'],r['arm']):r for r in rr}
 for seed in ['17','29','43']:
  sealed=json.loads((R.parent/f'crop6_v1/groups/{cls}_s{seed}/scores.json').read_text());sl={(r['image'],r['condition']):r for r in sealed}
  for r in rr:
   if r['seed']==seed and r['arm']!='BoundaryWhole':assert abs(float(r['score'])-sl[r['image'],r['condition']]['scores'][r['arm']])<1e-5;checks+=1
 for m in metrics:
  rows=[r for r in rr if all(r[k]==m[k] for k in ['seed','condition','arm'])];y=np.array([int(r['label']) for r in rows]);p=np.array([r['positive']=='True' for r in rows]);s=np.array([float(r['score']) for r in rows]);assert np.array_equal(p,s>np.array([float(r['threshold']) for r in rows]));assert abs(roc_auc_score(y,s)-float(m['auroc']))<1e-12;assert abs(p[y==1].mean()-float(m['recall']))<1e-12;assert abs(p[y==0].mean()-float(m['fpr']))<1e-12;checks+=4
 for r in rr:
  if r['arm']!='HiFusion':continue
  n=lookup[r['seed'],r['condition'],r['image'],'BoundaryWhole'];a=r['positive']=='True';b=n['positive']=='True'
  if a!=b or r['edge_any_hit']!=n['edge_any_hit']:trans.append(dict(class_name=cls,seed=r['seed'],condition=r['condition'],image=r['image'],label=r['label'],old_positive=a,new_positive=b,edge_image=r['edge_image'],old_edge_hit=r['edge_any_hit'],new_edge_hit=n['edge_any_hit']))
with (R/'decision_changes.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(trans[0]));w.writeheader();w.writerows(trans)
(R/'audit_receipt.json').write_text(json.dumps(dict(status='PASS',checks=checks,scope='Independent sklearn AUROC, threshold decisions, recall/FPR and sealed original score replay; pixel counts algebra verified in producer, raw candidate pixel maps not independently rerun',GPU=False),indent=2));print('PASS',checks)
