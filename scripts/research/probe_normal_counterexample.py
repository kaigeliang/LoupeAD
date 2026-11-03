"""Frozen normal-counterexample feasibility diagnosis; no encoder or CUDA."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score
protocol,base,data,out=map(Path,sys.argv[1:]);assert not out.exists()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=json.loads(protocol.read_text()); b=json.loads(base.read_text());assert sha(base)==p['base_sha256'];assert sha(data/'receipt.json')==p['receipt_sha256']
files={r['image']:r for r in json.loads((data/'receipt.json').read_text())['records']};cases={r['image']:r for r in b['cases']};stats={};rows=[];checks=[];start=time.monotonic()
def load(key):
 f=data/files[key]['file'];assert sha(f)==files[key]['sha256']
 with np.load(f) as z:x=z['features'].astype(float);y=(z['gt_fraction'].ravel()>0).astype(float)
 x/=np.linalg.norm(x,axis=1,keepdims=True)
 return x,y
for model in p['models']:
 train=model['train'];test=model['test'];assert not set(train)&set(test);assert len(train)==44
 for key in train:
  if key in stats:continue
  x,y=load(key);w=np.full(len(y),1/len(y))
  if y.any():w[y>0]=.5/y.sum();w[y==0]=.5/(len(y)-y.sum())
  stats[key]=(x.T@(w[:,None]*x),w@x,x.T@(w*y),float(w@y))
 second,mu,cross,ym=[sum(stats[k][j] for k in train)/len(train) for j in range(4)]
 scale=np.sqrt(np.maximum(np.diag(second)-mu*mu,0));scale[scale<1e-12]=1
 mat=(second-np.outer(mu,mu))/np.outer(scale,scale)+.01*np.eye(384);rhs=(cross-mu*ym)/scale;coef=np.linalg.solve(mat,rhs)
 err=float(np.max(np.abs(mat@coef-rhs)));assert err<1e-8
 checks.append(dict(category=model['category'],fold=model['fold'],arm=model['arm'],residual=err,source_normal=sum(not cases[k]['label'] for k in train),source_anomaly=sum(cases[k]['label'] for k in train)))
 current=[]
 for key in test:
  x,y=load(key);v=((x-mu)/scale)@coef+ym;r=cases[key]
  current.append(dict(category=r['category'],image=key,fold=r['fold'],arm=model['arm'],label=r['label'],persistent_miss=r['persistent_miss'],token_ap=float(average_precision_score(y,v)) if y.any() else None,token_auc=float(roc_auc_score(y,v)) if y.any() else None,score=float(np.sort(v)[-10:].mean()),maximum=float(v.max()),gt_maximum=float(v[y>0].max()) if y.any() else None))
 ns=[r for r in current if not r['label']]
 for r in current:
  if r['label']:r.update(normal_count=len(ns),image_cost=sum(n['score']>=r['score'] for n in ns)/len(ns),gt_cost=sum(n['maximum']>=r['gt_maximum'] for n in ns)/len(ns))
 rows+=current
 assert time.monotonic()-start<900
 print(json.dumps({'model':len(checks),'seconds':time.monotonic()-start}),flush=True)
summary=[]
for c in sorted({r['category'] for r in rows}):
 pair={a:{r['image']:r for r in rows if r['category']==c and r['arm']==a and r['label']} for a in ['target_normal','extra_source_normal']};assert pair['target_normal'].keys()==pair['extra_source_normal'].keys()
 gap=float(np.mean([r['token_ap']-pair['extra_source_normal'][k]['token_ap'] for k,r in pair['target_normal'].items()]))
 summary.append(dict(category=c,mean_ap_gap=gap,diagnostic_gap_present=gap>=.05,arms={a:{'mean_ap':float(np.mean([r['token_ap'] for r in rs.values()])),'image_cost_le10':sum(r['image_cost']<=.1 for r in rs.values()),'gt_cost_le10':sum(r['gt_cost']<=.1 for r in rs.values())} for a,rs in pair.items()}))
passed=sum(r['diagnostic_gap_present'] for r in summary)>=4 and min(r['mean_ap_gap'] for r in summary)>=-.02 and all(sum(r['arms']['target_normal'][k] for r in summary)>=sum(r['arms']['extra_source_normal'][k] for r in summary) for k in ['image_cost_le10','gt_cost_le10'])
result=dict(status='NORMAL_COUNTEREXAMPLE_DIAGNOSTIC_ONLY',protocol_sha256=sha(protocol),script_sha256=sha(__file__),elapsed_seconds=time.monotonic()-start,checks=checks,rows=rows,summaries=summary,gap_categories=sum(r['diagnostic_gap_present'] for r in summary),method_go=False,feasibility_gate_passed=passed)
with out.open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(summary),flush=True)
