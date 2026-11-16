#!/usr/bin/env python3
"""Sealed-score, post-hoc equal-FPR analysis. CPU only; no model imports."""
from pathlib import Path
import json,hashlib,math
import numpy as np
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'p3_crop_boundary_v1/evidence/crop6_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fixed_cap(y,s,alpha):
 neg=np.asarray(s)[~y];k=math.floor(alpha*len(neg)+1e-10);tau=float(np.sort(neg)[::-1][k]);pred=np.asarray(s)>tau
 fp=int((pred&~y).sum());tp=int((pred&y).sum());assert fp<=k
 return {'threshold':tau,'FP':fp,'TP':tp,'TN':int((~y).sum())-fp,'FN':int(y.sum())-tp,'fpr':fp/len(neg),'recall':tp/int(y.sum()),'permitted_fp':k,'boundary_normal_tie':bool(k>0 and np.sort(neg)[::-1][k-1]==tau),'pred':pred}
def selftest():
 rng=np.random.default_rng(17)
 for _ in range(80):
  y=np.array([0]*10+[1]*15,bool);s=rng.integers(0,8,len(y)).astype(float)
  for a in (.01,.02,.05,.1,.2):
   got=fixed_cap(y,s,a);opt=max(int(((s>t)&y).sum()) for t in np.r_[np.inf,np.unique(s)] if int(((s>t)&~y).sum())<=math.floor(a*10+1e-10))
   assert got['TP']==opt
 return 'PASS'
def main():
 plan=read(ROOT/'equal_fpr_plan.json');seal=read(ROOT/'score_seal.json');protocol=read(ROOT/'protocol.json');classes=plan['classes'];seeds=plan['seeds'];conds=plan['conditions'];arms=plan['arms'];alphas=sorted(plan['sensitivity_nominal_fpr']+[plan['primary_nominal_fpr']]);unit=selftest()
 gtindex=read(OLD/'evaluation/index.json');assert sha(OLD/'evaluation/index.json')==protocol['evaluation_hashes']['evaluation/index.json'];labels={(r['class_name'],r['image'],r['condition']):bool(r['label']) for r in gtindex};datasets={};pins={}
 for c in classes:
  for f in ['index.json','scores.json']:
   path=ROOT/c/f;assert sha(path)==seal['files'][f'{c}/{f}'];pins[f'{c}/{f}']=sha(path)
  new=read(ROOT/c/'scores.json');ix=read(ROOT/c/'index.json');rows=ix['rows'];selected=ix['source_indices'];images=sorted({r['image'] for r in rows if r['group']=='test'});look={(r['image'],r['condition']):i for i,r in enumerate(rows)}
  y=np.array([labels[c,im,conds[0]] for im in images]);assert all(labels[c,im,co]==labels[c,im,conds[0]] for co in conds for im in images)
  mat=np.zeros((len(conds),len(arms),len(seeds),len(images)))
  for si,seed in enumerate(seeds):
   d=OLD/'groups'/f'{c}_s{seed}';receipt=read(d/'score_receipt.json');assert sha(d/'score_receipt.json')==protocol['group_receipts'][f'{c}_s{seed}'];assert sha(d/'scores.json')==receipt['artifacts']['scores.json'];baseline=read(d/'scores.json');pins[f'baseline/{c}_s{seed}/scores.json']=sha(d/'scores.json')
   for ci,co in enumerate(conds):
    for j,im in enumerate(images):
     k=look[im,co];old=baseline[selected[k]];assert (old['image'],old['condition'])==(im,co)
     for ai,a in enumerate(arms):mat[ci,ai,si,j]=new[str(seed)][a]['scores'][k] if a.startswith('Context') else old['scores']['W_same_readout' if a=='Whole' else a]
  datasets[c]={'images':images,'labels':y,'scores':mat}
 cells=[]
 for c,data in datasets.items():
  y=data['labels'];mat=data['scores']
  for ci,co in enumerate(conds):
   for si,seed in enumerate(seeds):
    for alpha in alphas:
     vals={a:fixed_cap(y,mat[ci,ai,si],alpha) for ai,a in enumerate(arms)};ref=vals['HiFusion']['pred']
     for a,v in vals.items():
      pr=v.pop('pred');v['gained_tp_vs_HiFusion']=int((pr&~ref&y).sum());v['lost_tp_vs_HiFusion']=int((~pr&ref&y).sum())
     cells.append({'class':c,'condition':co,'seed':seed,'nominal_fpr':alpha,'n_normal':int((~y).sum()),'n_anomaly':int(y.sum()),'arms':vals})
 summary={co:{} for co in conds}
 for co in conds:
  for alpha in alphas:
   cs=[c for c in cells if c['condition']==co and c['nominal_fpr']==alpha];summary[co][str(alpha)]={}
   for a in arms:
    summary[co][str(alpha)][a]={k:float(np.mean([c['arms'][a][k] for c in cs])) for k in ('fpr','recall')}
    summary[co][str(alpha)][a].update({k:int(sum(c['arms'][a][k] for c in cs)) for k in ('FP','TP','gained_tp_vs_HiFusion','lost_tp_vs_HiFusion')})
 # Paired bootstrap: original image identity, rather than class×seed records, is the resampling unit.
 rng=np.random.default_rng(20261116);B=2000;boot=np.zeros((len(conds),len(arms),B));alpha=plan['primary_nominal_fpr']
 for c,data in datasets.items():
  y=data['labels'];neg=np.flatnonzero(~y);pos=np.flatnonzero(y);ni=rng.choice(neg,(B,len(neg)),replace=True);pi=rng.choice(pos,(B,len(pos)),replace=True);k=math.floor(alpha*len(neg)+1e-10)
  for ci,co in enumerate(conds):
   for ai,a in enumerate(arms):
    for si,seed in enumerate(seeds):
     s=data['scores'][ci,ai,si];t=np.partition(s[ni],len(neg)-k-1,axis=1)[:,len(neg)-k-1];boot[ci,ai]+=(s[pi]>t[:,None]).mean(axis=1)/(len(classes)*len(seeds))
 intervals={}
 for ci,co in enumerate(conds):
  intervals[co]={}
  for ai,a in enumerate(arms):
   delta=boot[ci,ai]-boot[ci,arms.index('HiFusion')];lo,hi=np.quantile(delta,[.025,.975]);intervals[co][a]={'delta_recall_95_percentile':[float(lo),float(hi)],'bootstrap_mean_delta':float(delta.mean())}
 out={'scope':plan['scope'],'selftest':unit,'primary_nominal_fpr':alpha,'summary':summary,'primary_paired_bootstrap':intervals,'cells':cells,'unique_test_images':sum(len(x['images']) for x in datasets.values()),'new_model_forwards':0,'training_updates':0,'source_hashes':pins,'score_seal_sha256':sha(ROOT/'score_seal.json'),'plan_sha256':sha(ROOT/'equal_fpr_plan.json'),'script_sha256':sha(Path(__file__))}
 (ROOT/'equal_fpr_results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 for co in conds:
  for alpha,v in summary[co].items():print(co,alpha,{a:{k:round(x[k]*100,3) for k in ('fpr','recall')} for a,x in v.items()})
 print('BOOTSTRAP',json.dumps(intervals))
if __name__=='__main__':main()
