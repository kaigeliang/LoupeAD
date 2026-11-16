"""Full-cohort matched image metrics, opened after both score seals."""
from prepare import ROOT,read,save,sha
import csv,math
from pathlib import Path
import numpy as np

def auc(y,s):
 d=s[y,None]-s[None,~y];value=float(((d>0).sum()+.5*(d==0).sum())/d.size)
 order=np.argsort(s);r=np.empty(len(s));i=0
 while i<len(s):
  j=i+1
  while j<len(s) and s[order[j]]==s[order[i]]:j+=1
  r[order[i:j]]=(i+1+j)/2;i=j
 n=int(y.sum());rank=(r[y].sum()-n*(n+1)/2)/(n*(~y).sum());assert abs(rank-value)<1e-12
 return value

def metric(y,s,t):
 pred=s>t;fp=int((pred&~y).sum());tp=int((pred&y).sum())
 return dict(threshold=float(t),FP=fp,TP=tp,TN=int((~y).sum())-fp,FN=int(y.sum())-tp,fpr=fp/int((~y).sum()),recall=tp/int(y.sum()))

def main():
 p=read(ROOT/'protocol.json');small=read(ROOT/'small_seal.json');sub=read(ROOT/'subspace_seal.json')
 for seal in (small,sub):assert seal['status']=='SEALED' and seal['protocol_sha256']==sha(ROOT/'protocol.json')
 for f,h in {**p['code_hashes'],**p['input_hashes'],**small['files']}.items():assert sha(ROOT/f)==h,f
 assert len(sub['cells'])==72 and {x['cell'] for x in sub['cells']}=={f'{c}_k{k}_s{s}' for c in p['classes'] for k in p['shots'] for s in p['seeds']}
 assert sub['new_forward_views']==p['subspace_forward_views'] and small['forward_views']==p['small_forward_views']
 for seal in (small,sub):assert seal['preflight_sha256']==sha(ROOT/'preflight.json')
 for x in sub['cells']:assert sha(ROOT/'subspace'/f"{x['cell']}.json")==x['sha256']
 labels={r['image']:bool(r['label']) for r in read(ROOT/'inputs/full_manifest.json')['samples']};cells=[]
 for c in p['classes']:
  out=read(ROOT/f'{c}_scores.json');rows=out['rows'];images=sorted(r['image'] for r in rows if r['group']=='test' and r['condition']=='clean');lookup={(r['image'],r['condition']):i for i,r in enumerate(rows)}
  assert len(lookup)==len(rows)
  y=np.array([labels[im] for im in images])
  for k in (1,4):
   for seed in p['seeds']:
    arms=out['shots'][str(k)][str(seed)]['arms'];ext=read(ROOT/'subspace'/f'{c}_k{k}_s{seed}.json');sr={(r['image'],r['condition']):float(r['score']) for r in ext['rows'] if r['group']!='parity'}
    assert len(sr)==sum(r['group']!='parity' for r in ext['rows'])
    parities=[r for r in ext['rows'] if r['group']=='parity'];assert len(parities)==(2 if k==4 else 0)
    assert len({r['image'] for r in parities})==len(parities) and all(r['condition']=='clean' and not labels[r['image']] for r in parities)
    expected_groups={(r['image'],r['condition'],r['group']) for r in rows if r['group']=='normal_threshold' or (r['group']=='test' and (k==1 or r['condition']!='clean'))}
    assert {(r['image'],r['condition'],r['group']) for r in ext['rows'] if r['group']!='parity'}==expected_groups
    expected={(r['image'],r['condition']) for r in rows if r['group']=='normal_threshold' or (r['group']=='test' and (k==1 or r['condition']!='clean'))};assert set(sr)==expected
    if k==4:
     original=list(csv.DictReader(open(ROOT/'inputs'/c/f'subspace_{seed}_clean.csv')));mp={(Path(r['path']).parent.name,Path(r['path']).name):r for r in original};assert len(original)==len(images)==len(mp)
     for im in images:
      row=mp[('bad' if labels[im] else 'good',Path(im).name)];assert bool(int(row['label']))==labels[im];sr[im,'clean']=float(row['score'])
     for r in ext['rows']:
      if r['group']=='parity':assert abs(r['score']-sr[r['image'],'clean'])<=1e-4+1e-5*abs(sr[r['image'],'clean'])
    cal=[r['score'] for r in ext['rows'] if r['group']=='normal_threshold'];assert len(cal)==50
    for co in p['conditions']:
     ids=[lookup[im,co] for im in images];scores={a:np.array(v['scores'])[ids] for a,v in arms.items()};scores['SubspaceAD']=np.array([sr[im,co] for im in images]);thresholds={a:v['threshold'] for a,v in arms.items()};thresholds['SubspaceAD']=float(np.sort(cal)[48]);metrics={}
     if k==1:assert np.array_equal(scores['HiFusion'],scores['ContextRouteHi'])
     for a,s in scores.items():
      assert np.isfinite(s).all();v=dict(auroc=auc(y,s),fixed_fpr={},clean_calibrated=metric(y,s,thresholds[a]))
      for alpha in (.01,.02,.05,.1):
       cap=math.floor(alpha*int((~y).sum())+1e-10);t=np.sort(s[~y])[::-1][cap];v['fixed_fpr'][str(alpha)]=metric(y,s,t);assert v['fixed_fpr'][str(alpha)]['FP']<=cap
      metrics[a]=v
     cells.append(dict(class_name=c,k=k,seed=seed,condition=co,n_normal=int((~y).sum()),n_anomaly=int(y.sum()),arms=metrics))
 summary={}
 for k in (1,4):
  summary[str(k)]={}
  for co in p['conditions']:
   summary[str(k)][co]={}
   for a in p['arms']:
    dest={}
    for path in [('auroc',),('fixed_fpr','0.05','recall'),('fixed_fpr','0.05','fpr'),('clean_calibrated','recall'),('clean_calibrated','fpr')]:
     sv=[]
     for seed in p['seeds']:
      selected=[x for x in cells if x['k']==k and x['seed']==seed and x['condition']==co];assert len(selected)==12;vals=[]
      for x in selected:
       v=x['arms'][a]
       for key in path:v=v[key]
       vals.append(v)
      sv.append(float(np.mean(vals)))
     dest['/'.join(path)]=dict(mean=float(np.mean(sv)),seed_sample_std=float(np.std(sv,ddof=1)),seed_values=dict(zip(map(str,p['seeds']),sv)))
    summary[str(k)][co][a]=dest
 assert len(cells)==144
 save(ROOT/'results.json',dict(status='COMPLETE_REVIEW_REQUIRED',summary=summary,cells=cells,protocol_sha256=sha(ROOT/'protocol.json'),small_seal_sha256=sha(ROOT/'small_seal.json'),subspace_seal_sha256=sha(ROOT/'subspace_seal.json'),scope=p['limitations']));print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
