"""Open image labels only after all structural candidate scores are sealed."""
from pathlib import Path
import json,hashlib,csv,math
import numpy as np
ROOT=Path(__file__).resolve().parent
SUB=Path.home()/'runs/hifusion_dualscale_memory_20261116/subspace'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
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
 q=s>t;fp=int((q&~y).sum());tp=int((q&y).sum())
 return {'threshold':float(t),'FP':fp,'TP':tp,'TN':int((~y).sum())-fp,'FN':int(y.sum())-tp,'fpr':fp/int((~y).sum()),'recall':tp/int(y.sum())}
def main():
 p=read(ROOT/'protocol.json');seal=read(ROOT/'score_seal.json');assert seal['protocol_sha256']==sha(ROOT/'protocol.json')
 for f,h in {**p['code_hashes'],**p['input_hashes'],**seal['files']}.items():assert sha(ROOT/f)==h,f
 lab={(r['class_name'],r['image'],r['condition']):bool(r['label']) for r in read(ROOT/'inputs/labels.json')}
 receipt=read(SUB/'controller_receipt.json') if (SUB/'controller_receipt.json').exists() else {};ready=receipt.get('status')=='COMPLETE' and 'memory_execution_plan_sha256' in receipt
 if ready:
  expected_plan=p['subspace_memory_plan_sha256'];assert receipt['memory_execution_plan_sha256']==expected_plan
  assert sha(SUB.parent/'subspace_memory_plan.json')==expected_plan
  subplan=read(SUB.parent/'subspace_memory_plan.json');preflight=read(SUB/'preflight.json');assert preflight['memory_execution_plan_sha256']==expected_plan and preflight['patched_extractor_sha256']==subplan['patched_extractor_sha256']
  assert sum(x['forward_views'] for x in receipt['cells'])==4248
  for x in receipt['cells']:
   c=x['cell'].rsplit('_s',1)[0];assert x['forward_views']=={'capsules':462,'chewinggum':452,'candle':502}[c]
   assert read(SUB/(x['cell']+'.json'))['preflight_sha256']==sha(SUB/'preflight.json')
  assert len(receipt['cells'])==9 and {x['cell'] for x in receipt['cells']}=={f'{c}_s{s}' for c in p['classes'] for s in p['seeds']}
  for x in receipt['cells']:assert sha(SUB/(x['cell']+'.json'))==x['sha256']
 cells=[];routing={};refs='AnomalyDINO_controlled','SubspaceAD','HiFusion','DetailRouteHi'
 for c in p['classes']:
  out=read(ROOT/f'{c}_scores.json');rows=out['rows'];routes=read(ROOT/f'{c}_routes.json');images=sorted({r['image'] for r in rows if r['group']=='test'});lookup={(r['image'],r['condition']):i for i,r in enumerate(rows)};routing[c]={}
  for seed in p['seeds']:
   ss=str(seed);csvrows=list(csv.DictReader(open(ROOT/'inputs'/c/f'subspace_{seed}_clean.csv')));sub={(('Normal' if Path(r['path']).parent.name=='good' else 'Anomaly'),Path(r['path']).name):r for r in csvrows};assert len(sub)==len(csvrows)==len(images)
   extended=None
   if ready:
    extended=read(SUB/f'{c}_s{seed}.json');assert extended['parity_pass'];expected={(r['image'],r['condition'],r['group']) for r in rows if r['group']=='normal_threshold' or (r['group']=='test' and r['condition']=='shift_12_m8')};actual={(r['image'],r['condition'],r['group']) for r in extended['rows'] if r['group']!='parity'}
    assert expected==actual and len(actual)==sum(r['group']!='parity' for r in extended['rows'])
    pr=[r for r in extended['rows'] if r['group']=='parity'];assert len(pr)==2
    for r in pr:
     old=float(sub[Path(r['image']).parent.name,Path(r['image']).name]['score']);assert abs(r['score']-old)<=1e-4+1e-5*abs(old)
   for co in p['conditions']:
    ids=[lookup[im,co] for im in images];y=np.array([lab[c,im,co] for im in images]);sv={a:np.array(v['scores'])[ids] for a,v in out['seeds'][ss]['arms'].items()};tau={a:v['threshold'] for a,v in out['seeds'][ss]['arms'].items()}
    if co=='clean':
     sr=[sub[Path(im).parent.name,Path(im).name] for im in images];assert all(bool(int(r['label']))==l for r,l in zip(sr,y));sv['SubspaceAD']=np.array([float(r['score']) for r in sr])
    if ready:
     cal=[r['score'] for r in extended['rows'] if r['group']=='normal_threshold'];assert len(cal)==50;tau['SubspaceAD']=float(np.sort(cal)[48])
     if co!='clean':
      vals={r['image']:r['score'] for r in extended['rows'] if r['group']=='test'};sv['SubspaceAD']=np.array([vals[im] for im in images])
    metrics={}
    for a,s in sv.items():
     assert np.isfinite(s).all();v={'auroc':auc(y,s),'fixed_fpr':{}}
     for alpha in [.01,.02,.05,.1]:
      k=math.floor(alpha*int((~y).sum())+1e-10);t=np.sort(s[~y])[::-1][k];v['fixed_fpr'][str(alpha)]=metric(y,s,t);assert v['fixed_fpr'][str(alpha)]['FP']<=k
     if a in tau:v['clean_calibrated']=metric(y,s,tau[a])
     metrics[a]=v
    for alpha in [.01,.02,.05,.1]:
     cand=sv['ContextRouteHi']>metrics['ContextRouteHi']['fixed_fpr'][str(alpha)]['threshold']
     for a,s in sv.items():
      pred=s>metrics[a]['fixed_fpr'][str(alpha)]['threshold'];metrics[a]['fixed_fpr'][str(alpha)].update(candidate_gained_tp=int((cand&~pred&y).sum()),candidate_lost_tp=int((~cand&pred&y).sum()))
    cells.append({'class':c,'seed':seed,'condition':co,'n_normal':int((~y).sum()),'n_anomaly':int(y.sum()),'arms':metrics})
    routing[c][f'{seed}/{co}']={}
    for key in ['context','detail']:
     rr=[routes[ss][i][key] for i in ids];chosen=np.array([r['chosen_source_indices'] for r in rr]);lift=np.array([r['mean_raw_distance_lift'] for r in rr]);routing[c][f'{seed}/{co}'][key]={'source_counts':np.bincount(chosen.ravel(),minlength=4).tolist(),'mean_cosine_margin':float(np.mean([r['cosine_margin'] for r in rr])),'mean_raw_lift_normal':float(lift[~y].mean()),'mean_raw_lift_anomaly':float(lift[y].mean())}
 summary={}
 for co in p['conditions']:
  selected=[x for x in cells if x['condition']==co];summary[co]={}
  for a in sorted(set.intersection(*(set(x['arms']) for x in selected))):
   metric_paths=[('auroc',),('fixed_fpr','0.05','recall'),('fixed_fpr','0.05','fpr')]
   if all('clean_calibrated' in x['arms'][a] for x in selected):metric_paths += [('clean_calibrated','recall'),('clean_calibrated','fpr')]
   summary[co][a]={}
   for path in metric_paths:
    vals=[]
    for seed in p['seeds']:
     arr=[]
     for x in selected:
      if x['seed']==seed:
       v=x['arms'][a]
       for key in path:v=v[key]
       arr.append(v)
     assert len(arr)==3;vals.append(float(np.mean(arr)))
    summary[co][a]['/'.join(path)]={'mean':float(np.mean(vals)),'seed_sample_std':float(np.std(vals,ddof=1)),'seed_values':dict(zip(map(str,p['seeds']),vals))}
 result={'status':'COMPLETE' if ready else 'CANDIDATE_COMPLETE_SUBSPACE_PENDING','summary':summary,'cells':cells,'routing_diagnostics':routing,'protocol_sha256':sha(ROOT/'protocol.json'),'score_seal_sha256':sha(ROOT/'score_seal.json'),'subspace_receipt_sha256':sha(SUB/'controller_receipt.json') if ready else None,'scope':'Exposed3class development; macro over classes then seeds. Controlled baseline square448 not official aspect geometry. Test-normal fixed-FPR only ROC diagnostic; seed std not a confidence interval. No pixel-performance claim.','selfcheck':'Every AUROC checked by rank and pairwise formulas'}
 (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'status':result['status'],'summary':summary}),flush=True)
if __name__=='__main__':main()
