"""Equal-FPR and independently clean-normal calibrated image-level diagnostics."""
from score import *
import csv, math

def metric(y,s,t):
 q=s>t;fp=int((q&~y).sum());tp=int((q&y).sum())
 return {'threshold':float(t),'FP':fp,'TP':tp,'TN':int((~y).sum())-fp,'FN':int(y.sum())-tp,'fpr':float(fp/(~y).sum()),'recall':float(tp/y.sum())}
def cap(y,s,alpha):return float(np.sort(s[~y])[::-1][math.floor(alpha*(~y).sum()+1e-10)])
def subkey(path):
 p=Path(path);return ('Anomaly' if p.parent.name=='bad' else 'Normal',p.name)
def main():
 p=read(ROOT/'protocol.json');seal=read(ROOT/'score_seal.json');assert seal['protocol_sha256']==sha(ROOT/'protocol.json')
 for f,h in seal['files'].items():assert sha(ROOT/f)==h
 for f,h in p['inputs'].items():assert sha(ROOT/f)==h
 for f,h in p['code_hashes'].items():assert sha(ROOT/f)==h
 receipt_path=ROOT/'subspace/controller_receipt.json';receipt=read(receipt_path) if receipt_path.exists() else {}
 ready=receipt.get('status')=='COMPLETE'
 if ready:
  assert {x['cell'] for x in receipt['cells']}=={f'{c}_s{s}' for c in p['classes'] for s in p['seeds']}
  assert len(receipt['cells'])==9
  for x in receipt['cells']:assert sha(ROOT/'subspace'/(x['cell']+'.json'))==x['sha256']
 labels={(r['class_name'],r['image'],r['condition']):bool(r['label']) for r in read(ROOT/'inputs/labels.json')}
 cells=[];data={};subcomplete=True
 for c in p['classes']:
  v=read(ROOT/f'{c}_scores.json');rows=v['rows'];images=sorted({r['image'] for r in rows if r['group']=='test'});lookup={(r['image'],r['condition']):i for i,r in enumerate(rows)}
  for cond in p['conditions']:
   ids=[lookup[im,cond] for im in images];y=np.array([labels[c,im,cond] for im in images]);data[c,cond]={'y':y,'arms':{}}
   for seed in p['seeds']:
    armvals={a:np.array(x['scores'])[ids] for a,x in v['seeds'][str(seed)]['arms'].items()};taus={a:x['threshold'] for a,x in v['seeds'][str(seed)]['arms'].items()}
    clean=list(csv.DictReader(open(ROOT/'inputs'/c/f'subspace_{seed}_clean.csv')));sub={subkey(r['path']):float(r['score']) for r in clean}
    extra=ROOT/'subspace'/f'{c}_s{seed}.json'
    if cond=='clean':armvals['SubspaceAD']=np.array([sub[(Path(im).parent.name,Path(im).name)] for im in images])
    if ready:
     e=read(extra);assert e['parity_pass']
     expected={(r['image'],r['condition'],r['group']) for r in rows if r['group']=='normal_threshold' or (r['group']=='test' and r['condition']=='shift_12_m8')}
     actual={(r['image'],r['condition'],r['group']) for r in e['rows'] if r['group']!='parity'}
     assert actual==expected and len(actual)==sum(r['group']!='parity' for r in e['rows'])
     parity=[r for r in e['rows'] if r['group']=='parity'];assert len(parity)==2
     for r in parity:
      old=sub[(Path(r['image']).parent.name,Path(r['image']).name)];assert abs(r['score']-old)<=1e-4+1e-5*abs(old)
     ss={(r['image'],r['condition']):r['score'] for r in e['rows']};cal=[r['score'] for r in e['rows'] if r['group']=='normal_threshold'];assert len(cal)==50;taus['SubspaceAD']=float(np.sort(cal)[48])
     if cond!='clean':armvals['SubspaceAD']=np.array([ss[im,cond] for im in images])
    else:subcomplete=False
    for a,s in armvals.items():
     assert np.isfinite(s).all();data[c,cond]['arms'].setdefault(a,[]).append(s)
    for alpha in [.01,.02,.05,.1]:
     armmetrics={a:metric(y,s,cap(y,s,alpha)) for a,s in armvals.items()};pred=armvals['DualScale']>armmetrics['DualScale']['threshold']
     for a,s in armvals.items():
      other=s>armmetrics[a]['threshold'];armmetrics[a]['candidate_gained_tp']=int((pred&~other&y).sum());armmetrics[a]['candidate_lost_tp']=int((~pred&other&y).sum())
     cells.append({'class':c,'seed':seed,'condition':cond,'nominal_fpr':alpha,'arms':armmetrics})
    cells.append({'class':c,'seed':seed,'condition':cond,'nominal_fpr':'clean_calibrated','arms':{a:metric(y,s,taus[a]) for a,s in armvals.items() if a in taus}})
 summary={}
 for cond in p['conditions']:
  summary[cond]={}
  for alpha in [.01,.02,.05,.1,'clean_calibrated']:
   selected=[x for x in cells if x['condition']==cond and x['nominal_fpr']==alpha];arms=sorted(set.union(*(set(x['arms']) for x in selected)));summary[cond][str(alpha)]={}
   for a in arms:
    aa=[x['arms'][a] for x in selected if a in x['arms']];assert len(aa)==9
    summary[cond][str(alpha)][a]={k:float(np.mean([x[k] for x in aa])) for k in ['fpr','recall']}
 # Paired image bootstrap shared across seeds/methods/conditions within fixed classes.
 rng=np.random.default_rng(20261116);B=2000;boot={co:{} for co in p['conditions']}
 for c in p['classes']:
  y=data[c,'clean']['y'];neg=np.flatnonzero(~y);pos=np.flatnonzero(y);nn=rng.choice(neg,(B,len(neg)));pp=rng.choice(pos,(B,len(pos)));k=math.floor(.05*len(neg)+1e-10)
  for co in p['conditions']:
   for a,seeds in data[c,co]['arms'].items():
    if a not in boot[co]:boot[co][a]=np.zeros(B)
    for s in seeds:
     threshold=np.partition(s[nn],len(neg)-k-1,axis=1)[:,len(neg)-k-1];boot[co][a]+=(s[pp]>threshold[:,None]).mean(axis=1)/9
 ci={co:{a:(np.quantile(v['DualScale']-arr,[.025,.975])*100).tolist() for a,arr in v.items() if a!='DualScale'} for co,v in boot.items()}
 save(ROOT/'results.json',{'status':'COMPLETE' if subcomplete else 'CANDIDATE_COMPLETE_SUBSPACE_SHIFT_PENDING','summary':summary,'cells':cells,'paired_bootstrap_candidate_minus_comparator_pp':ci,'protocol_sha256':sha(ROOT/'protocol.json'),'score_seal_sha256':sha(ROOT/'score_seal.json'),'note':'Exploratory exposed development. Test-normal thresholds only ROC diagnostics. Controlled baseline uses square448, not official aspect ratio. Image scores only; no localization claim.'})
 for co in summary:
  for a,x in summary[co]['0.05'].items():print(co,a,{k:round(v*100,3) for k,v in x.items()})
 print('SUBSPACE_COMPLETE',subcomplete)
if __name__=='__main__':main()
