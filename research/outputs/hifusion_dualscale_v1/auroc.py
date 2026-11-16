"""Threshold-free Image AUROC on sealed, matched image scores. No new inference."""
from pathlib import Path
import json, csv, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def auc(y,s):
 y=np.asarray(y,bool);s=np.asarray(s,float);assert y.any() and (~y).any() and np.isfinite(s).all()
 order=np.argsort(s,kind='stable');ranks=np.zeros(len(s),float);i=0
 while i<len(s):
  j=i+1
  while j<len(s) and s[order[j]]==s[order[i]]:j+=1
  ranks[order[i:j]]=(i+1+j)/2;i=j
 n=int(y.sum());m=int((~y).sum());v=(ranks[y].sum()-n*(n+1)/2)/(n*m)
 # Independently formulated positive-negative pair comparison, including half credit for ties.
 d=s[y,None]-s[None,~y];check=float((np.sum(d>0)+.5*np.sum(d==0))/d.size)
 assert abs(v-check)<1e-12
 return float(v),abs(v-check)
def main():
 p=read(ROOT/'protocol.json');seal=read(ROOT/'score_seal.json');assert sha(ROOT/'protocol.json')==seal['protocol_sha256'];pins={}
 for f,h in {**p['inputs'],**seal['files']}.items():assert sha(ROOT/f)==h; pins[f]=h
 labels={(x['class_name'],x['image'],x['condition']):bool(x['label']) for x in read(ROOT/'inputs/labels.json')}
 receipt_path=ROOT/'subspace/controller_receipt.json';receipt=read(receipt_path) if receipt_path.exists() else {};ready=receipt.get('status')=='COMPLETE'
 if ready:
  assert len(receipt['cells'])==9 and {x['cell'] for x in receipt['cells']}=={f'{c}_s{s}' for c in p['classes'] for s in p['seeds']}
  for x in receipt['cells']:
   f='subspace/'+x['cell']+'.json';assert sha(ROOT/f)==x['sha256'];pins[f]=x['sha256']
 cells=[];maxerr=0
 for c in p['classes']:
  v=read(ROOT/f'{c}_scores.json');rows=v['rows'];images=sorted({r['image'] for r in rows if r['group']=='test'});look={(r['image'],r['condition']):i for i,r in enumerate(rows)}
  for seed in p['seeds']:
   raw=list(csv.DictReader(open(ROOT/'inputs'/c/f'subspace_{seed}_clean.csv')))
   sub={(('Anomaly' if Path(r['path']).parent.name=='bad' else 'Normal'),Path(r['path']).name):r for r in raw}
   assert len(raw)==len(sub)==len(images)
   for co in p['conditions']:
    ids=[look[im,co] for im in images];y=np.array([labels[c,im,co] for im in images]);scores={a:np.asarray(z['scores'])[ids] for a,z in v['seeds'][str(seed)]['arms'].items()}
    if co=='clean':
     rr=[sub[Path(im).parent.name,Path(im).name] for im in images];assert all(bool(int(r['label']))==b for r,b in zip(rr,y));scores['SubspaceAD']=np.array([float(r['score']) for r in rr])
    elif ready:
     e=read(ROOT/'subspace'/f'{c}_s{seed}.json');assert e['parity_pass'];rr=[r for r in e['rows'] if r['group']=='test'];assert len(rr)==len(images) and {r['image'] for r in rr}==set(images) and all(r['condition']==co for r in rr)
     for r in e['rows']:
      if r['group']=='parity':
       ref=float(sub[Path(r['image']).parent.name,Path(r['image']).name]['score']);assert abs(r['score']-ref)<=1e-4+1e-5*abs(ref)
     values={r['image']:r['score'] for r in rr};scores['SubspaceAD']=np.array([values[im] for im in images])
    for a,s in scores.items():
     val,err=auc(y,s);maxerr=max(maxerr,err);cells.append({'class':c,'seed':seed,'condition':co,'arm':a,'n_normal':int((~y).sum()),'n_anomaly':int(y.sum()),'auroc':val})
 summary={};perclass={}
 for co in p['conditions']:
  summary[co]={};perclass[co]={}
  for a in sorted({x['arm'] for x in cells if x['condition']==co}):
   vals=[x for x in cells if x['condition']==co and x['arm']==a];assert len(vals)==9
   seedmacro=[float(np.mean([x['auroc'] for x in vals if x['seed']==s])) for s in p['seeds']]
   summary[co][a]={'mean':float(np.mean(seedmacro)),'seed_sample_std':float(np.std(seedmacro,ddof=1)),'seed_macros':dict(zip(map(str,p['seeds']),seedmacro))}
   perclass[co][a]={c:float(np.mean([x['auroc'] for x in vals if x['class']==c])) for c in p['classes']}
 result={'scope':'Same3classes,3seeds,K4; class macro per seed then mean/sample std across seeds. Exposed development, not independent confirmation. No threshold selection.','status':'COMPLETE' if ready else 'SUBSPACE_SHIFT_PENDING','summary':summary,'per_class':perclass,'cells':cells,'audit':{'type':'A self-check: rank formula versus direct positive-negative pairs, not independent agent audit','cells':len(cells),'max_abs_error':maxerr,'input_hashes_verified':len(pins)},'source_hashes':pins,'protocol_sha256':sha(ROOT/'protocol.json'),'script_sha256':sha(Path(__file__)),'new_forwards':0}
 (ROOT/'auroc_results.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({'summary':summary,'per_class':perclass,'audit':result['audit']},indent=2))
if __name__=='__main__':main()
