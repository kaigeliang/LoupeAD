"""Image evaluation after matched-budget score seal; labels never tune method."""
import os,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
root=Path(__file__).resolve().parent;sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';mf=root/'course_manifest.json';assert sha(mf)==expected;m=json.loads(mf.read_text());source=root/'hifusion_matched_budget';seal=json.loads((source/'seal.json').read_text());assert seal['status']=='SCORES_SEALED' and seal['manifest_sha256']==expected and len(seal['cells'])==144 and seal['protocol_sha256']==sha(source/'protocol.json')
full=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'));assert sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';labels={r['image']:bool(r['label']) for r in json.loads(full.read_text())['samples']};cells=[]
for c,v in m['classes'].items():
 y=np.array([labels[x] for x in v['test']],dtype=bool);assert y.any() and (~y).any()
 for s in m['seeds']:
  for k in m['shots']:
   key=f'{c}_s{s}_k{k}';p=source/(key+'.npz');meta=json.loads((source/(key+'.json')).read_text());assert sha(p)==meta['scores_sha256'] and meta['manifest_sha256']==expected;z=np.load(p,allow_pickle=False);assert z['ids'].tolist()==v['seeds'][str(s)][str(k)]['calibration']+v['test'];scores=z['scores'];assert np.isfinite(scores).all();test=scores[20:];t=float(np.quantile(scores[:20],.95,method='linear'));pred=test>t;au=float(roc_auc_score(y,test));pos=test[y];neg=test[~y];pair=float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)));assert abs(au-pair)<1e-12
   cells.append({'class':c,'seed':s,'k':k,'image_auroc':au,'image_ap':float(average_precision_score(y,test)),'threshold':t,'tp':int((pred&y).sum()),'fp':int((pred&~y).sum()),'positives':int(y.sum()),'negatives':int((~y).sum())})
summary={};groups={'visa12':set(m['classes']),'course6':{'candle','capsules','cashew','chewinggum','fryum','pipe_fryum'}}
for group,names in groups.items():
 summary[group]={}
 for k in m['shots']:
  summary[group][str(k)]={}
  for f in ('image_auroc','image_ap','recall','fpr'):
   vals=[]
   for s in m['seeds']:
    xs=[x for x in cells if x['class'] in names and x['seed']==s and x['k']==k];assert len(xs)==len(names);vals.append(float(np.mean([x['tp']/x['positives'] if f=='recall' else x['fp']/x['negatives'] if f=='fpr' else x[f] for x in xs])))
   summary[group][str(k)][f]={'mean':float(np.mean(vals)),'std_sample':float(np.std(vals,ddof=1)),'seeds':vals}
dest=source/'image_results.json';assert not dest.exists();dest.write_text(json.dumps({'status':'COMPLETE_SELF_CHECKED_NOT_INDEPENDENT_REPLAY','manifest_sha256':expected,'score_seal_sha256':sha(source/'seal.json'),'threshold':'q95 normal20 linear strict >','summary':summary,'cells':cells},indent=2)+'\n');print('MATCHED_IMAGE_COMPLETE',json.dumps(summary),flush=True)
