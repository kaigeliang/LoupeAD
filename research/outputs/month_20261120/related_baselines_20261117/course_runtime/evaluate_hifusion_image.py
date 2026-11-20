"""Fixed post-seal image metrics for HiFusion and branch controls."""
import os,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
root=Path(__file__).resolve().parent;manifest=root/'course_manifest.json';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';assert sha(manifest)==expected;m=json.loads(manifest.read_text());source=root/'hifusion_scores';seal=json.loads((source/'seal.json').read_text());assert seal['status']=='SCORES_SEALED' and seal['manifest_sha256']==expected and len(seal['cells'])==144
full=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'));assert sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';labels={r['image']:bool(r['label']) for r in json.loads(full.read_text())['samples']};arms=('WholeTop1','WholeSame','HiCrop','LoFusion','HiFusion','HiFusionMax');cells=[]
for c,v in m['classes'].items():
 y=np.array([labels[x] for x in v['test']],dtype=bool)
 for seed in m['seeds']:
  for k in m['shots']:
   p=source/f'{c}_s{seed}_k{k}.npz';meta=json.loads((source/f'{c}_s{seed}_k{k}.json').read_text());assert sha(p)==meta['scores_sha256'];z=np.load(p,allow_pickle=False);assert z['ids'].tolist()==v['seeds'][str(seed)][str(k)]['calibration']+v['test'];out={}
   for a in arms:
    score=z[a];assert np.isfinite(score).all();s=score[20:];t=float(np.quantile(score[:20],.95,method='linear'));pred=s>t;au=float(roc_auc_score(y,s));pos=s[y];neg=s[~y];exact=float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)));assert abs(au-exact)<1e-12;out[a]={'image_auroc':au,'image_ap':float(average_precision_score(y,s)),'threshold':t,'tp':int((pred&y).sum()),'fp':int((pred&~y).sum()),'positives':int(y.sum()),'negatives':int((~y).sum())}
   cells.append({'class':c,'seed':seed,'k':k,'arms':out})
summary={}
for k in m['shots']:
 summary[str(k)]={}
 for a in arms:
  summary[str(k)][a]={}
  for f in ('image_auroc','image_ap','recall','fpr'):
   vals=[]
   for seed in m['seeds']:
    xs=[x['arms'][a] for x in cells if x['seed']==seed and x['k']==k];assert len(xs)==12;vals.append(float(np.mean([x['tp']/x['positives'] if f=='recall' else x['fp']/x['negatives'] if f=='fpr' else x[f] for x in xs])))
   summary[str(k)][a][f]={'mean':float(np.mean(vals)),'std_sample':float(np.std(vals,ddof=1)),'seeds':vals}
assert len(cells)==144;dest=root/'hifusion_image_results.json';assert not dest.exists();dest.write_text(json.dumps({'status':'COMPLETE_SELF_CHECKED_NOT_INDEPENDENT_MODEL_REPLAY','manifest_sha256':expected,'score_seal_sha256':sha(source/'seal.json'),'threshold':'q95 normal20 linear strict >','summary':summary,'cells':cells},indent=2)+'\n');print('HF_IMAGE_COMPLETE',json.dumps(summary),flush=True)
