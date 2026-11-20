"""Labelled evaluation after native-grid AnomalyDINO scoring has sealed."""
import os,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
root=Path(__file__).resolve().parent;manifest=root/'course_manifest.json';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();expect='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';assert sha(manifest)==expect
m=json.loads(manifest.read_text());source=root/'anomalydino_native';seal=json.loads((source/'complete.json').read_text());assert seal['status']=='SCORES_COMPLETE' and seal['manifest_sha256']==expect
full=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'));assert sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';labels={r['image']:bool(r['label']) for r in json.loads(full.read_text())['samples']};cells=[];hashes={}
for c,v in m['classes'].items():
 folder=source/c;index=json.loads((folder/'index.json').read_text());cal=v['seeds']['0']['1']['calibration'];ids=cal+v['test'];assert index['query_images']==ids and index['calibration_count']==20;allscore=[]
 for im in ids:
  key=hashlib.sha256(im.encode()).hexdigest()[:20];p=folder/(key+'.npz');z=np.load(p,allow_pickle=False);assert z['image'].item()==im and z['scores'].shape==(3,4) and z['native'].shape[:2]==(3,4) and np.isfinite(z['scores']).all();allscore.append(z['scores']);hashes[str(p.relative_to(source))]=sha(p)
 arr=np.stack(allscore);y=np.array([labels[x] for x in v['test']],dtype=bool);assert y.any() and (~y).any()
 for si,seed in enumerate(m['seeds']):
  for ki,k in enumerate(m['shots']):
   s=arr[20:,si,ki];calibration=arr[:20,si,ki];threshold=float(np.quantile(calibration,.95,method='linear'));pred=s>threshold;auroc=float(roc_auc_score(y,s));pos=s[y];neg=s[~y];pair=float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)));assert abs(auroc-pair)<1e-12
   cells.append({'class':c,'seed':seed,'k':k,'image_auroc':auroc,'image_ap':float(average_precision_score(y,s)),'threshold':threshold,'tp':int((pred&y).sum()),'fp':int((pred&~y).sum()),'positives':int(y.sum()),'negatives':int((~y).sum())})
summary={}
for k in m['shots']:
 summary[str(k)]={}
 for field in ('image_auroc','image_ap','recall','fpr'):
  vals=[]
  for seed in m['seeds']:
   xs=[r for r in cells if r['seed']==seed and r['k']==k];assert len(xs)==12;vals.append(float(np.mean([r['tp']/r['positives'] if field=='recall' else r['fp']/r['negatives'] if field=='fpr' else r[field] for r in xs])))
  summary[str(k)][field]={'mean':float(np.mean(vals)),'std_sample':float(np.std(vals,ddof=1)),'seeds':vals}
assert len(cells)==144;dest=root/'anomalydino_native_image_results.json';assert not dest.exists();dest.write_text(json.dumps({'status':'COMPLETE_SELF_CHECKED_NOT_INDEPENDENT_MODEL_REPLAY','manifest_sha256':expect,'threshold':'normal20 q95 numpy linear, strict greater','summary':summary,'cells':cells,'score_file_hashes':hashes},indent=2)+'\n');print(json.dumps(summary),flush=True)
