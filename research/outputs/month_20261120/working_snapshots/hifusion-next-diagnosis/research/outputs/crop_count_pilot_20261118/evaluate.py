import json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score
P=Path(__file__).resolve().parent
B=Path.home()/'runs/visa12_shot_comparison_20261116/source/assets/rgb'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
seal=json.loads((P/'seal.json').read_text()); assert seal['status']=='SEALED'
for name,digest in seal['hashes'].items(): assert sha(P/name)==digest,name
out={}
for c in ('candle','pipe_fryum'):
 data=json.loads((P/f'{c}_scores.json').read_text()); rows=[r for r in data['rows'] if r['group']=='test']; labels=np.array(['/Anomaly/' in r['image'] for r in rows],dtype=bool); assert labels.any() and (~labels).any()
 masks=[]
 for r,y in zip(rows,labels):
  if y:
   p=B/r['image'].replace('/Images/Anomaly/','/Masks/Anomaly/');p=p.with_suffix('.png'); assert p.exists(),str(p)
   with Image.open(p) as im: mask=np.asarray(im.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
  else:mask=np.zeros((448,448),bool)
  assert not y or mask.any(), r['image']
  masks.append(mask)
 maps=np.load(P/f'{c}_test_maps.npy',mmap_mode='r');out[c]={}
 for si,seed in enumerate((17,29,43)):
  out[c][str(seed)]={}
  for ai,n in enumerate((4,9)):
   arm=data['arms'][str(seed)][str(n)];scores=np.asarray(arm['scores'][100:]); assert len(scores)==len(rows) and np.isfinite(scores).all();pred=scores>arm['threshold']
   neg=scores[~labels];limit=int(np.floor(.05*len(neg))); cutoff=np.sort(neg)[::-1][limit] if limit<len(neg) else -np.inf; fixed=scores>cutoff
   low=float(np.min(maps[si,ai]));high=float(np.max(maps[si,ai])); assert np.isfinite(low) and high>low
   pos=np.zeros(131072,dtype=np.int64);negative=np.zeros_like(pos)
   for k,mask in enumerate(masks):
    values=np.asarray(maps[si,ai,k]); assert np.isfinite(values).all(); bins=np.clip(((values-low)/(high-low)*131071).astype(np.int32),0,131071); pos+=np.bincount(bins[mask],minlength=131072);negative+=np.bincount(bins[~mask],minlength=131072)
   tp=np.cumsum(pos[::-1],dtype=np.float64);fp=np.cumsum(negative[::-1],dtype=np.float64); assert tp[-1]>0 and fp[-1]>0
   recall=tp/tp[-1];fpr=fp/fp[-1];precision=tp/np.maximum(tp+fp,1);pixel_ap=float(np.sum(np.diff(np.r_[0.,recall])*precision));pixel_auc=float(np.trapz(np.r_[0.,recall],np.r_[0.,fpr])); pos2=pos.reshape(-1,2).sum(1);neg2=negative.reshape(-1,2).sum(1);tp2=np.cumsum(pos2[::-1],dtype=np.float64);fp2=np.cumsum(neg2[::-1],dtype=np.float64);r2=tp2/tp2[-1];f2=fp2/fp2[-1];ap2=float(np.sum(np.diff(np.r_[0.,r2])*tp2/np.maximum(tp2+fp2,1)));auc2=float(np.trapz(np.r_[0.,r2],np.r_[0.,f2]))
   out[c][str(seed)][str(n)]={'image_auroc':float(roc_auc_score(labels,scores)),'image_ap':float(average_precision_score(labels,scores)),'calibrated_recall':float(pred[labels].mean()),'calibrated_fpr':float(pred[~labels].mean()),'matched_5pct_recall':float(fixed[labels].mean()),'matched_5pct_fpr':float(fixed[~labels].mean()),'pixel_ap_hist131072':pixel_ap,'pixel_auroc_hist131072':pixel_auc,'pixel_ap_hist65536':ap2,'pixel_auroc_hist65536':auc2,'cal_tp':int(pred[labels].sum()),'cal_fp':int(pred[~labels].sum()),'matched_tp':int(fixed[labels].sum()),'matched_fp':int(fixed[~labels].sum()),'matched_cutoff':float(cutoff),'threshold':arm['threshold'],'n_normal':int((~labels).sum()),'n_anomaly':int(labels.sum())}
(P/'evaluation.json').write_text(json.dumps({'data':out,'note':'65536/131072-bin approximate pixel metrics; same 448 nearest GT; 5% threshold from test normals descriptive only; original test dataset exposed','producer_seal_sha256':sha(P/'seal.json')},indent=2))
print(json.dumps(out,indent=2))
