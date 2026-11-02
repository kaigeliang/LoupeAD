"""Replay six frozen linear heads and render explicitly GT-assisted diagnostic cells."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from sklearn.metrics import average_precision_score,roc_auc_score
protocol,data,raw,out=map(Path,sys.argv[1:]);assert not out.exists();out.mkdir()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=json.loads(protocol.read_text());assert sha(data/'receipt.json')==p['receipt_sha256']
files={r['image']:r for r in json.loads((data/'receipt.json').read_text())['records']};start=time.monotonic();records=[]
def load(k):
 f=data/files[k]['file'];assert sha(f)==files[k]['sha256']
 with np.load(f) as z:x=z['features'].astype(float);y=z['gt_fraction'].ravel()>0
 x/=np.linalg.norm(x,axis=1,keepdims=True)
 return x,y
for m in p['models']:
 stats=[]
 for k in m['train']:
  x,y=load(k);w=np.full(len(y),1/len(y))
  if y.any():w[y]=.5/y.sum();w[~y]=.5/(~y).sum()
  stats.append((x.T@(w[:,None]*x),w@x,x.T@(w*y),float(w@y)))
 second,mu,cross,ym=[sum(s[j] for s in stats)/len(stats) for j in range(4)]
 scale=np.sqrt(np.maximum(np.diag(second)-mu*mu,0));scale[scale<1e-12]=1
 coef=np.linalg.solve((second-np.outer(mu,mu))/np.outer(scale,scale)+.01*np.eye(384),(cross-mu*ym)/scale)
 panel=Image.new('RGB',(1344,480),'white');draw=ImageDraw.Draw(panel);selected=[]
 for i,r in enumerate(m['selected']):
  assert sha(raw/r['image'])==r['image_sha256']
  if r['mask']:assert sha(raw/r['mask'])==r['mask_sha256']
  x,y=load(r['image']);v=((x-mu)/scale)@coef+ym;expected=m['expected'][i]
  metrics={'score':float(np.sort(v)[-10:].mean()),'maximum':float(v.max())}
  if y.any():metrics.update(token_ap=float(average_precision_score(y,v)),token_auc=float(roc_auc_score(y,v)),gt_maximum=float(v[y].max()))
  assert max(abs(metrics[k]-expected[k]) for k in metrics)<1e-12
  rgb=Image.open(raw/r['image']).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)
  eligible=np.flatnonzero(~y);top=eligible[np.argsort(v[eligible],kind='stable')[-10:]]
  marked=rgb.copy();md=ImageDraw.Draw(marked)
  for idx in np.flatnonzero(y):
   yy,xx=divmod(int(idx),32);md.rectangle((xx*14,yy*14,xx*14+13,yy*14+13),outline=(0,255,0),width=2)
  if i==0:panel.paste(marked,(0,32));draw.text((4,8),m['category']+' anomaly RGB / green GT tokens',fill='black')
  for idx in top:
   yy,xx=divmod(int(idx),32);md.rectangle((xx*14,yy*14,xx*14+13,yy*14+13),outline=(255,0,0) if i==0 else (255,255,0),width=3)
  offset=448 if i==0 else 896;panel.paste(marked,(offset,32));draw.text((offset+4,8),'top 10 non-GT (red)' if i==0 else 'normal / top 10 (yellow)',fill='black')
  name=hashlib.sha256(r['image'].encode()).hexdigest()[:20]+'.npz';np.savez(out/name,score=v.reshape(32,32),gt=y.reshape(32,32));selected.append(dict(image=r['image'],metrics=metrics,map=name,map_sha256=sha(out/name),top_negative_token_indices=top.tolist(),top_negative_scores=v[top].tolist(),gt_positive_count=int(y.sum())))
 dest=out/(m['category']+'.png');panel.save(dest);records.append(dict(category=m['category'],fold=m['fold'],panel=dest.name,panel_sha256=sha(dest),images=selected));assert time.monotonic()-start<300
receipt=dict(status='REPLAY_AND_RENDER_COMPLETE_NOT_VISUALLY_REVIEWED',protocol_sha256=sha(protocol),script_sha256=sha(__file__),elapsed_seconds=time.monotonic()-start,encoder=0,gpu=0,records=records)
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({'elapsed_seconds':receipt['elapsed_seconds'],'panels':len(records)}))
