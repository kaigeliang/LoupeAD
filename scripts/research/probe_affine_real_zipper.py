"""Real-defect qualification of fixed RGB/affine comparator. PROTOCOL RAW OUTDIR."""
import sys,json,hashlib,time,os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from sklearn.metrics import average_precision_score
pp,raw,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=False);p=json.loads(pp.read_text());cv2.setNumThreads(4);start=time.monotonic()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
def load(c):
 f=raw/c['image'];assert sha(f)==c['image_audit']['sha256'];return np.asarray(Image.open(f).convert('RGB').resize((512,512),Image.Resampling.BILINEAR),np.float32)/255
refs=[load(c) for c in p['references']];rows=[];maps=[];fits=[]
for ci,c in enumerate(p['cases']):
 q=load(c);before=[];after=[]
 for ri,r in enumerate(refs):
  before.append(np.sqrt(np.mean((q-r)**2,axis=2)))
  w=np.eye(2,3,dtype=np.float32);fit={'image':c['image'],'reference':p['references'][ri]['image']}
  try:
   cc,w=cv2.findTransformECC(cv2.cvtColor(q,cv2.COLOR_RGB2GRAY),cv2.cvtColor(r,cv2.COLOR_RGB2GRAY),w,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,100,1e-6),None,5)
   a=cv2.warpAffine(r,w,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101);fit.update(status='CONVERGED',matrix=w.tolist(),correlation=float(cc))
  except cv2.error as e:a=r;fit.update(status='FAILED_IDENTITY_FALLBACK',error=str(e))
  after.append(np.sqrt(np.mean((q-a)**2,axis=2)));fits.append(fit)
 ms=np.stack([np.min(before,axis=0),np.min(after,axis=0)]);maps.append(ms)
 rows.append({'image':c['image'],'label':c['label'],'role':c['role'],'type':c['image'].split('/')[2],'maximum':ms.max(axis=(1,2)).tolist()})
 assert time.monotonic()-start<600
 if ci%25==0:print(json.dumps({'processed':ci+1,'elapsed':time.monotonic()-start}),flush=True)
# Persist score maps before reading any GT.
np.savez_compressed(out/'maps.npz',maps=np.stack(maps));(out/'scores_before_gt.json').write_text(json.dumps(rows))
threshold=np.max([r['maximum'] for r in rows if r['role']=='calibration'],axis=0)
for i,(r,c) in enumerate(zip(rows,p['cases'])):
 r['alert']=(np.array(r['maximum'])>threshold).tolist()
 if c['label']:
  f=raw/c['mask'];assert sha(f)==c['mask_audit']['sha256'];y=np.asarray(Image.open(f).convert('L').resize((512,512),Image.Resampling.NEAREST))>127
  r['ap']=[float(average_precision_score(y.ravel(),v.ravel())) for v in maps[i]]
  r['gt_hit']=[bool((v[y]>t).any()) for v,t in zip(maps[i],threshold)]
types=sorted({r['type'] for r in rows if r['label']});summary=[]
for t in types:
 rs=[r for r in rows if r['label'] and r['type']==t];summary.append({'type':t,'n':len(rs),'median_ap':np.median([r['ap'] for r in rs],axis=0).tolist(),'tp':np.sum([r['alert'] for r in rs],axis=0).tolist(),'gt_hit':np.sum([r['gt_hit'] for r in rs],axis=0).tolist()})
ns=[r for r in rows if r['role']=='test' and not r['label']];fp=np.sum([r['alert'] for r in ns],axis=0);tp=np.sum([s['tp'] for s in summary],axis=0);protect=all(s['median_ap'][1]>=s['median_ap'][0]-.02 for s in summary)
x={'status':'SIMPLE_COMPARATOR_QUALIFIED' if protect and fp[1]<=fp[0] and tp[1]>=tp[0]+5 else 'JOINT_PROTECTION_CRITERIA_NOT_MET','arms':['raw_rgb','affine_rgb'],'protocol_sha256':sha(pp),'script_sha256':sha(Path(__file__)),'elapsed':time.monotonic()-start,'fits':fits,'rows':rows,'summaries':summary,'threshold':threshold.tolist(),'test_normals':len(ns),'fp':fp.tolist(),'tp':tp.tolist(),'ap_protection':protect,'map_sha256':sha(out/'maps.npz'),'limits':'Different normal instances, not actual before-defect pair. RGB comparator diagnostic only; cannot prove synthetic mask repair, causal defect erasure, or novel method.'}
(out/'result.json').write_text(json.dumps(x,indent=2)+'\n');print(json.dumps({k:v for k,v in x.items() if k not in ['fits','rows']}))
