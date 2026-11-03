"""CPU affine registration diagnostic. CACHE PROTOCOL OUTPUT; no defect GT fitting."""
import json,sys,hashlib,time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
root,pp,out=map(Path,sys.argv[1:]);assert not out.exists();p=json.loads(pp.read_text());start=time.monotonic();rows=[]
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
size=512;pts=np.array([[64,64,1],[448,64,1],[64,448,1],[448,448,1]],np.float32)
for c in p['categories']:
 f=root/(c+'_source.png');s=np.asarray(Image.open(f).convert('RGB').resize((size,size),Image.Resampling.BILINEAR),dtype=np.float32)/255
 mat=cv2.getRotationMatrix2D((256,256),2,.98).astype(np.float32);mat[:,2]+=[8,-6]
 ctrl=cv2.warpAffine(s,mat,(size,size),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
 gf=root/(c+'_images.png');gen=np.asarray(Image.open(gf).convert('RGB').resize((size,size),Image.Resampling.BILINEAR),dtype=np.float32)/255
 for arm,t in [('normal_known_affine',ctrl),('published_generated',gen)]:
  w=np.eye(2,3,dtype=np.float32);row={'category':c,'arm':arm,'source_sha256':sha(f),'generated_sha256':sha(gf) if arm=='published_generated' else None}
  try:
   cc,w=cv2.findTransformECC(cv2.cvtColor(s,cv2.COLOR_RGB2GRAY),cv2.cvtColor(t,cv2.COLOR_RGB2GRAY),w,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,100,1e-6),None,5)
   aligned=cv2.warpAffine(t,w,(size,size),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
   # Same central crop before and after, regardless of mask or image content.
   region=np.s_[32:-32,32:-32,:];before=float(np.mean((s[region]-t[region])**2));after=float(np.mean((s[region]-aligned[region])**2))
   row.update(status='CONVERGED',correlation=float(cc),matrix=w.tolist(),mse_before=before,mse_after=after,reduction=1-after/before if before else 0,known_transform_error_px=float(np.linalg.norm(pts@w.T-pts@mat.T,axis=1).mean()) if arm=='normal_known_affine' else None)
  except cv2.error as e:row.update(status='ECC_FAILED',error=str(e))
  rows.append(row)
ns=[r for r in rows if r['arm']=='normal_known_affine'];passed=sum(r['status']=='CONVERGED' and r['known_transform_error_px']<=1 and r['reduction']>=.8 for r in ns)
x={'status':'NORMAL_CONTROL_PASS' if passed>=12 else 'NORMAL_CONTROL_NOT_QUALIFIED','protocol_sha256':sha(pp),'script_sha256':sha(Path(__file__)),'cv2_version':cv2.__version__,'elapsed_seconds':time.monotonic()-start,'normal_passed':passed,'rows':rows,'limits':['Normal-control qualification only, not defect protection or efficacy.','Generated image residual decrease does not establish benign nuisance removal.','All15 images already viewed development; no target anomaly labels used.']}
out.write_text(json.dumps(x,indent=2)+'\n');print(json.dumps({'status':x['status'],'normal_passed':passed,'elapsed':x['elapsed_seconds'],'rows':[{k:r.get(k) for k in ['category','arm','status','reduction','known_transform_error_px']} for r in rows]}))
