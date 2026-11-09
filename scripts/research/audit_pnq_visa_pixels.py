import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import argparse
import numpy as np,json,hashlib,time
from pathlib import Path
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter,label
parser=argparse.ArgumentParser();parser.add_argument('--run',required=True,type=Path);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();R=args.run;O=args.out;start=time.monotonic()
if O.exists():raise ValueError('Refusing to overwrite receipt')
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(b,s):
 if not b:raise ValueError(s)
p=read(R/'protocol.json');S=Path(p['source_run']);parent=read(S/'protocol.json');root=Path(parent['data_root']);seal=read(R/'prediction_seal.json')
for f,h in seal['files'].items():check(sha(R/f)==h,'seal '+f)
rows=read(R/'predictions/manifest.json');metrics={(r['class_name'],r['arm']):r for r in read(R/'evaluation/metrics.json')};per={(r['id'],r['arm']):r for r in read(R/'evaluation/per_image.json')};comp={(r['id'],r['arm'],r['component']):r for r in read(R/'evaluation/components.json')};arms=['official','clean_pca','augmented_pca','synthetic_pnq'];ths=read(R/'thresholds.json');maximum=0.;components=0;gtread=0
for cls in p['classes']:
 H=np.zeros((4,2,131072),dtype=np.int64);P=np.zeros((4,131072));nregions=0;calmax=[]
 for row in [r for r in rows if r['class_name']==cls]:
  zz=np.load(R/'predictions'/row['file']);h,w=map(int,zz['native_hw']);native=[gaussian_filter(cv2.resize(g.astype(float),(w,h),interpolation=cv2.INTER_LINEAR),4) for g in zz['grid_scores']]
  if row['role']=='cal':calmax.append([m.max() for m in native]);continue
  if row['label']:
   path=root/row['mask'];check(sha(path)==row['mask_sha256'],'mask sha');mask=np.array(Image.open(path));mask=mask[...,0] if mask.ndim==3 else mask;mask=mask>0;gtread+=1
  else:mask=np.zeros((h,w),dtype=bool)
  cc,n=label(mask,structure=np.ones((3,3)));nregions+=n;gh,gw=map(int,zz['grid_hw']);rh,rw=int(h*448/min(h,w)),int(w*448/min(h,w));small=cv2.resize(mask.astype(np.uint8),(rw,rh),interpolation=cv2.INTER_NEAREST)[:gh*14,:gw*14];gtcells=np.array([[small[y*14:(y+1)*14,x*14:(x+1)*14].any() for x in range(gw)] for y in range(gh)])
  keep=zz['keep'].reshape((gh,gw));valid=np.zeros(keep.size,bool);valid[keep.ravel()]=zz['valid_residual'];valid=valid.reshape(keep.shape)
  for a,arm in enumerate(arms):
   m=native[a];b=np.clip(np.floor(m*65536).astype(np.int64),0,131071);H[a,0]+=np.bincount(b[mask],minlength=131072);H[a,1]+=np.bincount(b[~mask],minlength=131072)
   if a:
    sel=gtcells&keep&valid;ret=float(np.sqrt(zz['observability'][a-1][sel]).mean()) if sel.any() else None;saved=per[row['id'],arm]['gt_retention_sqrt_O'];check(ret==saved or ret is not None and abs(ret-saved)<1e-12,'GT cell retention')
   for i in range(1,n+1):
    sel=cc==i;area=sel.sum();P[a]+=np.bincount(b[sel],minlength=131072)/area;c=comp[row['id'],arm,i];coverage=float((m[sel]>ths[cls]['pixel'][a]).mean());check(abs(c['coverage']-coverage)<1e-12 and c['pixels']==area,'component coverage');components+=1
 check(np.max(np.abs(np.quantile(calmax,.95,axis=0)-ths[cls]['pixel']))<1e-12,'pixel cal')
 for a,arm in enumerate(arms):
  pos,neg=H[a];tp=np.cumsum(pos[::-1],dtype=float);fp=np.cumsum(neg[::-1],dtype=float);rec=tp/tp[-1];precision=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0);ap=np.sum(np.diff(np.r_[0,rec])*precision);auc=np.trapz(np.r_[0,rec],np.r_[0,fp/fp[-1]])
  f=np.r_[0,fp/fp[-1]];pro=np.r_[0,np.cumsum(P[a,::-1])/nregions];i=np.searchsorted(f,.3);x=np.r_[f[:i],.3];y=np.r_[pro[:i],np.interp(.3,f,pro)];aupro=np.trapz(y,x)/.3
  target=metrics[cls,arm];errors=[abs(ap-target['pixel']['ap']),abs(auc-target['pixel']['auroc']),abs(aupro-target['aupro_030'])];maximum=max(maximum,*errors);check(max(errors)<1e-10,'pixel metrics '+cls+arm)
 print('verified',cls,flush=True)
report=dict(checker_sha256=sha(Path(__file__)),run=str(R),status='PASS',gt_masks_read=gtread,component_arm_checks=components,max_metric_error=maximum,mask_geometry='Independent per-cell any after native shortest448 NN resize/right-bottom crop',pixel_thresholds='all40 normal maps max q95 recomputed',seconds=time.monotonic()-start,limitations=['Uses same standard cv2/scipy interpolation primitives, independent evaluator code','No encoder rerun; histogram metrics verified at same131072-bin definition, not exact continuous ranking'])
O.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
