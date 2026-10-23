import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import csv,json,hashlib,time
import numpy as np
from scipy.ndimage import gaussian_filter,label,binary_fill_holes
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;D=R.parent/'crop6_shift_cpu_preflight_v1/data';m=json.loads((D/'manifest.json').read_text());allfit=sorted(m['classes']['chewinggum']['normal_fit']);fit=allfit[:25];valid=allfit[25:];assert not set(fit)&set(valid)
G=[(x,y) for y in [-8,0,8] for x in [-12,0,12]]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan=dict(status='FROZEN_BEFORE_REAL_FOREGROUND_TEST',algorithm='448 luminance gaussian sigma2; per-image Otsu; largest bright 8connected component; fill holes for localization only, never suppress anomaly maps',fit_ids=fit,validation_ids=valid,grid=G,normal_reference_K=4,seeds=[17,29,43],normal_threshold_unused=True,gates='validation displacement equivariance L_inf p95<=1px; geometry reject<=5%',reject='no component; foreground touches outer2px; area outside[0.8*fit_min,1.2*fit_max]; component-to-background contrast below0.8*fit_min',safety='mask ONLY estimates centroid/box, not hard defect mask; hole filling includes potential dark defects; image boundary pixels not zeroed',inference_status='NO_NEW_MODEL_FORWARD; localization pass cannot establish FPR or Recall improvement',source_sha256=sha(Path(__file__)))
(R/'chewinggum_plan.json').write_text(json.dumps(plan,indent=2))
def load(im):return np.asarray(Image.open(D/'rgb'/im).convert('RGB'))
def move(a,x,y):
 h,w=a.shape[:2];dx,dy=round(x*w/448),round(y*h/448)
 def ix(n,d):
  z=(np.arange(n)-d)%(2*(n-1));return np.minimum(z,2*(n-1)-z)
 return a[ix(h,dy)[:,None],ix(w,dx)[None,:]],np.array([dx*448/w,dy*448/h])
def locate(a):
 rgb=np.array(Image.fromarray(a).resize((448,448),Image.Resampling.BILINEAR));gray=gaussian_filter(rgb@np.array([.299,.587,.114]),2);hist=np.bincount(np.clip(gray.astype(int),0,255).ravel(),minlength=256).astype(float);prob=hist/hist.sum();omega=np.cumsum(prob);mu=np.cumsum(prob*np.arange(256));var=(mu[-1]*omega-mu)**2/(omega*(1-omega)+1e-15);threshold=int(np.argmax(var));lab,n=label(gray>threshold,structure=np.ones((3,3)));sizes=np.bincount(lab.ravel());sizes[0]=0;mask=binary_fill_holes(lab==sizes.argmax());yy,xx=np.nonzero(mask)
 if not len(xx):raise ValueError('Empty component')
 center=np.array([xx.mean(),yy.mean()]);area=mask.mean();contrast=np.median(gray[mask])-np.median(gray[~mask]);touch=bool(xx.min()<2 or yy.min()<2 or xx.max()>=446 or yy.max()>=446)
 return dict(center=center,area=area,contrast=contrast,touch=touch,mask=mask,rgb=rgb,box=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],otsu=threshold)
# Exact translated synthetic bright object ensures signs / centroid arithmetic.
a=np.zeros((448,448,3),dtype=np.uint8);a[150:250,160:290]=220;base=locate(a)
for dx,dy in G:
 shifted,delta=move(a,dx,dy);assert np.max(abs(locate(shifted)['center']-base['center']-delta))<1e-6
start=time.time();f=[locate(load(im)) for im in fit];bounds=[.8*min(z['area'] for z in f),1.2*max(z['area'] for z in f)];mincontrast=.8*min(z['contrast'] for z in f);rows=[];saved={}
for subset,images in [('fit',fit),('validation',valid)]:
 for im in images:
  a=load(im);base=locate(a)
  for dx,dy in G:
   shifted,delta=move(a,dx,dy);z=locate(shifted);error=np.max(abs(z['center']-base['center']-delta));reject=z['touch'] or not bounds[0]<=z['area']<=bounds[1] or z['contrast']<mincontrast
   rows.append(dict(subset=subset,image=im,dx=dx,dy=dy,error=float(error),area=z['area'],contrast=z['contrast'],center_x=z['center'][0],center_y=z['center'][1],reject=bool(reject),touch=z['touch']))
   if subset=='validation' and (dx,dy) in [(0,0),(12,-8)]:saved[(im,dx,dy)]=z
with (R/'chewinggum_localization.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
reference_centers={}
for seed in [17,29,43]:reference_centers[str(seed)]=np.median([locate(load(im))['center'] for im in m['classes']['chewinggum']['references'][str(seed)]],axis=0).tolist()
summary={}
for subset in ['fit','validation']:
 rr=[r for r in rows if r['subset']==subset and (r['dx'] or r['dy'])];summary[subset]=dict(n=len(rr),error_median=float(np.median([r['error'] for r in rr])),error_p95=float(np.quantile([r['error'] for r in rr],.95)),error_max=float(max(r['error'] for r in rr)),reject_rate=float(np.mean([r['reject'] for r in rr])),PASS=bool(np.quantile([r['error'] for r in rr],.95)<=1 and np.mean([r['reject'] for r in rr])<=.05))
worst=sorted([r for r in rows if r['subset']=='validation' and (r['dx'],r['dy'])==(12,-8)],key=lambda x:x['error'],reverse=True)[:3];fig,ax=plt.subplots(3,2,figsize=(8,11))
for i,r in enumerate(worst):
 for j,(dx,dy) in enumerate([(0,0),(12,-8)]):
  z=saved[r['image'],dx,dy];ax[i,j].imshow(z['rgb']);ax[i,j].contour(z['mask'],levels=[.5],colors=['lime'],linewidths=.6);ax[i,j].plot(*z['center'],'r+');ax[i,j].set_title(f'{Path(r["image"]).name} ({dx},{dy})'+(f' err={r["error"]:.3f}px' if j else ''));ax[i,j].axis('off')
fig.suptitle('Normal validation only: bright component estimates position; NOT a defect mask');fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(R/'chewinggum_localization.png',dpi=130);plt.close(fig)
receipt=dict(status='COMPLETE_CPU_LOCALIZATION_ONLY',summary=summary,fit_area_bounds=bounds,fit_contrast_min=mincontrast,reference_centers=reference_centers,seconds=time.time()-start,source_sha256=sha(Path(__file__)),plan_sha256=sha(R/'chewinggum_plan.json'),GPU=False,FPR_Recall_NOT_EVALUATED=True,normal_threshold_used=False);(R/'chewinggum_receipt.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
