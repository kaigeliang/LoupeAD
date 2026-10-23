import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,csv,hashlib,time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter,shift
from PIL import Image
R=Path(__file__).resolve().parent;D=R/'data';G=[(x,y) for y in [-8,0,8] for x in [-12,0,12]]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def phase(a,b):
 # FFT correlation query against template; float64 CPU, circular estimate.
 win=np.outer(np.hanning(448),np.hanning(448)); aa=(a-a.mean())*win;bb=(b-b.mean())*win
 cross=np.fft.fft2(bb)*np.conj(np.fft.fft2(aa));cross/=np.maximum(abs(cross),1e-12);corr=np.fft.ifft2(cross).real
 py,px=np.unravel_index(np.argmax(corr),corr.shape);dy,dx=float(py if py<=224 else py-448),float(px if px<=224 else px-448)
 for axis,pos in [(0,py),(1,px)]:
  v=corr[(py-1)%448,px] if axis==0 else corr[py,(px-1)%448];w=corr[(py+1)%448,px] if axis==0 else corr[py,(px+1)%448];c=corr[py,px];den=v-2*c+w;offset=.5*(v-w)/den if abs(den)>1e-15 else 0
  if axis==0:dy+=float(np.clip(offset,-.5,.5))
  else:dx+=float(np.clip(offset,-.5,.5))
 yy,xx=np.mgrid[:448,:448];distance=(np.minimum(abs(xx-px),448-abs(xx-px))<=5)&(np.minimum(abs(yy-py),448-abs(yy-py))<=5);side=corr[~distance];psr=(corr[py,px]-side.mean())/(side.std()+1e-12)
 return np.array([dx,dy]),float(psr)
def move(rgb,x,y):
 h,w=rgb.shape[:2];dx,dy=round(x*w/448),round(y*h/448)
 def ix(n,d):
  z=(np.arange(n)-d)%(2*(n-1));return np.minimum(z,2*(n-1)-z)
 return rgb[ix(h,dy)[:,None],ix(w,dx)[None,:]],np.array([dx*448/w,dy*448/h])
def gray(rgb):
 z=np.asarray(Image.fromarray(rgb).resize((448,448),Image.Resampling.BILINEAR),dtype=float);return gaussian_filter(z@np.array([.299,.587,.114]),2)
def load(im):return np.asarray(Image.open(D/'rgb'/im).convert('RGB'))
# Predeclared positive control: same-image normal matching, not evidence of cross-image template feasibility.
rng=np.random.default_rng(20261023);a=gaussian_filter(rng.normal(size=(448,448)),2)
for x,y in G:
 d,p=phase(a,np.roll(a,(y,x),(0,1)));assert np.max(abs(d-[x,y]))<1
plan=dict(status='FROZEN_BEFORE_REAL_REGISTRATION',classes=['capsules','chewinggum'],seeds=[17,29,43],fit_images_per_class=50,reference_K=4,transform_grid=G,algorithm='448 grayscale gaussian sigma2; Hann-window FFT normalized phase correlation; parabolic3point subpixel; align Krefs to first via integer shifts and median valid pixels',confidence='PSR excluding11x11 around peak; lower5% of clean fit PSR per class/seed',invalid_area_fallback=.05,gates='95th percentile L-infinity equivariance error <=1 whole448 pixel AND fallback <=5%; both perclass/seed; no test labels or normal-threshold images read by registration',limitation='Synthetic known shifts test relative equivariance, not absolute alignment accuracy across distinct images; clean calibration not touched',source_sha256=sha(Path(__file__)))
(R/'registration_plan.json').write_text(json.dumps(plan,indent=2));m=json.loads((D/'manifest.json').read_text());rows=[];t0=time.time();templates={}
for cls in plan['classes']:
 fit=m['classes'][cls]['normal_fit'];assert len(fit)==50
 variants={im:[(x,y,gray(z),delta) for x,y in G for z,delta in [move(load(im),x,y)]] for im in fit}
 for seed in plan['seeds']:
  refs=m['classes'][cls]['references'][str(seed)];assert not(set(refs)&set(fit));images=[gray(load(im)) for im in refs];anchor=images[0];aligned=[anchor]
  for im in images[1:]:
   delta,_=phase(anchor,im);aligned.append(shift(im,(-round(delta[1]),-round(delta[0])),order=0,mode='constant',cval=np.nan,prefilter=False))
  template=np.nanmedian(aligned,axis=0);templates[f'{cls}_{seed}']=template
  clean={im:phase(template,next(v[2] for v in variants[im] if v[:2]==(0,0))) for im in fit};lower=np.quantile([v[1] for v in clean.values()],.05)
  for im in fit:
   base,base_conf=clean[im];orig=next(v[2] for v in variants[im] if v[:2]==(0,0))
   for x,y,variant,true in variants[im]:
    est,conf=phase(template,variant);control,_=phase(orig,variant);err=est-base-true;invalid=1-max(0,448-abs(est[0]))*max(0,448-abs(est[1]))/448**2
    rows.append(dict(class_name=cls,seed=seed,image=im,dx=x,dy=y,equivariance_error=float(np.max(abs(err))),self_control_error=float(np.max(abs(control-true))),estimate_x=est[0],estimate_y=est[1],PSR=conf,PSR_cut=lower,invalid_area=invalid,fallback=bool(conf<lower or invalid>.05),confidence_reject=bool(conf<lower),geometry_reject=bool(invalid>.05)))
with (R/'registration_cells.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for cls in plan['classes']:
 for seed in plan['seeds']:
  rr=[r for r in rows if r['class_name']==cls and r['seed']==seed and (r['dx'] or r['dy'])];err=np.array([r['equivariance_error'] for r in rr]);fb=np.mean([r['fallback'] for r in rr]);d=dict(class_name=cls,seed=seed,n=len(rr),error_median=float(np.median(err)),error_p95=float(np.quantile(err,.95)),error_max=float(max(err)),fraction_error_le1=float(np.mean(err<=1)),fallback_rate=float(fb),confidence_reject=float(np.mean([r['confidence_reject'] for r in rr])),geometry_reject=float(np.mean([r['geometry_reject'] for r in rr])),self_control_p95=float(np.quantile([r['self_control_error'] for r in rr],.95)),PASS=bool(np.quantile(err,.95)<=1 and fb<=.05));summary.append(d)
np.savez_compressed(R/'templates.npz',**templates);out=dict(status='COMPLETE_CPU_PREFLIGHT',summary=summary,seconds=time.time()-t0,source_sha256=sha(Path(__file__)),plan_sha256=sha(R/'registration_plan.json'),normal_fit_only=True,GPU=False,encoder_forward=False,rows=len(rows));(R/'registration_receipt.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
