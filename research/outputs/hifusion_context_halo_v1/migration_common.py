"""Fixed context-halo geometry; no test labels or condition-dependent routing."""
import os
os.environ.update(XFORMERS_DISABLED='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4')
from pathlib import Path
import sys, json, hashlib
import numpy as np
import cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'source'
sys.path.insert(0,str(SOURCE))
import pilot_core as core
import geometry
core.ROOT=SOURCE
read,save,sha=core.read,core.save,core.sha
CLASSES=('capsules','chewinggum','candle');SEEDS=(17,29,43);CONDS=('clean','shift_12_m8')
ARMS=('ContextHaloUniform','ContextHaloWeighted')
def boxes(w,h):
 cw,ch=round(5*w/7),round(5*h/7)
 return [(x,y,x+cw,y+ch) for y in (0,h-ch) for x in (0,w-cw)]
def views(image,cond):
 with Image.open(SOURCE/'assets/rgb'/image) as f:a=np.asarray(f.convert('RGB'))
 h,w=a.shape[:2];im=Image.fromarray(geometry.stress_rgb(a,cond))
 crops=[np.asarray(im.crop(b).resize((448,448),Image.Resampling.BILINEAR)) for b in boxes(w,h)]
 return np.asarray(im.resize((448,448),Image.Resampling.BILINEAR)),crops,(w,h)
def weights():
 y,x=np.mgrid[:32,:32];d=np.minimum.reduce([x,y,31-x,31-y]).astype(np.float32)
 return .25+.75*np.minimum(d/2,1)
def stitch(grids,wh,keep,weighted=False,force_one=False):
 out=np.zeros((448,448),np.float32);den=np.zeros_like(out)
 ww=weights() if weighted and not force_one else np.ones((32,32),np.float32)
 w,h=wh
 for g,b in zip(grids,boxes(w,h)):
  x0,y0,x1,y1=[round(v*448/(w if i%2==0 else h)) for i,v in enumerate(b)];size=(x1-x0,y1-y0)
  # Interpolate response and reliability separately, then form weighted average.
  v=cv2.resize(np.asarray(g,np.float32),size,interpolation=cv2.INTER_LINEAR)
  q=cv2.resize(ww,size,interpolation=cv2.INTER_LINEAR)
  out[y0:y1,x0:x1]+=v*q;den[y0:y1,x0:x1]+=q
 assert den.min()>0
 out/=den;out*=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST)
 return gaussian_filter(out,4).astype(np.float32)
def fused(w,h,scales):return (.5*w/scales['W']['iqr']+.5*h/scales['H']['iqr']).astype(np.float32)
def score(m,p):return float(max(core.z(core.top(m),p['top']),core.z(float(m.max()),p['max'])))
def unit():
 rng=np.random.default_rng(24);g=rng.random((4,32,32),dtype=np.float32);k=np.ones((32,32),bool)
 err=0
 for wh in [(448,448),(1284,1168),(803,1101)]:
  assert all(0<=x0<x1<=wh[0] and 0<=y0<y1<=wh[1] for x0,y0,x1,y1 in boxes(*wh))
  err=max(err,float(np.max(abs(stitch(g,wh,k)-stitch(g,wh,k,True,True)))))
  assert np.allclose(stitch(np.ones_like(g)*3,wh,k,True),3,atol=1e-6)
  a=stitch(g,wh,k,True);assert a.min()>=0 and a.max()<=1
 assert err==0
 # Single-support region: normalized weights cancel; no claim of outer-edge suppression.
 return {'uniform_all_one_max_error':err,'constant_preserved':True,'coverage_positive':True,'single_support_weight_cancels':True}
def check_binding():
 p=read(ROOT/'migration_protocol.json')
 for f,h in p['code_hashes'].items():assert sha(ROOT/f)==h,('CODE_CHANGED',f)
 for f,h in p['source_hashes'].items():assert sha(SOURCE/f)==h,('SOURCE_CHANGED',f)
 for f,h in p['runtime_input_hashes'].items():assert sha(ROOT/f)==h,('INPUT_CHANGED',f)
 return p
