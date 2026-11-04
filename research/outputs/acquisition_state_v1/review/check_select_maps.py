import sys
sys.dont_write_bytecode=True
import importlib.util,hashlib,json,math
from pathlib import Path
import numpy as np
p=Path('/Users/kaigeliang/course/y3/cv/project/acquisition-state/scripts/research/acquisition_state.py')
before=hashlib.sha256(p.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('candidate_review_only',p);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
rng=np.random.default_rng(20261104);checks=0;maxerr=0.
for trial in range(40):
 h,w=[(3,5),(14,11),(32,34),(32,48)][trial%4]
 v=rng.uniform(0,2,(4,9,h,w)).astype(np.float32);keep=rng.uniform(size=(h,w))>.3
 if trial==0:v[:]=.5
 got,scores,diag=mod.select_maps(v,keep)
 d=np.zeros((9,h,w),np.float64)
 for s in range(9):
  for y in range(h):
   for x in range(w):d[s,y,x]=math.fsum(float(v[a,s,y,x]) for a in range(4))/4
 n=max(1,math.floor(.8*int(keep.sum())))
 loss=[math.fsum(sorted(float(z) for z in d[s][keep])[:n])/n for s in range(9)]
 j=min(range(9),key=lambda s:(loss[s],s));jm=min(range(9),key=lambda s:(math.fsum(d[s][keep])/keep.sum(),s))
 # Single-view control uses FP32 reduction as explicitly read in current source.
 sl=[float(np.mean(np.asarray(sorted(float(z) for z in v[0,s][keep])[:n],np.float32))) for s in range(9)]
 j1=min(range(9),key=lambda s:(sl[s],s))
 exp=np.stack([v[0,0],d[0],d[j],d[jm],np.min(d,0),np.mean(d,0),d[(j+4)%9],v[0,j1],d[0],np.mean(np.min(v,axis=1),axis=0)]).astype(np.float64)
 exp[:,~keep]=0
 # The free-view arm averages input float32 values using numpy's FP32 mean.
 err=float(np.max(np.abs(got-exp)));maxerr=max(maxerr,err);assert err<2e-15,(trial,err)
 k=max(1,math.floor(.01*h*w));exps=[]
 for z in exp:exps.append(math.fsum(sorted(float(x) for x in z.ravel())[-k:])/k)
 vv=v[:,0].astype(np.float64).copy();vv[:,~keep]=0
 exps[8]=math.fsum(math.fsum(sorted(float(x) for x in a.ravel())[-k:])/k for a in vv)/4
 err=float(np.max(np.abs(scores-exps)));maxerr=max(maxerr,err);assert err<2e-14,(trial,err)
 assert diag['trim_state']==j and diag['mean_state']==jm and diag['single_state']==j1
 assert np.all(got[9]<=got[4]+3e-7) and np.all(got[4]<=got[2]+1e-14)
 assert scores[1]<=scores[8]+1e-14
 checks+=5
# Strict inequality example proves the two free-state orders differ.
v=np.ones((4,9,1,1),np.float32)*10
for a in range(4):v[a,a,0,0]=0
m,s,d=mod.select_maps(v,np.ones((1,1),bool));assert m[9,0,0]==0 and m[4,0,0]==7.5;checks+=1
# Rotation validity checks concern synthetic ones only, no real masks.
import cv2
geometries=[]
for h,w in [(448,476),(448,672)]:
 for angle in [-12,12]:
  mat=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),angle,1)
  nn=cv2.warpAffine(np.ones((h,w),np.float32),mat,(w,h),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
  lin=cv2.warpAffine(np.ones((h,w),np.float32),mat,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
  full=lin>=1-1e-7
  assert np.all(lin<=1) and np.all(lin>=0) and full.any()
  assert ((nn==1)&(~full)).any()
  geometries.append(dict(h=h,w=w,angle=angle,nearest_valid_but_linear_mixed_pixels=int(((nn==1)&(~full)).sum())))
  checks+=2
assert hashlib.sha256(p.read_bytes()).hexdigest()==before,'source changed during CPU check'
result=dict(status='PASS',source_sha256=before,checks=checks,random_cases=40,max_abs_error=maxerr,geometry=geometries,model_forwards=0,real_GT_decodes=0,scope='Independent formula loops from synthetic tensors; imports only pure CPU candidate functions, no model or real outputs. No independent real-feature/NN reconstruction claimed.')
out=Path('/tmp/codex-ab008-mechanism-review-3_do0yw4/cpu_formula_check.json');out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
