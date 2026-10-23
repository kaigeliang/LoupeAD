"""RDR fixed operations, without labels or model loading."""
import numpy as np
ARMS=tuple('R'+str(i) for i in range(8))
def norm(x):
 x=np.asarray(x,np.float32);return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def evidence(qh,ql,bh,bl,jh,jl,permutation):
 vq=qh-ql;vb=bh-bl
 return dict(R3=np.linalg.norm(vq,axis=1),R4=np.linalg.norm((qh-bh[jh])-(ql-bl[jl]),axis=1),R5=np.linalg.norm(vq-vb[jl],axis=1),R7=np.linalg.norm(vq-vb[permutation[jl]],axis=1))
def source_fit(items):
 # One median per image/source; original images, not tokens, get equal weight.
 allmed=[];groups=[[] for _ in range(4)]
 for values,source,keep in items:
  if keep.any():allmed.append(float(np.median(values[keep])))
  for k in range(4):
   x=values[keep&(source==k)]
   if len(x):groups[k].append(float(np.median(x)))
 global_med=float(np.median(allmed));centers=[float(np.median(g)) if len(g)>=10 else global_med for g in groups]
 return dict(centers=centers,counts=list(map(len,groups)),fallback=[len(g)<10 for g in groups],global_center=global_med)
def strict_scale(values):
 a=np.asarray(values,float);assert a.shape==(50,) and np.isfinite(a).all()
 q1,m,q3=np.quantile(a,[.25,.5,.75]);s=float(q3-q1)
 return dict(median=float(m),scale=s,available=bool(s>1e-6*max(1,float(abs(a).max()))))
def zscore(x,fit):
 if not fit['available']:return np.zeros_like(np.asarray(x),dtype=float)
 return (np.asarray(x)-fit['median'])/fit['scale']
