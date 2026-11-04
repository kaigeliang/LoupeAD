"""Small CPU behavioral preflight; no dataset/model/GT loading."""
import json
import numpy as np
import torch
from run import nearest,adapt,top

torch.set_num_threads(2);rng=np.random.default_rng(20261104);x=rng.normal(size=(24,6));x/=np.linalg.norm(x,axis=1,keepdims=True);b=torch.tensor(x,dtype=torch.float64)
state={'down.weight':torch.zeros((2,6),dtype=torch.float64),'up.weight':torch.zeros((6,2),dtype=torch.float64)}
assert torch.max(torch.abs(adapt(b,state)-b)).item()<1e-14
q=torch.tensor(rng.normal(size=(7,6)),dtype=torch.float64);d,idx=nearest(q,b);oracle=((q.numpy()[:,None]-x[None])**2).sum(2)/2
assert np.max(np.abs(d-oracle.min(1)))<1e-12 and np.array_equal(idx,oracle.argmin(1))
d,idx=nearest(b[:1],torch.cat([b[:1],b[:1]],0));assert idx[0]==0
# Source-group exclusion removes every variant of the held-out original.
g=np.repeat(np.arange(4),6);raw=np.full((24,4),np.nan);after=raw.copy()
for s in range(4):
 other=np.flatnonzero(g!=s);own=np.flatnonzero(g==s);raw[other,s]=nearest(b[other],b[own])[0];after[other,s]=nearest(adapt(b[other],state),adapt(b[own],state))[0]
assert np.all(np.isnan(raw[np.arange(24),g])) and np.all(np.sum(np.isfinite(raw),axis=1)==3)
assert np.max(np.abs(np.nanmedian(after/raw,axis=1)-1))<1e-12
# Uniform scale is exactly absorbed by independent q95, including normal zero maps.
cal=np.arange(1,21,dtype=float)/20;query=np.array([0,.1,.99,1.2]);c=.37;t=np.quantile(cal,.95,method='linear');t2=np.quantile(cal/c,.95,method='linear')
assert np.array_equal(query>t,query/c>t2)
assert abs(top(np.arange(1000))/c-top(np.arange(1000)/c))<1e-10
assert top(np.zeros(1000))==0
print(json.dumps({'status':'PASS','checks':['identity adapter','full NN oracle','first-index ties','all source variants excluded','identity local field','global q95 invariance','top1 scaling','zero map'],'encoder_forwards':0,'GPU_calls':0}))
