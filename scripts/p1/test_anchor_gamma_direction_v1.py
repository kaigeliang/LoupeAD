import numpy as np
from anchor_gamma_direction_v1 import directions,maps,scatter_pc1
q=np.array([[1.,0.],[0.,1.]],np.float32);r=np.zeros_like(q);u,n=directions(np.zeros_like(q),np.array([[2.,0.],[0.,0.]],np.float32));assert np.allclose(u,[[1,0],[0,0]])
x=maps(q,r,np.array([.5,.5]),u,u,np.array([0.,1.]),u);assert np.allclose(x['anchor_direction'],[.25,.5]) and np.allclose(x['global_direction'],[.5,.25]);assert all(np.isfinite(v).all() for v in x.values())
import torch
a=torch.tensor([[[float(i),0.] for i in range(8)]],dtype=torch.float32);pc,ev=scatter_pc1(a,torch);assert torch.allclose(pc.abs(),torch.tensor([[1.,0.]]),atol=1e-6)
print('ANCHOR_GAMMA_DIRECTION_TEST_PASS')
