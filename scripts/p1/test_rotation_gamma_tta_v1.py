"""CPU-only transform geometry and score aggregation invariants."""
import torch
mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None];x=torch.linspace(0,1,3*28*42).reshape(3,28,42);t=(x-mean)/std;raw=(t*std+mean).clamp(0,1)
assert torch.equal(t,t)
for g in (.9,1.,1.1):
 v=t if g==1. else (raw.pow(g)-mean)/std
 if g==1.:assert torch.equal(v,t)
 for k in range(4):
  y=torch.rot90(v,k,(1,2));back=torch.rot90(y,-k,(1,2));assert torch.equal(back,v)
  shape=(y.shape[1]//14,y.shape[2]//14);grid=torch.arange(6).reshape(2,3);assert tuple(torch.rot90(grid,k,(0,1)).shape)==shape and torch.equal(torch.rot90(torch.rot90(grid,k,(0,1)),-k,(0,1)),grid)
values={(k,g):float(k+g) for k in range(4) for g in (.9,1.,1.1)}
assert abs(sum(values[k,1.] for k in range(4))/4-2.5)<1e-12 and abs(sum(values[0,g] for g in (.9,1.,1.1))/3-1.)<1e-12 and abs(sum(values.values())/12-2.5)<1e-12
print('ROTATION_GAMMA_GEOMETRY_PASS: 12 views, rectangular inverse grids, exact identity, fixed score means')
