import numpy as np,torch
from normal_response_inverse_v1 import edit,locs,kernel,operator,evaluate
x=torch.zeros((3,224,224));grid=(16,16);pos=locs(grid)[0]
for f in ('fit_bright','validation_checker'):
 y,n=edit(x,grid,pos,f,torch);assert n>0 and torch.equal(x[:,0,:],y[:,0,:])
a=np.zeros(grid,np.float32);a[pos]=1;k,c=kernel([(a,pos)]);K=operator(k,grid);assert np.allclose(K,np.eye(256));o=evaluate(k,[a],grid);assert o['raw'][0]==pos[0]*16+pos[1] and o['inverse'][0]==pos[0]*16+pos[1] and o['column_norm_error']<1e-6
print('NORMAL_RESPONSE_INVERSE_TEST_PASS')
