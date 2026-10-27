"""Reference-anchor-specific gamma-direction correction, and fixed controls."""
import numpy as np

def directions(a,b):
 v=np.asarray(b,dtype=np.float32)-np.asarray(a,dtype=np.float32);n=np.linalg.norm(v,axis=1,keepdims=True);return np.divide(v,n,out=np.zeros_like(v),where=n>1e-8),n.ravel()
def maps(q,ref,d,local,wrong,global_direction,scatter):
 residual=np.asarray(q,dtype=np.float32)-np.asarray(ref,dtype=np.float32)
 def adjusted(u):
  projection=np.sum(residual*u,axis=1,dtype=np.float32);return np.maximum(np.asarray(d,dtype=np.float32)-0.25*projection**2,0.)
 return {'identity_1nn':np.asarray(d,dtype=np.float32),'anchor_direction':adjusted(local),'shifted_direction':adjusted(wrong),'global_direction':adjusted(global_direction),'scatter_pca':adjusted(scatter)}


def scatter_pc1(neighbors,torch):
 # N x 8 x C; the centered 8x8 Gram eigensystem yields the dominant feature direction.
 x=neighbors-neighbors.mean(dim=1,keepdim=True);gram=torch.bmm(x,x.transpose(1,2));ev,evec=torch.linalg.eigh(gram);v=torch.bmm(evec[:,:,-1].unsqueeze(1),x).squeeze(1);n=torch.linalg.vector_norm(v,dim=1,keepdim=True);return torch.where(n>1e-8,v/torch.clamp_min(n,1e-8),torch.zeros_like(v)),ev
