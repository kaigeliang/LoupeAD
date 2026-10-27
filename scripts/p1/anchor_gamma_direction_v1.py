"""Reference-anchor-specific gamma-direction correction, and fixed controls."""
import numpy as np

def directions(a,b):
 v=np.asarray(b,dtype=np.float32)-np.asarray(a,dtype=np.float32);n=np.linalg.norm(v,axis=1,keepdims=True);return np.divide(v,n,out=np.zeros_like(v),where=n>1e-8),n.ravel()
def maps(q,ref,d,local,wrong,global_direction):
 residual=np.asarray(q,dtype=np.float32)-np.asarray(ref,dtype=np.float32)
 def adjusted(u):
  projection=np.sum(residual*u,axis=1,dtype=np.float32);return np.maximum(np.asarray(d,dtype=np.float32)-0.25*projection**2,0.)
 return {'identity_1nn':np.asarray(d,dtype=np.float32),'anchor_direction':adjusted(local),'shifted_direction':adjusted(wrong),'global_direction':adjusted(global_direction)}
