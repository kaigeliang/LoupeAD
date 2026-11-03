"""Fixed nonnegative nearest-anchor reverse-competition gap and permutation."""
import numpy as np

def gap(forward,reverse):
 a=np.asarray(forward,dtype=np.float32);b=np.asarray(reverse,dtype=np.float32)
 if a.shape!=b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('DISTANCE_SHAPE_OR_FINITE')
 return np.maximum(a-b,0.)

def shift(values,grid):
 h,w=map(int,grid);return np.roll(np.asarray(values).reshape(h,w),(h//2,w//2),axis=(0,1)).ravel()
