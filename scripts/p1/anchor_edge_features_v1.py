"""Center nearest-anchor and four directed, centered local feature differences."""
import numpy as np
from trace_core import normalize_features

def edges(features,grid_hw):
 h,w=map(int,grid_hw);center=normalize_features(features)
 if h<3 or w<3 or len(center)!=h*w:raise ValueError('INVALID_GRID')
 grid=center.reshape(h,w,-1);pad=np.pad(grid,((1,1),(1,1),(0,0)),mode='edge')
 return np.ascontiguousarray(np.stack([pad[1+dy:1+dy+h,1+dx:1+dx+w]-grid for dy,dx in ((-1,0),(0,1),(1,0),(0,-1))],axis=2).reshape(h*w,4,-1),dtype=np.float32)

def shifted(edge,grid_hw):
 h,w=map(int,grid_hw);return np.ascontiguousarray(np.roll(edge.reshape(h,w,4,-1),(h//2,w//2),axis=(0,1)).reshape(h*w,4,-1))
