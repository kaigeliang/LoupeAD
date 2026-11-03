"""Fixed source identity consistency and spatial mismatch control."""
import numpy as np

def discordance(ids):
 x=np.asarray(ids)
 if x.ndim!=3 or x.shape[0]!=4 or not np.issubdtype(x.dtype,np.integer) or np.any(x<0) or np.any(x>3):raise ValueError('SOURCE_IDS_MUST_BE_FOUR_VIEWS_0_TO_3')
 counts=np.stack([(x==i).sum(axis=0) for i in range(4)],axis=0)
 return np.ascontiguousarray((1.-counts.max(axis=0)/4.).astype(np.float32))

def mismatch(ids):
 x=np.asarray(ids);h,w=x.shape[1:];return np.stack([x[0]]+[np.roll(x[k],(h//2,w//2),axis=(0,1)) for k in (1,2,3)])
