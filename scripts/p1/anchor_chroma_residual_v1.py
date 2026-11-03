"""Reference-conditioned Lab residual with per-source robust centering."""
import numpy as np

def lab_grid(rgb,grid,cv2):
 h,w=grid;lab=cv2.cvtColor(np.asarray(rgb,dtype=np.uint8),cv2.COLOR_RGB2LAB)[:h*14,:w*14,:]
 if lab.shape[:2]!=(h*14,w*14):raise ValueError('GRID_GEOMETRY')
 return lab.reshape(h,14,w,14,3).mean(axis=(1,3)).reshape(h*w,3).astype(np.float32)/255.
def chroma_maps(d,delta,src,keep,grid):
 delta=np.asarray(delta,np.float32);src=np.asarray(src);keep=np.asarray(keep,dtype=bool);h,w=grid
 if not keep.any():raise ValueError('EMPTY_FOREGROUND')
 global_center=np.median(delta[keep],axis=0);centers=np.repeat(global_center[None,:],4,axis=0);counts=[];fallback=[]
 for k in range(4):
  valid=keep&(src==k);counts.append(int(valid.sum()));fallback.append(int(valid.sum())<16)
  if valid.sum()>=16:centers[k]=np.median(delta[valid],axis=0)
 res=delta-centers[src];global_res=delta-global_center;ab=np.sum(res[:,1:]**2,axis=1);glob=np.sum(global_res[:,1:]**2,axis=1);raw=np.sum(delta[:,1:]**2,axis=1);lum=res[:,0]**2;wrong=np.roll(ab.reshape(h,w),(h//2,w//2),axis=(0,1)).ravel();d=np.asarray(d,np.float32)
 return {'identity_1nn':d,'centered_chroma':d+.5*ab,'global_chroma':d+.5*glob,'uncentered_chroma':d+.5*raw,'shifted_chroma':d+.5*wrong,'centered_luminance':d+.5*lum,'chroma_only':ab}, {'counts':counts,'fallback':fallback,'centers':centers.tolist(),'global_center':global_center.tolist()}
