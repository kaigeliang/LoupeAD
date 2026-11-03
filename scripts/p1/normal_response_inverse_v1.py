"""Fixed response-kernel identification and nonnegative regularized inverse."""
import numpy as np
from scipy.ndimage import gaussian_filter

def locs(grid):
 h,w=grid;return [(h//4,w//4),(h//4,3*w//4),(3*h//4,w//4),(3*h//4,3*w//4)]
def edit(t,grid,loc,family,torch):
 h,w=grid;y,x=loc
 if not (0<=y<h and 0<=x<w):raise ValueError('POSITION')
 mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None];raw=(t.cpu()*std+mean).clamp(0,1);out=raw.clone();ys=slice(y*14,(y+1)*14);xs=slice(x*14,(x+1)*14);region=raw[:,ys,xs]
 if family=='fit_bright':out[:,ys,xs]=(region+.2).clamp(0,1)
 elif family=='validation_checker':
  gy,gx=torch.meshgrid(torch.arange(14),torch.arange(14),indexing='ij');pattern=torch.where((gy+gx)%2==0,.2,-.2);out[:,ys,xs]=(region+pattern.unsqueeze(0)).clamp(0,1)
 else:raise ValueError('FAMILY')
 changed=(out!=raw);outside=changed.clone();outside[:,ys,xs]=False
 if outside.any():raise ValueError('OUTSIDE_INTERVENTION')
 result=t.cpu().clone();result[:,ys,xs]=(out[:,ys,xs]-mean)/std
 if not torch.equal(result[:, :y*14, :],t.cpu()[:, :y*14, :]):raise ValueError('OUTSIDE_TENSOR_CHANGE')
 return result,int(changed.sum())
def window(y,loc,r=4):
 h,w=y.shape;cy,cx=loc
 if cy-r<0 or cx-r<0 or cy+r>=h or cx+r>=w:raise ValueError('WINDOW_BOUNDS')
 return y[cy-r:cy+r+1,cx-r:cx+r+1]
def kernel(examples):
 patches=[];coverage=[]
 for y,pos in examples:
  y=np.asarray(y,np.float64);total=float(y.sum())
  if not np.isfinite(total) or total<=1e-12:raise ValueError('ZERO_RESPONSE')
  a=window(y,pos);patches.append(a/total);coverage.append(float(a.sum()/total))
 k=np.mean(patches,axis=0)
 if np.linalg.norm(k)<=1e-12:raise ValueError('ZERO_KERNEL')
 return k.astype(np.float32),np.asarray(coverage)
def operator(k,grid):
 h,w=grid;n=h*w;r=k.shape[0]//2;K=np.zeros((n,n),dtype=np.float32)
 for p in range(n):
  y,x=divmod(p,w)
  for dy in range(-r,r+1):
   for dx in range(-r,r+1):
    yy,xx=y+dy,x+dx
    if 0<=yy<h and 0<=xx<w:K[yy*w+xx,p]=k[dy+r,dx+r]
  norm=np.linalg.norm(K[:,p])
  if norm<=1e-12:raise ValueError('ZERO_COLUMN')
  K[:,p]/=norm
 return K
def evaluate(k,ys,grid):
 h,w=grid;Y=np.stack([x.ravel() for x in ys],axis=1).astype(np.float32);norm=np.linalg.norm(Y,axis=0,keepdims=True)
 if np.any(norm<=1e-12):raise ValueError('ZERO_VALIDATION_RESPONSE')
 Y/=norm;K=operator(k,grid);order=np.roll(np.arange(h*w).reshape(h,w),(h//2,w//2),axis=(0,1)).ravel();W=K[:,order];lam=.1
 def inverse(M):
  bound=float(np.max(np.sum(np.abs(M),axis=0))*np.max(np.sum(np.abs(M),axis=1)));step=1./(bound+lam);X=np.zeros_like(Y)
  for _ in range(20):X=np.maximum(X+step*(M.T@(Y-M@X)-lam*X),0.)
  return X
 return {'raw':np.argmax(Y,axis=0),'gaussian':np.asarray([np.argmax(gaussian_filter(Y[:,i].reshape(h,w),1.)) for i in range(Y.shape[1])]),'matched':np.argmax(K.T@Y,axis=0),'inverse':np.argmax(inverse(K),axis=0),'shifted_inverse':np.argmax(inverse(W),axis=0),'column_norm_error':float(np.max(np.abs(np.linalg.norm(K,axis=0)-1))),'shuffled_column_norm_error':float(np.max(np.abs(np.linalg.norm(W,axis=0)-np.linalg.norm(K[:,order],axis=0))))}
