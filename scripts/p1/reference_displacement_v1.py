"""Local consistency of query-to-same-reference nearest-location fields."""
import numpy as np

def relation(indices,source,ref_grids,query_grid):
 h,w=query_grid;n=h*w;inds=np.asarray(indices,dtype=np.int64).reshape(4,h,w);src=np.asarray(source,dtype=np.int64).reshape(h,w)
 if len(ref_grids)!=4 or np.any(src<0) or np.any(src>3):raise ValueError('INPUTS')
 yy,xx=np.indices((h,w));acc=np.zeros((h,w),np.float32);switch=np.zeros((h,w),np.float32);count=np.zeros((h,w),np.float32)
 for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
  valid=(yy+dy>=0)&(yy+dy<h)&(xx+dx>=0)&(xx+dx<w);ny=np.clip(yy+dy,0,h-1);nx=np.clip(xx+dx,0,w-1)
  for k,(rh,rw) in enumerate(ref_grids):
   ok=valid&(src==k);a=inds[k];ci=a//rw;cx=a%rw;nb=a[ny,nx];dist=np.sqrt(((nb//rw-ci)-dy)**2+((nb%rw-cx)-dx)**2);acc[ok]+=np.minimum(dist[ok]/4.,1.).astype(np.float32)
  switch[valid]+=(src[ny,nx][valid]!=src[valid]);count[valid]+=1
 if np.any(count==0):raise ValueError('NO_NEIGHBORS')
 r=(acc/count).ravel();source_switch=(switch/count).ravel();return r,source_switch

def make_maps(distance,r,switch,grid):
 h,w=grid;d=np.asarray(distance,np.float32);r=np.asarray(r,np.float32);wrong=np.roll(r.reshape(h,w),(h//2,w//2),axis=(0,1)).ravel();return {'identity_1nn':d,'displacement':d*(1.+.5*r),'shuffled_displacement':d*(1.+.5*wrong),'source_switch':d*(1.+.5*switch),'displacement_only':r}
