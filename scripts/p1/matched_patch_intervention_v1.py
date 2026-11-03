"""Fixed-grid tensor intervention and intervention-response score."""
import numpy as np

def source_location(index,offsets,grids):
 j=int(np.searchsorted(offsets,index,side='right')-1)
 if j<0 or j>=len(grids):raise ValueError('BANK_INDEX')
 local=int(index-offsets[j]);h,w=grids[j]
 if not 0<=local<h*w:raise ValueError('LOCAL_INDEX')
 return j,local//w,local%w

def replace(query,ref,q_yx,r_yx):
 qy,qx=q_yx;ry,rx=r_yx;out=query.clone();ys=slice(qy*14,(qy+1)*14);xs=slice(qx*14,(qx+1)*14);sy=slice(ry*14,(ry+1)*14);sx=slice(rx*14,(rx+1)*14);out[:,ys,xs]=ref[:,sy,sx];return out

def scores(base,before,after,wrong):
 return {'identity_1nn':float(base),'matched_response':float(base+max(before-after,0.)),'wrong_response':float(base+max(before-wrong,0.)),'response_only':float(max(before-after,0.)),'top_score':float(before)}
