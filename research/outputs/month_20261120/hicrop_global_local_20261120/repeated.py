"""Estimate recurrent heatmap responses from similarly shaped components of one RGB query."""
from dataclasses import dataclass
import warnings

import cv2
import numpy as np


SIDE=64


@dataclass
class Part:
    box:tuple
    mask:np.ndarray
    lab:np.ndarray
    pixels:np.ndarray


def components(rgb):
    small=cv2.resize(rgb,(224,224),interpolation=cv2.INTER_AREA)
    lab=cv2.GaussianBlur(cv2.cvtColor(small.astype(np.float32)/255.,cv2.COLOR_RGB2LAB),(0,0),1.4)
    border=np.ones((224,224),bool)
    border[7:-7,7:-7]=False
    points=lab[border]
    center=np.median(points,axis=0)
    cov=np.cov(points.T)+np.eye(3)*25.
    residual=lab-center
    dist=np.sqrt(np.maximum(np.einsum("...i,ij,...j->...",residual,np.linalg.inv(cov),residual),0.))
    limit=np.quantile(dist,.995)
    if limit<=1e-7:return []
    gray=np.minimum(dist*255/limit,255).astype(np.uint8)
    _,mask=cv2.threshold(gray,0,1,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    mask=cv2.morphologyEx(cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel),cv2.MORPH_CLOSE,kernel)
    count,labeled,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    valid=[]
    for j in range(1,count):
        x,y,w,h,area=stats[j]
        if .01*mask.size<=area<=.38*mask.size and 0<x and 0<y and x+w<224 and y+h<224:
            valid.append(j)
    if len(valid)<3:return []
    groups=[[ii for ii in valid if stats[j,4]<=stats[ii,4]<=2*stats[j,4]] for j in valid]
    group=max(groups,key=lambda g:(len(g),sum(stats[j,4] for j in g)))
    if len(group)<3 or sum(stats[j,4] for j in group)<.07*mask.size:return []
    out=[]
    for j in group:
        x,y,w,h,_=stats[j]
        side=min(224,int(np.ceil(1.12*max(w,h))))
        x0=int(np.clip(round(x+w/2-side/2),0,224-side))
        y0=int(np.clip(round(y+h/2-side/2),0,224-side))
        sl=np.s_[y0:y0+side,x0:x0+side]
        member=(labeled[sl]==j).astype(np.uint8)
        shape=cv2.resize(member,(SIDE,SIDE),interpolation=cv2.INTER_NEAREST).astype(bool)
        color=cv2.resize(lab[sl],(SIDE,SIDE),interpolation=cv2.INTER_LINEAR)
        pixels=cv2.resize(member,(2*side,2*side),interpolation=cv2.INTER_NEAREST).astype(bool)
        out.append(Part((2*x0,2*y0,2*(x0+side),2*(y0+side)),shape,color,pixels))
    return out


def warp(array,mat,how=cv2.INTER_LINEAR):
    return cv2.warpAffine(array,mat,(SIDE,SIDE),flags=how,borderMode=cv2.BORDER_CONSTANT,borderValue=0)


def setup(rgb):
    parts=components(rgb)
    if not parts:return [],[]
    angles=[cv2.getRotationMatrix2D(((SIDE-1)/2,(SIDE-1)/2),a,1.) for a in range(0,360,45)]
    variants=[[(warp(p.mask.astype(np.uint8),m,cv2.INTER_NEAREST).astype(bool),warp(p.lab,m)) for m in angles] for p in parts]
    links=[]
    for i,p in enumerate(parts):
        targets=[]
        for j,q in enumerate(parts):
            if i==j:continue
            candidates=[]
            for idx,(mask,lab) in enumerate(variants[j]):
                common=p.mask&mask
                overlap=common.sum()/max(1,int((p.mask|mask).sum()))
                if overlap>=.65:
                    color=float(np.mean(np.abs(p.lab[common]-lab[common])))
                    candidates.append((round(float(overlap),4),-color,-idx))
            if candidates:
                _,_,idx=max(candidates)
                targets.append((j,angles[-idx],variants[j][-idx][0]))
        links.append(targets)
    return (parts,links) if any(len(x)>=2 for x in links) else ([],[])


def maps(heat,parts,links):
    outputs=[heat.copy(),heat.copy()]
    if not parts:return outputs
    patches=[]
    medians=[]
    for p in parts:
        x,y,x1,y1=p.box
        patch=cv2.resize(heat[y:y1,x:x1],(SIDE,SIDE),interpolation=cv2.INTER_AREA)
        patches.append(patch)
        medians.append(float(np.median(patch[p.mask])))
    for i,(p,others) in enumerate(zip(parts,links,strict=True)):
        if len(others)<2:continue
        masks=np.stack([m for _,_,m in others])
        common=p.mask&(masks.sum(0)>=2)
        if not common.any():continue
        aligned=np.stack([warp(patches[j],a) for j,a,_ in others])
        constant=np.broadcast_to(np.array([medians[j] for j,_,_ in others])[:,None,None],aligned.shape)
        bias=float(patches[i][p.mask].mean())
        x,y,x1,y1=p.box
        width,height=x1-x,y1-y
        for out,source in zip(outputs,(constant,aligned),strict=True):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",RuntimeWarning)
                expected=np.nanmedian(np.where(masks,source,np.nan),axis=0)
            gain=np.ones((SIDE,SIDE),np.float32)
            den=expected[common]+bias
            rel=np.divide(patches[i][common]+bias,den,out=np.ones_like(den),where=den>0)
            gain[common]=np.sqrt(np.clip(rel,.5,2.))
            mult=cv2.resize(gain,(width,height),interpolation=cv2.INTER_LINEAR)
            use=p.pixels&cv2.resize(common.astype(np.uint8),(width,height),interpolation=cv2.INTER_NEAREST).astype(bool)
            region=out[y:y1,x:x1]
            region[use]=heat[y:y1,x:x1][use]*mult[use]
    return outputs
