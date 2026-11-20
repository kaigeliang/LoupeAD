"""Fit a few-shot residual subspace using only synthetic defects and normal illumination pairs."""
import hashlib

import cv2
import numpy as np
from scipy.linalg import eigh


RANK=8
DIMS=768


def rng_for(key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],"little"))


def pair(base,foreground,j,rng):
    h,w=base.shape[:2]
    candidates=np.argwhere(foreground)
    if len(candidates) and rng.random()<.75:
        row,col=candidates[rng.integers(len(candidates))]
        cy=int((row+.5)*h/foreground.shape[0]);cx=int((col+.5)*w/foreground.shape[1])
    else:
        cy=int(rng.integers(h));cx=int(rng.integers(w))
    cx=int(np.clip(cx,32,w-33));cy=int(np.clip(cy,32,h-33))
    illuminated=np.clip((base.astype(np.float32)-127)*rng.uniform(.9,1.1)+127+
                        rng.uniform(-18,18)+rng.uniform(-6,6,3),0,255).astype(np.uint8)
    mask=np.zeros((h,w),np.uint8)
    angle=rng.uniform(0,2*np.pi)
    if j%4==3:
        length=rng.uniform(25,75)
        dx,dy=int(np.cos(angle)*length),int(np.sin(angle)*length)
        cv2.line(mask,(cx-dx,cy-dy),(cx+dx,cy+dy),255,int(rng.integers(3,10)),cv2.LINE_AA)
    else:
        cv2.ellipse(mask,(cx,cy),(int(rng.integers(15,43)),int(rng.integers(7,25))),
                    np.degrees(angle),0,360,255,-1,cv2.LINE_AA)
    alpha=cv2.GaussianBlur(mask.astype(np.float32)/255.,(0,0),1.2)[:,:,None]
    normal=illuminated.astype(np.float32)
    if j%4==0:
        patch=normal+rng.uniform(-70,70,3)
    elif j%4==1:
        patch=np.roll(normal,(int(rng.integers(45,h-45)),int(rng.integers(45,w-45))),axis=(0,1))
    elif j%4==2:
        patch=cv2.GaussianBlur(normal,(0,0),12)+rng.choice((-1,1))*rng.uniform(12,35)
    else:
        patch=normal+rng.choice((-1,1))*rng.uniform(35,90)
    synth=np.clip(normal+alpha*(patch-normal),0,255).astype(np.uint8)
    fraction=cv2.resize(alpha[:,:,0],(32,32),interpolation=cv2.INTER_AREA).ravel()
    selected=np.flatnonzero(fraction>=.1)
    if not len(selected):selected=np.array([int(np.argmax(fraction))])
    if len(selected)>16:selected=rng.choice(selected,16,replace=False)
    return illuminated,synth,selected


def moments(x):
    x=np.asarray(x,np.float64)
    return x.T@x/len(x)


def fit(pairs,shuffle,key):
    rng=rng_for(key)
    plus=[];minus=[]
    for p,n in pairs:
        if shuffle and rng.integers(2):
            p,n=n,p
        plus.append(p);minus.append(n)
    a=moments(np.concatenate(plus))
    b=moments(np.concatenate(minus))
    _,axes=eigh(a,(b+np.eye(DIMS)/DIMS)*.5,subset_by_index=(DIMS-RANK,DIMS-1))
    axes=np.linalg.qr(axes)[0]
    expected=float(np.trace(axes.T@b@axes))
    assert np.allclose(axes.T@axes,np.eye(RANK),atol=1e-9) and 0<=expected<=1.00001
    return axes.astype(np.float32),expected
