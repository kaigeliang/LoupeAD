"""Estimate foreground reliability and expected object support from normal images."""
import cv2
import numpy as np

from readout import core


def reliability(rgb, mask):
    if mask.all() or not mask.any():
        return 0.
    lab=cv2.cvtColor(np.asarray(rgb,np.float32)/255.,cv2.COLOR_RGB2LAB)
    bins=np.clip(np.floor((lab+np.array([0,128,128],np.float32))/np.array([12.5,32,32],np.float32)),0,7).astype(np.int32)
    index=(bins[:,:,0]*8+bins[:,:,1])*8+bins[:,:,2]
    fg=cv2.resize(mask.astype(np.uint8),(index.shape[1],index.shape[0]),interpolation=cv2.INTER_NEAREST).astype(bool)
    hist=np.array([np.bincount(index[region],minlength=512) for region in (fg,~fg)],np.float64)
    hist/=hist.sum(1,keepdims=True)
    border=np.ones(mask.shape,bool)
    border[1:-1,1:-1]=False
    return float((1-np.minimum(*hist).sum())*(1-mask[border].mean()))


def prior(masks):
    atlas=np.mean(masks,axis=0,dtype=np.float32)
    return cv2.GaussianBlur(atlas,(0,0),1,borderType=cv2.BORDER_REFLECT)


def weight(query,atlas,confidence):
    union=np.maximum(query,atlas).sum()
    overlap=np.minimum(query,atlas).sum()/union if union else 0.
    return 1-.5*confidence*(1-query.astype(np.float32))*(1-overlap*atlas)


def grid_canvas(early,late,size):
    field=np.zeros((448,448),np.float32)
    count=np.zeros_like(field)
    for g,(x,y,x1,y1) in zip((early+late)*.5,core.canvas_boxes(*size),strict=True):
        field[y:y1,x:x1]+=cv2.resize(g,(x1-x,y1-y),interpolation=cv2.INTER_NEAREST)
        count[y:y1,x:x1]+=1
    assert count.min()>=1
    return field/count
