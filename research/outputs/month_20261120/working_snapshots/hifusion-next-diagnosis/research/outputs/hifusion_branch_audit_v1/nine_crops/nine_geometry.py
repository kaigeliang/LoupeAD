import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

def boxes(w,h):
    cw,ch=round(2*w/5),round(2*h/5)
    return [(x,y,x+cw,y+ch) for y in (0,round((h-ch)/2),h-ch)
            for x in (0,round((w-cw)/2),w-cw)]

def stitch(grids,wh,keep):
    w,h=wh
    canvas=np.zeros((448,448),np.float32)
    counts=np.zeros_like(canvas)
    for grid,box in zip(grids,boxes(w,h),strict=True):
        x0,y0,x1,y1=[round(v*448/d) for v,d in zip(box,(w,h,w,h))]
        canvas[y0:y1,x0:x1]+=cv2.resize(grid,(x1-x0,y1-y0),interpolation=cv2.INTER_LINEAR)
        counts[y0:y1,x0:x1]+=1
    assert counts.min()>=1
    fg=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST)
    return gaussian_filter(canvas/counts*fg,4).astype(np.float32)
