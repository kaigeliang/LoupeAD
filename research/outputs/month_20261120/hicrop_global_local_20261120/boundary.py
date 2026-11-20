"""Local linear RGB-guided interpolation for HiCrop distance maps."""
import cv2
import numpy as np

from readout import core


def mean_filter(x):
    return cv2.boxFilter(x,cv2.CV_32F,(17,17),normalize=True,borderType=cv2.BORDER_REFLECT)


class ColorGuide:
    def __init__(self,rgb):
        self.rgb=np.asarray(rgb,np.float32)/255.
        self.mean=mean_filter(self.rgb)
        h,w,c=self.rgb.shape
        cov=np.empty((h,w,c,c),np.float32)
        for i in range(c):
            for j in range(i,c):
                x=mean_filter(self.rgb[:,:,i]*self.rgb[:,:,j])-self.mean[:,:,i]*self.mean[:,:,j]
                if i==j:
                    x+=.04**2
                cov[:,:,i,j]=x
                cov[:,:,j,i]=x
        self.inverse=np.linalg.inv(cov)

    def project(self,signal):
        avg=mean_filter(signal)
        cross=mean_filter(self.rgb*signal[:,:,None])-self.mean*avg[:,:,None]
        coeff=np.einsum("...ij,...j->...i",self.inverse,cross,optimize=False)
        bias=avg-(coeff*self.mean).sum(axis=-1)
        pred=(mean_filter(coeff)*self.rgb).sum(axis=-1)+mean_filter(bias)
        return np.clip(pred,0.,2.)


def maps(early,late,size,keep,guide,global_map):
    grid=(early+late)*.5
    canvas=np.zeros((448,448),np.float32)
    count=np.zeros_like(canvas)
    for g,(x,y,x1,y1) in zip(grid,core.canvas_boxes(*size),strict=True):
        canvas[y:y1,x:x1]+=cv2.resize(g,(x1-x,y1-y),interpolation=cv2.INTER_NEAREST)
        count[y:y1,x:x1]+=1
    assert count.min()>=1
    roi=cv2.resize(keep.astype(np.uint8),(448,448),interpolation=cv2.INTER_NEAREST)
    guided=guide.project((canvas/count)*(.5+.5*roi.astype(np.float32)))
    local=(core.stitch(grid,size,np.ones_like(keep))+core.stitch(grid,size,keep))*.5
    return (np.cbrt(local**2 * global_map),guided,np.cbrt(guided**2*global_map))
