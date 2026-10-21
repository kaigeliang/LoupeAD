"""Streaming pixel metrics with explicit binning error checks and normal-only thresholds."""
import math
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score, average_precision_score


def threshold(normal_scores, alpha=.05):
    s=np.asarray(normal_scores,dtype=float)
    if not len(s) or not np.isfinite(s).all():raise ValueError('Finite normal calibration scores required')
    rank=math.ceil((len(s)+1)*(1-alpha))
    if rank>len(s):raise ValueError('Insufficient independent normals for requested alpha')
    return float(np.sort(s)[rank-1])


def wilson(k,n):
    z=1.959963984540054;p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0,center-r),min(1,center+r)]


def image_metrics(labels,scores,normal_calibration,alpha=.05):
    y=np.asarray(labels,dtype=bool);s=np.asarray(scores,dtype=float);t=threshold(normal_calibration,alpha)
    pred=s>t;nn=int((~y).sum());na=int(y.sum());fp=int(pred[~y].sum());tp=int(pred[y].sum())
    return dict(image_auroc=float(roc_auc_score(y,s)),image_ap=float(average_precision_score(y,s)),threshold=t,fpr=fp/nn,fpr_wilson95=wilson(fp,nn),recall=tp/na,normal_images=nn,anomaly_images=na,false_positive_images=fp,false_negative_images=na-tp,true_positive_images=tp,calibration_normals=len(normal_calibration),target_calibration_alpha=alpha)


class PixelHistogram:
    def __init__(self,lo,hi,bins=65536):
        self.lo=float(lo);self.hi=float(hi);self.bins=bins
        self.positive=np.zeros(bins,dtype=np.int64);self.negative=np.zeros(bins,dtype=np.int64);self.region_mass=np.zeros(bins,dtype=np.float64);self.regions=0
    def add(self,scores,gt):
        s=np.asarray(scores,dtype=np.float64);gt=np.asarray(gt,dtype=bool)
        assert s.shape==gt.shape and np.isfinite(s).all()
        scale=(self.bins-1)/(self.hi-self.lo) if self.hi>self.lo else 0
        indices=np.clip(((s-self.lo)*scale).astype(np.int64),0,self.bins-1)
        self.positive+=np.bincount(indices[gt],minlength=self.bins);self.negative+=np.bincount(indices[~gt],minlength=self.bins)
        cc,n=label(gt,np.ones((3,3)))
        if n:
            areas=np.bincount(cc.reshape(-1));mass=1/areas[cc[gt]]
            self.region_mass+=np.bincount(indices[gt],weights=mass,minlength=self.bins);self.regions+=n
    def result(self):
        active=(self.positive+self.negative)>0
        pos=self.positive[active][::-1];neg=self.negative[active][::-1];mass=self.region_mass[active][::-1]
        tp=np.cumsum(pos,dtype=np.int64);fp=np.cumsum(neg,dtype=np.int64);npositive=int(tp[-1]);nnegative=int(fp[-1])
        if not npositive or not nnegative or not self.regions:raise ValueError('Pixel metrics require normal and anomalous pixels and components')
        tpr=np.r_[0,tp/npositive];fpr=np.r_[0,fp/nnegative];pro=np.r_[0,np.cumsum(mass)/self.regions]
        def area(limit):
            # Restrict each positive-width interval to integration limit. Vertical
            # intervals retain PRO at their top before the next FPR interval.
            dx=np.diff(fpr);keep=(dx>0)&(fpr[:-1]<limit)
            x0=fpr[:-1][keep];x1=np.minimum(fpr[1:][keep],limit);y0=pro[:-1][keep]
            y1=y0+(pro[1:][keep]-y0)*(x1-x0)/dx[keep]
            return float(np.sum((x1-x0)*(y0+y1)*.5)/limit)
        return dict(pixel_auroc=float(np.trapz(tpr,fpr)),pixel_ap=float(np.sum(pos/npositive*tp/(tp+fp))),aupro_005=area(.05),aupro_030=area(.30),regions=self.regions,anomaly_pixels=npositive,normal_pixels=nnegative,histogram_bins=self.bins,score_bin_width=(self.hi-self.lo)/max(1,self.bins-1),integration='8-connected equal-region PRO; linearly interpolated FPR limits; normalized areas',metric_resolution=[448,448])
