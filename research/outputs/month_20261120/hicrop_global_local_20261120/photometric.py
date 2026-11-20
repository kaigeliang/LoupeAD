"""Density ranks of local Lab differences measured on the normal references."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


EDGES = np.array([-32,-20,-12,-7,-4,-2,-1,-.35,.35,1,2,4,7,12,20,32],np.float32)
SIDE = len(EDGES)+1
SIZE = SIDE**3
CONTEXTS = 10
GAIN = np.exp2(np.arange(-127,128,dtype=np.float32)/254.)


def descriptor(rgb):
    lab = cv2.cvtColor(np.asarray(rgb,np.float32)/255.,cv2.COLOR_RGB2LAB)
    background = cv2.GaussianBlur(lab,(0,0),6,borderType=cv2.BORDER_REFLECT)
    bins = np.searchsorted(EDGES,lab-background).astype(np.int32)
    index = (bins[:,:,0]*SIDE+bins[:,:,1])*SIDE+bins[:,:,2]
    lightness = np.clip((background[:,:,0]/20).astype(np.int32),0,4)
    chromatic = background[:,:,1]**2+background[:,:,2]**2 >= 15**2
    return lightness*2+chromatic, index


def counts(rgb):
    context, index = descriptor(rgb)
    return np.bincount((context*SIZE+index).ravel(),minlength=CONTEXTS*SIZE).reshape(CONTEXTS,SIZE)


def ranks(mass):
    density = gaussian_filter(mass.reshape((SIDE,)*3),1,mode="reflect").ravel()
    _, inverse = np.unique(density,return_inverse=True)
    grouped = np.bincount(inverse,weights=mass)
    percentile = 1. - (np.cumsum(grouped)-.5*grouped)/grouped.sum()
    return np.rint((percentile[inverse]-.5)*254).astype(np.int8)


def fit(reference_counts):
    table = np.sum(reference_counts,axis=0,dtype=np.float64)
    marginal = table.sum(0)
    if marginal.sum() == 0:
        raise ValueError("At least one normal reference is required")
    prior = 289*marginal/marginal.sum()
    return ranks(marginal), np.stack([ranks(hist+prior) for hist in table])


def gain(q):
    return GAIN[q.astype(np.int16)+127]
