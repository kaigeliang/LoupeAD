"""Preserve the high-frequency component of a guided crop heatmap in multiscale fusion."""
import cv2
import numpy as np


def fields(local,whole):
    l0=cv2.GaussianBlur(local,(0,0),8,borderType=cv2.BORDER_REFLECT)
    g0=cv2.GaussianBlur(whole,(0,0),8,borderType=cv2.BORDER_REFLECT)
    ratio=np.divide(g0,l0,out=np.zeros_like(g0),where=l0>0)
    return np.cbrt(local**2*g0), local*np.cbrt(ratio)
