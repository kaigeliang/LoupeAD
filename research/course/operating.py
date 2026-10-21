"""Fixed point-operating masks; ranking metrics remain on continuous heatmaps."""
import cv2
import numpy as np


def operating_mask(amap,threshold,configuration):
    raw=np.asarray(amap)>threshold
    if configuration.startswith('template'):
        return cv2.morphologyEx(raw.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8),borderType=cv2.BORDER_REFLECT_101).astype(bool)
    return raw
