"""Select dense foreground support from the supplied normal reference images."""
import numpy as np
from PIL import Image

from local_branch import native
from support import reliability


def normal_confidence(masker,image):
    rgb=np.asarray(image.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
    features=native.legacy.encode(masker,[rgb],raw=True)
    mask=native.legacy.geometry.foreground_mask(features[0],native.legacy.BACK).reshape(32,32)
    return reliability(rgb,mask)


def full_support(confidences):
    if not confidences:
        raise ValueError("At least one normal reference is required.")
    return float(np.mean(confidences)) < .25
