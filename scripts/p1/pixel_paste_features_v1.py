"""Deterministic feature-grid-aligned copy/paste from the same normal image."""
import hashlib
import numpy as np

def paste(image,keep,path):
 image=np.asarray(image,dtype=np.uint8);mask=np.asarray(keep,dtype=bool);h,w=mask.shape
 if image.ndim!=3 or image.shape[0]<14*h or image.shape[1]<14*w:raise ValueError('GEOMETRY')
 yy,xx=np.nonzero(mask);points=[(int(y),int(x)) for y,x in zip(yy,xx) if 1<=y<h-1 and 1<=x<w-1]
 if len(points)<2:raise ValueError('NO_FOREGROUND_CENTERS')
 seed=int.from_bytes(hashlib.sha256(('pixel-paste-v1|'+path).encode()).digest()[:8],'big');rng=np.random.default_rng(seed);points=[points[i] for i in rng.permutation(len(points))]
 pair=next(((a,b) for a in points for b in points if max(abs(a[0]-b[0]),abs(a[1]-b[1]))>=5),None)
 if pair is None:raise ValueError('NO_SEPARATED_FOREGROUND_CENTERS')
 (dy,dx),(sy,sx)=pair;ys=slice((dy-1)*14,(dy+2)*14);xs=slice((dx-1)*14,(dx+2)*14);ssy=slice((sy-1)*14,(sy+2)*14);ssx=slice((sx-1)*14,(sx+2)*14)
 output=image.copy();output[ys,xs]=image[ssy,ssx];indices=np.array([y*w+x for y in range(dy-1,dy+2) for x in range(dx-1,dx+2) if mask[y,x]],dtype=np.int64)
 if len(indices)<1:raise ValueError('NO_TARGETS')
 diff=np.any(output!=image,axis=2);outside=diff.copy();outside[ys,xs]=False
 if outside.any():raise ValueError('PIXEL_CHANGE_OUTSIDE')
 return output,indices,{'dest_yx':[dy,dx],'source_yx':[sy,sx],'pixels_changed':int(diff.sum()),'region_hw':[42,42],'target_indices':indices.tolist(),'before_sha256':hashlib.sha256(image.tobytes()).hexdigest(),'after_sha256':hashlib.sha256(output.tobytes()).hexdigest()}
