import numpy as np
from pixel_paste_features_v1 import paste
rng=np.random.default_rng(3);im=rng.integers(0,256,size=(168,168,3),dtype=np.uint8);keep=np.ones((12,12),dtype=bool)
a,idx,meta=paste(im,keep,'normal/test');b,idx2,meta2=paste(im,keep,'normal/test');assert np.array_equal(a,b) and np.array_equal(idx,idx2) and meta==meta2 and len(idx)==9 and meta['pixels_changed']>0
for bad in (np.zeros((12,12),dtype=bool),np.ones((2,2),dtype=bool)):
 try:paste(im,bad,'x')
 except ValueError:pass
 else:raise AssertionError('invalid foreground did not fail')
print('PIXEL_PASTE_SYNTHETIC_TEST_PASS')
