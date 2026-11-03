import numpy as np
from lbp_complement_v1 import ordered,scale
x=['c','a','b'];assert ordered(x)==ordered(x[::-1]);assert set(ordered(x))==set(x)
assert scale([2.]*16)==(2.,1e-6)
from skimage.feature import local_binary_pattern
image=np.full((224,224),128,dtype=np.uint8);codes=local_binary_pattern(image,8,1,method='uniform').astype(np.uint8);cells=codes.reshape(14,16,14,16).transpose(0,2,1,3).reshape(196,256);h=np.stack([(cells==b).sum(1)/256 for b in range(10)],axis=1);assert h.shape==(196,10) and np.allclose(h.sum(1),1)
from scipy.spatial.distance import cdist
assert np.max(cdist(h,h,'cityblock').min(axis=1))==0
print('SYNTHETIC_LBP_TEST_PASS')
