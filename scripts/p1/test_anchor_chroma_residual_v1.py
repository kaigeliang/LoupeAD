import numpy as np,cv2
from anchor_chroma_residual_v1 import lab_grid,chroma_maps
x=np.zeros((56,56,3),np.uint8);z=lab_grid(x,(4,4),cv2);assert z.shape==(16,3) and np.allclose(z,z[0]);src=np.tile(np.arange(4),16);keep=np.ones(64,bool);delta=np.ones((64,3),np.float32)*.2;delta[0,1]+=.3
m,r=chroma_maps(np.ones(64,np.float32)*.1,delta,src,keep,(8,8));assert m['centered_chroma'][0]>m['centered_chroma'][1] and all(not x for x in r['fallback'])
a,_=chroma_maps(np.ones(64,np.float32)*.1,delta+.1,src,keep,(8,8));assert np.allclose(m['centered_chroma'],a['centered_chroma'],atol=1e-6)
print('ANCHOR_CHROMA_SYNTHETIC_TEST_PASS')
