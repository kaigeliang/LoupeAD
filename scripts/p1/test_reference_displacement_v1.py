import numpy as np
from reference_displacement_v1 import relation,make_maps
h,w=5,6;idx=np.arange(h*w);arr=np.tile(idx,(4,1));src=np.zeros(h*w,dtype=int);r,s=relation(arr,src,[(h,w)]*4,(h,w));assert np.all(r==0) and np.all(s==0)
shift=np.tile(np.roll(idx.reshape(h,w),1,axis=1).ravel(),(4,1));r2,s2=relation(shift,src,[(h,w)]*4,(h,w));assert np.all(r2.reshape(h,w)[:,2:-1]==0) and np.any(r2>0)
m=make_maps(np.ones(h*w),r2,s2,(h,w));assert np.all(m['displacement']>=1) and np.all(m['source_switch']==1) and np.isclose(m['displacement'].sum(),m['shuffled_displacement'].sum())
print('REFERENCE_DISPLACEMENT_TEST_PASS')
