"""Synthetic nearest-cycle gap and fixed permutation invariants."""
import numpy as np
from mutual_gap_features_v1 import gap,shift
a=np.array([.4,.2,.8,.5],dtype=np.float32);b=np.array([.1,.2,.9,.3],dtype=np.float32);g=gap(a,b);assert np.allclose(g,[.3,0,0,.2]) and np.all(g>=0)
x=np.arange(20,dtype=np.float32);y=shift(x,(4,5));assert sorted(x)==sorted(y) and np.array_equal(y.reshape(4,5),np.roll(x.reshape(4,5),(2,2),axis=(0,1)))
try:gap([1.],[float('nan')])
except ValueError:pass
else:raise AssertionError('nonfinite must be rejected')
print('MUTUAL_GAP_SYNTHETIC_PASS nonnegative shortfall, fixed permutation, invalid input')
