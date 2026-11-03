"""Synthetic source grouping and misalignment invariants."""
import numpy as np
from rotation_source_agreement_v1 import discordance,mismatch
x=np.zeros((4,3,4),dtype=np.int8);assert np.all(discordance(x)==0)
x=np.stack([np.full((3,4),k,dtype=np.int8) for k in range(4)]);assert np.all(discordance(x)==.75)
y=np.stack([(np.arange(12).reshape(3,4)+k)%4 for k in range(4)]).astype(np.int8);z=mismatch(y)
for k in range(4):assert np.array_equal(np.sort(y[k].ravel()),np.sort(z[k].ravel()))
assert np.array_equal(z[0],y[0]) and not np.array_equal(z[1],y[1]);grid=np.arange(12).reshape(3,4)
for k in range(4):assert np.array_equal(np.rot90(np.rot90(grid,k),-k),grid)
ends=np.array([8,16,24,32]);assert np.array_equal(np.searchsorted(ends,[0,7,8,15,16,23,24,31],side='right'),[0,0,1,1,2,2,3,3])
print('SOURCE_CONSISTENCY_SYNTHETIC_PASS grouping, discordance, mismatch, inverse geometry')
