import torch,numpy as np
from matched_patch_intervention_v1 import source_location,replace,scores
assert source_location(10,[0,6],[(2,3),(2,3)])==(1,1,1)
a=torch.zeros((3,42,56));b=torch.ones((3,42,56));x=replace(a,b,(1,2),(0,0));assert x.sum().item()==3*14*14 and a.sum().item()==0
s=scores(1,.4,.1,.2);assert np.isclose(s['matched_response'],1.3) and np.isclose(s['wrong_response'],1.2) and s['identity_1nn']==1
print('MATCHED_PATCH_TEST_PASS')
