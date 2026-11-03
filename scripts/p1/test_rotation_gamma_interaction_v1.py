"""Numerical and association invariants on synthetic matrices only."""
import numpy as np
from rotation_gamma_interaction_v1 import components,fit_scale
base=np.arange(4)[:,None]+np.array([-.2,0.,.2])[None,:];x=components(base);assert x['interaction']<1e-14 and x['shuffled']>0
inter=base.copy();inter[1,0]+=.5;assert components(inter)['interaction']>.01
constant=np.ones((4,3));z=components(constant);assert z['interaction']==z['shuffled']==z['rotation_dispersion']==z['brightness_dispersion']==0
f=fit_scale([1.]*16);assert f['median']==1. and f['scale']==1e-6 and f['scale_floored']
try:components(np.full((4,3),np.nan))
except ValueError:pass
else:raise AssertionError('NONFINITE_NOT_REJECTED')
print('INTERACTION_SYNTHETIC_PASS additive, interaction, permutation, scale-floor, nonfinite')
