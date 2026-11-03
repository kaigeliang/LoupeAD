"""Synthetic geometry invariants with a test-only numpy normalizer."""
import sys,types,numpy as np
m=types.ModuleType('trace_core');m.normalize_features=lambda x:np.asarray(x,dtype=np.float32)/np.linalg.norm(x,axis=1,keepdims=True);sys.modules['trace_core']=m
from anchor_edge_features_v1 import edges,shifted
x=np.tile(np.array([[1.,2.,3.]],np.float32),(9,1));e=edges(x,(3,3));assert e.shape==(9,4,3) and np.max(np.abs(e))==0
x=np.stack([np.array([i+1,2,3],np.float32) for i in range(12)]);e=edges(x,(3,4));c=m.normalize_features(x).reshape(3,4,3);assert np.allclose(e[5,0],c[0,1]-c[1,1]) and np.allclose(e[5,1],c[1,2]-c[1,1]) and np.allclose(e[5,2],c[2,1]-c[1,1]) and np.allclose(e[5,3],c[1,0]-c[1,1]);assert np.allclose(e[0,0],0) and np.allclose(e[0,3],0)
s=shifted(e,(3,4));assert np.allclose(s.reshape(3,4,4,3),np.roll(e.reshape(3,4,4,3),(1,2),axis=(0,1)));assert sorted(map(tuple,e.reshape(12,-1)))==sorted(map(tuple,s.reshape(12,-1)))
print('ANCHOR_EDGE_SYNTHETIC_PASS: cardinal directions, border replication, permutation preservation')
