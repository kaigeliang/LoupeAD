import unittest
import numpy as np
from research.course.p3_rdr_v1 import norm,evidence,source_fit,strict_scale,zscore
class RDR(unittest.TestCase):
 def test_identical_views(self):
  x=norm(np.random.default_rng(1).normal(size=(8,4)));j=np.arange(8);v=evidence(x,x,x,x,j,j,j)
  for a in v:self.assertEqual(float(v[a].max()),0)
 def test_normal_reference_cancels(self):
  rng=np.random.default_rng(2);h=norm(rng.normal(size=(8,4)));l=norm(rng.normal(size=(8,4)));j=np.arange(8)
  v=evidence(h,l,h,l,j,j,j);self.assertEqual(float(v['R5'].max()),0);self.assertGreater(float(v['R3'].max()),0)
 def test_shuffle_breaks_correspondence(self):
  rng=np.random.default_rng(2);h=norm(rng.normal(size=(8,4)));l=norm(rng.normal(size=(8,4)));j=np.arange(8)
  v=evidence(h,l,h,l,j,j,j[::-1]);self.assertGreater(float(v['R7'].mean()),0)
 def test_independent_residual(self):
  h=np.eye(3,dtype=np.float32);l=np.roll(h,1,axis=0);j=np.arange(3);k=np.array([2,0,1]);v=evidence(h,l,h,l,k,j,j)
  np.testing.assert_allclose(v['R4'],np.linalg.norm((h-h[k])-(l-l[j]),axis=1))
 def test_image_equal_weight_and_fallback(self):
  items=[(np.array([i]*100+[20.]),np.array([0]*100+[1]),np.ones(101,bool)) for i in range(10)]
  f=source_fit(items);self.assertEqual(f['centers'][0],4.5);self.assertEqual(f['centers'][1],20);self.assertTrue(f['fallback'][2])
 def test_no_epsilon_amplification(self):
  f=strict_scale(np.ones(50));self.assertFalse(f['available']);self.assertEqual(zscore(50.,f),0)
 def test_scale_and_finite(self):
  f=strict_scale(np.arange(50));self.assertTrue(f['available']);self.assertEqual(zscore(24.5,f),0)
if __name__=='__main__':unittest.main()
