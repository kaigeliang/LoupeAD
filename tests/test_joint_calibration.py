import unittest
import numpy as np
from scripts.joint_calibration.core import distance
class JointCalibrationTest(unittest.TestCase):
 def test_known_neighborhood_and_leave_self_out(self):
  b=np.array([[i,i] for i in range(6)],float)
  self.assertAlmostEqual(distance([5,5],b)[0],2*np.sqrt(2))
  self.assertAlmostEqual(distance([5,5],b,np.array([5]))[0],3*np.sqrt(2))
 def test_evidence_monotonicity_and_axis_symmetry(self):
  b=np.random.default_rng(42).normal(size=(50,2));x=np.array([.2,1.])
  self.assertGreaterEqual(distance(x+[.3,.4],b)[0],distance(x,b)[0])
  self.assertAlmostEqual(distance(x,b)[0],distance(x[::-1],b[:,::-1])[0])
 def test_dominated_normal_evidence_is_zero(self):
  self.assertEqual(distance([0,0],np.ones((50,2)))[0],0)
if __name__=='__main__':unittest.main()
