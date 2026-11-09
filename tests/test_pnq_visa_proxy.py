import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('pnq_proxy',Path(__file__).parents[1]/'scripts/research/pnq_visa_proxy.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class ProjectionTest(unittest.TestCase):
    def test_uncentered_preserves_systematic_shift(self):
        x=np.tile([2.,0.,0.],(10,1));u,e=m.basis(x,1,False)
        self.assertGreater(abs(u[0,0]),.999)
        with self.assertRaises(AssertionError):m.basis(x,1,True)
    def test_removed_direction_and_orthogonal_defect(self):
        d=np.array([[3.,0.,0.],[0.,4.,0.],[0.,0.,0.]])
        s,o=m.projected(d,np.array([[1.],[0.],[0.]]))
        np.testing.assert_allclose(s,[0.,8.,0.]);np.testing.assert_allclose(o[:2],[0.,1.]);self.assertTrue(np.isnan(o[2]))
    def test_energy_decomposition_rotation_invariant(self):
        rng=np.random.default_rng(17);q,_=np.linalg.qr(rng.normal(size=(7,7)));d=rng.normal(size=(20,7))
        s,o=m.projected(d,q[:,:2]);expected=(np.linalg.norm(d,axis=1)**2-np.linalg.norm(d@q[:,:2],axis=1)**2)/2
        np.testing.assert_allclose(s,expected,atol=1e-12)
        self.assertTrue(np.all((o>=0)&(o<=1)))
if __name__=='__main__':unittest.main()
