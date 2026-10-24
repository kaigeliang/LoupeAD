import unittest
import numpy as np
from scripts.normal_subspace.core import fit_pca,residual,scale50,readout
class Tests(unittest.TestCase):
    def test_affine_normal_span_and_orthogonal_defect(self):
        rng=np.random.default_rng(1);x=np.column_stack([rng.normal(size=(100,2)),np.ones(100)*3,np.zeros((100,2))]);mu,c,r,e=fit_pca(x)
        self.assertEqual(r,2);self.assertLess(residual(x,mu,c).max(),1e-10)
        q=x[:5].copy();q[:,3]=2;np.testing.assert_allclose(residual(q,mu,c),2,atol=1e-10)
    def test_rotation_invariance(self):
        rng=np.random.default_rng(7);x=rng.normal(size=(100,5))*[3,1,.1,.001,.0001];z=np.linalg.qr(rng.normal(size=(5,5)))[0];mu,c,r,e=fit_pca(x);m2,c2,r2,e2=fit_pca(x@z);self.assertEqual(r,r2);np.testing.assert_allclose(residual(x,mu,c),residual(x@z,m2,c2),atol=1e-10)
    def test_threshold_strict_ties(self):
        v=np.column_stack([np.arange(50),np.arange(50)*2]);p={'top':scale50(v[:,0]),'max':scale50(v[:,1])};s=readout(v,p);tau=sorted(s)[48];self.assertEqual(int((s>tau).sum()),1)
    def test_degenerate_calibration_blocks(self):
        with self.assertRaises(ValueError):scale50(np.ones(50))
if __name__=='__main__':unittest.main()
