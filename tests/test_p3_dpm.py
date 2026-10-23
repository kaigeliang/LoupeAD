import unittest
import numpy as np
import torch
from research.course.p3_dpm import Metric,nearest,combine,objective,make_edit
from research.course.p3_af import combine_grids

class DPM(unittest.TestCase):
    def test_identity(self):
        x=torch.randn(20,8,dtype=torch.float64);m=Metric(8,3).double()
        torch.testing.assert_close(m(x),torch.nn.functional.normalize(x,dim=-1),rtol=0,atol=0)
    def test_nearest_gradient(self):
        torch.manual_seed(2);q=torch.randn(5,8,dtype=torch.double,requires_grad=True);b=torch.randn(11,8,dtype=torch.double,requires_grad=True)
        fn=lambda a,c:nearest(torch.nn.functional.normalize(a,dim=-1),torch.nn.functional.normalize(c,dim=-1),3)[0]
        self.assertTrue(torch.autograd.gradcheck(fn,(q,b)))
    def test_spectral(self):
        m=Metric(8,3);m.V.data.normal_(std=20);m.constrain()
        self.assertLessEqual(float(torch.linalg.svdvals(m.U@m.V.T)[0]),.250001)
    def test_A_readout(self):
        rng=np.random.default_rng(2);a=rng.random((32,32),dtype=np.float32);b=rng.random((48,48),dtype=np.float32)
        fits=[(.3,.12),(.2,.14)];actual=combine(torch.tensor(a)[None],torch.tensor(b)[None],torch.ones(1,32,32),torch.ones(1,48,48),fits)[0].numpy()
        expected=combine_grids(a,b,dict(median=.3,scale=.12),dict(median=.2,scale=.14),48)
        np.testing.assert_allclose(actual,expected,atol=1e-5)
    def test_pair_vs_ordinary(self):
        v=torch.randn(8,4,2,requires_grad=True);t=v.detach().clone();args=(torch.ones(2),torch.ones(2),torch.arange(8).reshape(4,2).flip(1).ravel())
        a,_=objective(v,t,'M5',*args);b,_=objective(v,t,'M7',*args);self.assertNotEqual(float(a),float(b));a.backward();self.assertTrue(torch.isfinite(v.grad).all())
    def test_synthetic_identity_sham(self):
        rgb=np.random.default_rng(2).integers(0,200,(448,448,3),dtype=np.uint8);keep=np.ones((32,32),bool)
        for fam in ['phase','color','copy']:
            a,m,info=make_edit(rgb,keep,'sample',fam,0);b,n,_=make_edit(rgb,keep,'sample',fam,0)
            np.testing.assert_array_equal(a,b);self.assertTrue(info['sham_byte_identical']);self.assertTrue((a!=rgb).any());np.testing.assert_array_equal(a[m==0],rgb[m==0])
if __name__=='__main__':unittest.main()
