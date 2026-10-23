import unittest
import torch
from scripts.course.train_p3_dpm import MultiMetric,distances
from research.course.p3_dpm import Metric,nearest
class Training(unittest.TestCase):
    def test_batched_six_arm_gradient_equivalence(self):
        torch.manual_seed(3);x=torch.randn(7,8,dtype=torch.double);b=torch.randn(11,8,dtype=torch.double)
        stacked=MultiMetric(7,8,3).double();stacked.V.data.normal_(std=.02)
        actual=distances(stacked(x),stacked(b),3);actual.sum().backward()
        for i in range(6):
            single=Metric(8,3).double();single.U.data.copy_(stacked.U[i]);single.V.data.copy_(stacked.V[i])
            expected,_=nearest(single(x),single(b),3);expected.sum().backward()
            torch.testing.assert_close(actual[i],expected,rtol=1e-10,atol=1e-10)
            torch.testing.assert_close(stacked.U.grad[i],single.U.grad,rtol=1e-9,atol=1e-9)
            torch.testing.assert_close(stacked.V.grad[i],single.V.grad,rtol=1e-9,atol=1e-9)
if __name__=='__main__':unittest.main()
