import unittest
import numpy as np
from scripts.p3_diagnosis.reference import nearest_two,source_statistics
from scripts.p3_diagnosis.attribute import flip,region_counts
class DiagnosisTests(unittest.TestCase):
    def test_blocked_exact_neighbours(self):
        rng=np.random.default_rng(4);q=rng.normal(size=(9,7)).astype('f');b=rng.normal(size=(17,7)).astype('f')
        q/=np.linalg.norm(q,axis=1,keepdims=True);b/=np.linalg.norm(b,axis=1,keepdims=True)
        a,c=nearest_two(q,b,block=3);expected=np.sort(np.maximum(0,1-q@b.T),axis=1)
        np.testing.assert_allclose(a,expected[:,0],atol=1e-6);np.testing.assert_allclose(c,expected[:,1],atol=1e-6)
    def test_source_tie_credit_and_ordinary_control(self):
        d=np.array([[.1,.3],[.1,.2],[.4,.6],[.7,.8]])
        second=d+.01;r=source_statistics(d,second,[],np.ones(2,bool))
        self.assertAlmostEqual(r['source_0_share'],.25);self.assertAlmostEqual(r['source_1_share'],.75)
        self.assertAlmostEqual(r['gap_mean'],.05);self.assertAlmostEqual(r['ordinary_gap_mean'],.005)
    def test_decision_semantics(self):
        self.assertEqual(flip(True,False,True),'lost_TP');self.assertEqual(flip(False,False,True),'corrected_FP')
        self.assertEqual(flip(True,True,False),'rescued_FN');self.assertEqual(flip(False,True,False),'introduced_FP')
    def test_rejected_geometry_no_support(self):
        self.assertFalse(region_counts({'reasons':['reject'],'boxes':None},(448,448)).any())
        n=region_counts({'reasons':[],'boxes':[[0,0,100,100],[50,50,150,150]]},(448,448))
        self.assertEqual(n[70,70],2);self.assertEqual(n[13,20],0);self.assertEqual(n[14,20],1)
if __name__=='__main__':unittest.main()
