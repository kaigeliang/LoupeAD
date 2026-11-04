"""Small CPU regression checks for geometry, readout and pixel histogram semantics."""
import unittest
import os
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from core import boxes,local_map,top1,keep_mask,distances,bank,template_map
from evaluate import histogram,metrics


class ContractTests(unittest.TestCase):
    def test_overlap_and_coordinates(self):
        for hw in [(448,448),(1070,1404),(17,43)]:
            maps=[np.full((3,5),i+1.) for i in range(4)]
            actual=local_map(maps,hw,np.ones((3,5),bool))
            expected=np.zeros(hw);n=np.zeros(hw)
            for i,(x0,y0,x1,y1) in enumerate(boxes(hw)):
                expected[y0:y1,x0:x1]+=i+1;n[y0:y1,x0:x1]+=1
            self.assertTrue((n>0).all());np.testing.assert_allclose(actual,expected/n)
            self.assertEqual(actual[0,0],1);self.assertEqual(actual[-1,-1],4)

    def test_mask_is_projected_and_not_local_pca(self):
        m=local_map([np.ones((2,2))]*4,(28,28),np.array([[1,0],[0,1]],bool))
        self.assertEqual(m[1,-1],0);self.assertEqual(m[1,1],1)

    def test_official_top_denominator(self):
        v=np.zeros(1000);v[:3]=[1,2,3]
        self.assertEqual(top1(v),.6)
        self.assertEqual(top1(np.array([1.,2.])),2.)

    def test_distance_units_and_mask(self):
        f=np.array([[1,0],[0,1]],np.float32);i=bank([f])
        q=np.array([[1,0],[-1,0],[1,1],[0,-1]],np.float32)
        d=distances(i,q,(2,2),np.array([[True,False],[True,True]]))
        np.testing.assert_allclose(d,[[0,0],[1-1/np.sqrt(2),1]],atol=2e-7)
        self.assertTrue(keep_mask(q,(2,2),False).all())

    def test_template_no_ecc_and_aspect(self):
        q=np.ones((14,28,3));refs=[np.zeros_like(q),np.ones((28,14,3))]
        m,selected,resized=template_map(q,refs,(40,80))
        self.assertEqual(selected,1);self.assertEqual(resized,[False,True]);self.assertTrue((m==0).all())

    def test_histogram_ties_and_normal_pixels(self):
        x=np.array([0,.2,.2,.5,.5,1.]);y=np.array([0,0,1,1,0,1],bool)
        p,n=histogram(x,y,65536,(0,1));result=metrics(p,n)
        self.assertAlmostEqual(result['pixel_auroc'],roc_auc_score(y,x))
        self.assertAlmostEqual(result['pixel_ap'],average_precision_score(y,x))
        self.assertEqual(result['negative_pixels'],3)
        with self.assertRaises(ValueError):histogram(np.array([3]),np.array([True]),65536,(0,1))

    def test_decoupled_output_keeps_localization(self):
        from decoupled import predict,calibrate
        hi=np.zeros((100,100));hi[30:50,30:50]=1
        lo=np.full((100,100),.1)
        threshold=calibrate(np.linspace(.15,.25,20))
        a=predict(hi,lo,threshold)
        self.assertFalse(a['is_anomaly'])
        np.testing.assert_array_equal(a['anomaly_map'],hi)
        self.assertAlmostEqual(a['image_score'],.1)
        lo[30:50,30:50]=1
        self.assertTrue(predict(hi,lo,threshold)['is_anomaly'])

    def test_decoupled_budget_and_geometry(self):
        from decoupled import predict,calibrate
        with self.assertRaises(ValueError):calibrate(np.zeros(19))
        with self.assertRaises(ValueError):predict(np.zeros((10,10)),np.zeros((10,11)),.2)
        with self.assertRaises(ValueError):predict(np.zeros((10,10)),np.full((10,10),np.nan),.2)

    @unittest.skipUnless(os.environ.get('CROP_TEST_GPU')=='1','explicit synthetic GPU check only')
    def test_exhaustive_gpu_matches_cpu(self):
        import torch
        torch.backends.cuda.matmul.allow_tf32=False
        rng=np.random.default_rng(811)
        f=rng.normal(size=(17000,384)).astype(np.float32)
        q=np.concatenate([f[:4],rng.normal(size=(270,384)).astype(np.float32)])
        cpu=bank([f]);gpu=bank([f],gpu=True)
        a=distances(cpu,q,(2,137));b=distances(gpu,q,(2,137))
        np.testing.assert_allclose(a,b,atol=2e-5,rtol=0)
        self.assertTrue((b>=0).all())


if __name__=='__main__':unittest.main()
