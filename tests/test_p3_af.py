"""Geometry, rejection-accounting and synthetic-source guards for D043."""
import unittest
import numpy as np
from research.course.p3_af import stress, shift_gt, selective, synthetic, combine_grids, scale50

class TestAF(unittest.TestCase):
    def test_shift_coordinates(self):
        a=np.zeros((448,448,3),np.uint8);a[100,100]=255
        g=np.zeros((448,448),bool);g[100,100]=True
        self.assertTrue((stress(a,'shift_12_m8')[92,112]==255).all())
        self.assertTrue(shift_gt(g,'shift_12_m8')[92,112])
        g[:]=False;g[0,0]=True
        self.assertEqual(shift_gt(g,'shift_12_m8').sum(),0)
    def test_reject_not_positive(self):
        v=selective([0,1,2,3],1,1,.5)
        self.assertEqual(v.tolist(),[0,2,1,1])
        self.assertEqual(selective([1,1.01],1,1,0).tolist(),[0,1])
    def test_shared_geometry_and_scale(self):
        f=scale50(np.arange(50))
        a=combine_grids(np.ones((32,32)),np.ones((48,48)),f,f,48)
        self.assertTrue(np.allclose(a,(1-f['median'])/f['scale']))
        with self.assertRaises(ValueError):scale50(np.ones(50))
    def test_synthetic_reproducible_without_real_gt(self):
        rgb=np.full((448,448,3),100,np.uint8)
        for family in ['cutpaste','scar']:
            a,occ,_=synthetic(rgb,np.ones((32,32)),family,0,'only-normal-id')
            b,occ2,_=synthetic(rgb,np.ones((32,32)),family,0,'only-normal-id')
            self.assertTrue(np.array_equal(a,b));self.assertTrue(np.array_equal(occ,occ2))
            self.assertTrue((occ>=.1).any());self.assertTrue((occ==0).any())
    def test_brightness_round_clip(self):
        a=np.full((448,448,3),250,np.uint8)
        self.assertEqual(stress(a,'bright_130').max(),255)
        self.assertEqual(stress(a,'dim_070').max(),175)

if __name__=='__main__':unittest.main()
