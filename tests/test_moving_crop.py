import unittest
import numpy as np
from scripts.moving_crop.geometry import boxes,canvas_boxes,safe_support,stitch,fuse
class GeometryTests(unittest.TestCase):
    def test_no_silent_clamp_or_padding(self):
        self.assertIsNone(boxes((10,10),(1001,1500)))
        for wh in [(448,448),(1001,1500),(1500,1001)]:
            bs=boxes((224,270),wh);self.assertIsNotNone(bs)
            for x,y,x1,y1 in bs:self.assertTrue(0<=x<x1<=wh[0] and 0<=y<y1<=wh[1])
    def test_round_trip_and_translation(self):
        b=canvas_boxes(boxes((224,260),(448,448)),(448,448))
        moved=canvas_boxes(boxes((236,252),(448,448)),(448,448))
        for a,c in zip(b,moved):self.assertEqual(tuple(c[i]-a[i] for i in range(4)),(12,-8,12,-8))
    def test_constant_stitch_and_whole_fallback(self):
        bs=boxes((224,270),(1001,1500));x,s=stitch(np.ones((4,32,32)),bs,(1001,1500))
        np.testing.assert_allclose(x[s],1,atol=1e-6)
        w=np.full((448,448),2.);f=fuse(w,x,s,2.,1.)
        np.testing.assert_allclose(f,1,atol=1e-6)
        f=fuse(w,x,np.zeros_like(s),2.,1.);np.testing.assert_array_equal(f,w/2)
    def test_full_product_box_coverage(self):
        s=safe_support(boxes((224,270),(448,448)),(448,448))
        self.assertTrue(s[190:350,95:353].all())
if __name__=='__main__':unittest.main()
