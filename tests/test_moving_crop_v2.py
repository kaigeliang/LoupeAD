import unittest,json
import numpy as np
from pathlib import Path
from scripts.moving_crop.geometry_v2 import boxes,canvas_boxes,safe_support,stitch,fuse,ROOT,OFFSETS
class MovingV2Tests(unittest.TestCase):
    def test_native_to_canvas_and_safe_overlap(self):
        for wh in [(448,448),(1500,1001),(1001,1500)]:
            bs=boxes((224,265),wh);self.assertIsNotNone(bs)
            out,mask=stitch(np.ones((4,32,32),np.float32),bs,wh)
            np.testing.assert_allclose(out[mask],1,atol=2e-6)
            expected=safe_support(bs,wh);np.testing.assert_array_equal(mask,expected)
            self.assertTrue(mask[200:350,100:350].all())
    def test_out_of_bounds_rejects_whole_grid(self):
        self.assertIsNone(boxes((224,310),(448,448)))
        self.assertIsNone(boxes((180,265),(448,448)))
    def test_reference_scope_receipt_does_not_hide_failure(self):
        p=ROOT/'research/outputs/p3_crop_boundary_v1/moving_v1'
        full=json.loads((p/'geometry_v2_receipt.json').read_text());q=json.loads((p/'qualification.json').read_text())
        self.assertEqual(full['status'],'NO_GO');self.assertEqual(q['transformed_reference_stress'],'NOT_QUALIFIED')
        self.assertTrue(all(c['PASS'] for c in q['applied_checks']))
        self.assertTrue(any(not c['PASS'] for c in full['checks']))
    def test_whole_baseline_retained_outside_crop(self):
        support=safe_support(boxes((224,265),(448,448)),(448,448));w=np.arange(448*448).reshape(448,448)/100000
        got=fuse(w,np.zeros_like(w),support,1,1)
        np.testing.assert_array_equal(got[~support],w[~support]);np.testing.assert_allclose(got[support],.5*w[support])
if __name__=='__main__':unittest.main()
