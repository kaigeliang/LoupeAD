"""Independent tied-score and region-weight checks for new streaming evaluator."""
import unittest
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from research.course.metrics import PixelHistogram
from scripts.course.evaluate_p3_af import update

class TestAFEvaluation(unittest.TestCase):
    def test_nested_histograms_preserve_ties_and_regions(self):
        scores=np.array([[.1,.2,.2],[.8,.2,.9]],np.float32)
        gt=np.array([[0,1,0],[1,0,1]],bool)
        hist={b:PixelHistogram(0,1,b) for b in [65536,131072]}
        update(hist,scores,gt,np.array([1.,.5,.5]),2,0,1)
        for h in hist.values():
            r=h.result()
            self.assertAlmostEqual(r['pixel_auroc'],roc_auc_score(gt.ravel(),scores.ravel()),places=12)
            self.assertAlmostEqual(r['pixel_ap'],average_precision_score(gt.ravel(),scores.ravel()),places=12)
            self.assertEqual(h.positive.sum(),3);self.assertEqual(h.negative.sum(),3)
            self.assertAlmostEqual(h.region_mass.sum(),2.)
    def test_range_does_not_silently_clip(self):
        a=np.array([[2.]],np.float32);g=np.array([[True]])
        h={b:PixelHistogram(0,1,b) for b in [65536,131072]}
        with self.assertRaises(RuntimeError):update(h,a,g,np.array([1.]),1,0,1)

if __name__=='__main__':unittest.main()
