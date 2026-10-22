"""Numerical tests for the independently implemented P3 pixel oracle."""
from pathlib import Path
import importlib.util
import unittest
from unittest import mock

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('hotspot_pixel_evaluator', ROOT / 'scripts/course/evaluate_p3_hotspot_pixels.py')
pixel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pixel)


class PixelOracleTests(unittest.TestCase):
    def test_negative_above_one_and_tied_scores_match_sklearn(self):
        maps = [np.array([[-3., -1., 2.], [2., 5., 5.]]), np.array([[5., 2., -1.], [-3., 0., 2.]])]
        gts = [np.array([[0, 1, 1], [0, 1, 0]], bool), np.array([[1, 0, 0], [0, 0, 1]], bool)]
        result = pixel.exact_pixel_curve(maps, gts)
        y, values = np.concatenate([g.ravel() for g in gts]), np.concatenate([a.ravel() for a in maps])
        self.assertAlmostEqual(result['pixel_auroc'], roc_auc_score(y, values), places=14)
        self.assertAlmostEqual(result['pixel_ap'], average_precision_score(y, values), places=14)
        shifted = pixel.exact_pixel_curve([a * 4. + 10. for a in maps], gts)
        for name in pixel.PIXEL_METRICS:
            self.assertAlmostEqual(result[name], shifted[name], places=14)

    def test_perfect_separation_and_tied_constant_map(self):
        gt = np.zeros((5, 5), bool)
        gt[0, 0] = gt[4, 4] = True
        perfect = pixel.exact_pixel_curve([np.where(gt, 7., -4.)], [gt])
        for name in pixel.PIXEL_METRICS:
            self.assertAlmostEqual(perfect[name], 1.)
        constant = pixel.exact_pixel_curve([np.full((5, 5), -9.)], [gt])
        self.assertAlmostEqual(constant['pixel_auroc'], .5)
        self.assertAlmostEqual(constant['pixel_ap'], 2 / 25)
        self.assertAlmostEqual(constant['aupro_005'], .025)
        self.assertAlmostEqual(constant['aupro_030'], .15)

    def test_histogram_accepts_full_negative_range_without_clipping(self):
        a = np.array([[-5., 0., 2.], [4., -2., 7.]])
        g = np.array([[0, 0, 1], [1, 0, 1]], bool)
        exact = pixel.exact_pixel_curve([a], [g])
        h = pixel.PixelHistogram(float(a.min()), float(a.max()), 65536)
        h.add(a, g)
        # Old frozen kernel targets NumPy1.26; this is a test-only API alias on2.x.
        trap = np.trapz if hasattr(np, 'trapz') else np.trapezoid
        with mock.patch.object(np, 'trapz', trap, create=True):
            result = h.result()
        for name in pixel.PIXEL_METRICS:
            self.assertAlmostEqual(exact[name], result[name], places=14)

    def test_invalid_maps_or_single_class_raise(self):
        with self.assertRaises(ValueError):
            pixel.exact_pixel_curve([], [])
        with self.assertRaises(ValueError):
            pixel.exact_pixel_curve([np.full((2, 2), np.nan)], [np.eye(2, dtype=bool)])
        with self.assertRaises(ValueError):
            pixel.exact_pixel_curve([np.ones((2, 2))], [np.ones((2, 2), bool)])

    def test_coverage_uses_strict_threshold_and_patch_boundaries(self):
        sample = dict(image='fake', class_name='fake')
        gt = np.array([[1, 1], [0, 0]], bool)
        a = np.array([[3., 4.], [8., -1.]])
        rows = pixel.component_rows('fake', sample, 'H', a, gt, None, 3.)
        self.assertEqual(rows[0]['coverage'], .5)
        self.assertEqual(rows[0]['peak'], 4.)
        self.assertEqual(pixel.size_group(196), '<=1patch')
        self.assertEqual(pixel.size_group(197), '<=4patches')
        self.assertEqual(pixel.size_group(784), '<=4patches')
        self.assertEqual(pixel.size_group(785), '>4patches')


if __name__ == '__main__':
    unittest.main()
