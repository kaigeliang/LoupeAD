"""CPU regression checks for geometry, calibration, and scientific null controls."""
import unittest
import numpy as np
import region_scan as r


class RegionScanTests(unittest.TestCase):
    def test_integral_against_complete_direct_oracle(self):
        a = np.random.default_rng(17).normal(size=(13, 16))
        for w in (1, 2, 3, 7, 13):
            direct = np.asarray([[a[y:y+w, x:x+w].mean() for x in range(17-w)] for y in range(14-w)])
            np.testing.assert_allclose(r.box_means(a, w), direct, rtol=0, atol=2e-13)

    def test_edges_not_padded_or_removed(self):
        a = np.zeros((9, 9)); a[-2:, -2:] = 3
        maxima, boxes = r.scan(a, (1, 2, 9))
        self.assertEqual(boxes[1], [7, 7, 9, 9]); self.assertEqual(maxima[1], 3)

    def test_ties_are_row_major(self):
        _, boxes = r.scan(np.ones((8, 8)), (1, 3))
        self.assertEqual(boxes, [[0, 0, 1, 1], [0, 0, 3, 3]])

    def test_raw_multiscale_degenerates_to_max(self):
        a = np.random.default_rng(29).normal(size=(20, 20))
        maxima, _ = r.scan(a, (1, 7, 14))
        self.assertEqual(float(maxima.max()), float(a.max()))

    def test_permutation_preserves_nonspatial_scores(self):
        a = np.random.default_rng(43).normal(size=(20, 20))
        p = r.permutation(a.shape); b = a.ravel()[p].reshape(a.shape)
        np.testing.assert_array_equal(r.top_means(a, [1, 49, 196]), r.top_means(b, [1, 49, 196]))
        np.testing.assert_array_equal(p, r.permutation(a.shape))

    def test_spatial_scan_has_information_beyond_multiset(self):
        a = np.zeros((8, 8)); a[:2, :2] = 1
        b = np.zeros((8, 8)); b[::4, ::4] = 1
        np.testing.assert_array_equal(r.top_means(a, [1, 4]), r.top_means(b, [1, 4]))
        self.assertGreater(r.scan(a, (2,))[0][0], r.scan(b, (2,))[0][0])

    def test_rank_p_equivalence_including_ties(self):
        for cal in (np.arange(50.), np.repeat(np.arange(25.), 2), np.ones(50)):
            for value in np.r_[cal, cal + .5, -1., 100.]:
                self.assertEqual(value > r.rank49(cal), r.conformal_p(value, cal) <= .05)

    def test_rank_bounds_minimum_p(self):
        cal = np.arange(50.)
        self.assertEqual(r.conformal_p(100, cal), 1/51)
        self.assertEqual(r.conformal_p(-1, cal), 1.)
        self.assertFalse(r.conformal_p(100, cal) <= .01)

    def test_affine_single_scale_decisions(self):
        fit = np.linspace(.1, 2.1, 50); cal = np.linspace(.2, 3.1, 50)
        par = r.robust_fit(fit)
        z = lambda x: float(r.standardize(x, par))
        for x in np.linspace(-1, 4, 101):
            self.assertEqual(x > r.rank49(cal), z(x) > r.rank49([z(v) for v in cal]))

    def test_degenerate_fit_rejected(self):
        for values in (np.ones(50), np.zeros((50, 5)), np.arange(49.)):
            with self.assertRaises(ValueError): r.robust_fit(values)

    def test_nonfinite_and_invalid_windows_rejected(self):
        for a, w in ((np.array([[np.nan]]), 1), (np.ones((3, 3)), 4), (np.ones((3, 3)), 0)):
            with self.assertRaises(ValueError): r.box_means(a, w)
        with self.assertRaises(ValueError): r.scan(np.ones((3, 3)), (1, 1))
        with self.assertRaises(ValueError): r.top_means(np.ones((3, 3)), [10])

    def test_joint_calibration_is_not_per_scale_or(self):
        # Disjoint upper tails: independent scale thresholds produce 4% alarms
        # on the calibration sample, whereas joint max recalibration gives 2%.
        a = np.zeros((50, 2)); a[:2, 0] = [2, 3]; a[2:4, 1] = [4, 5]
        naive = np.any(a > np.array([r.rank49(a[:, j]) for j in range(2)]), axis=1)
        joint = a.max(1) > r.rank49(a.max(1))
        self.assertEqual(int(naive.sum()), 2); self.assertEqual(int(joint.sum()), 1)

    def test_witness_and_image_score_identical(self):
        rng = np.random.default_rng(4)
        rows = [dict(region=rng.random(5).tolist(), shuffled=rng.random(5).tolist(),
                     multitop=rng.random(5).tolist(), top2007=float(rng.random()),
                     boxes=[[0, 0, w, w] for w in r.WIDTHS]) for _ in range(50)]
        fit = r.fit_readouts(rows)
        for row in rows:
            scores, witness = r.score_readouts(row, fit, 0.)
            self.assertEqual(tuple(scores), r.ARMS)
            self.assertEqual(scores['REGION'], witness['score'])
            self.assertEqual(witness['box'][2], witness['width'])


if __name__ == '__main__':
    unittest.main()
