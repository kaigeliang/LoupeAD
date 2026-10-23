"""Operator/calibration checks; synthetic toys are not dataset performance tests."""

import copy
import json
import math
import unittest

import numpy as np

from research.course.p3_region_readout import (
    conformal_pvalue,
    conformal_threshold,
    control_readouts,
    fit_region_readout,
    region_readout,
    window_means,
)


def direct_windows(array, size):
    return np.array([
        [array[row:row + size, col:col + size].mean()
         for col in range(array.shape[1] - size + 1)]
        for row in range(array.shape[0] - size + 1)
    ])


class RegionReadoutTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(73)
        self.normals = self.rng.normal(size=(7, 6, 8))
        self.fit = fit_region_readout(self.normals)

    def test_integral_means_match_direct_oracle_including_edges(self):
        array = self.rng.normal(-3, 2, size=(6, 8)).astype(np.float32)
        before = array.copy()
        for size in (1, 2, 4, 6):
            actual = window_means(array, size)
            expected = direct_windows(array.astype(np.float64), size)
            self.assertEqual(actual.dtype, np.float64)
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_array_equal(array, before)

    def test_fit_uses_pooled_windows_and_separate_topk_image_statistics(self):
        for size in self.fit["sizes"]:
            pooled = np.concatenate([direct_windows(x, size).ravel() for x in self.normals])
            median = np.median(pooled)
            stats = self.fit["region"][str(size)]
            self.assertAlmostEqual(stats["median"], median, places=13)
            self.assertAlmostEqual(stats["mad"], np.median(abs(pooled - median)), places=13)
            self.assertEqual(stats["count"], pooled.size)
            topk = [np.sort(x.ravel())[-size * size:].mean() for x in self.normals]
            self.assertAlmostEqual(self.fit["unconnected"][str(size)]["median"], np.median(topk))
            self.assertEqual(self.fit["unconnected"][str(size)]["count"], len(self.normals))
        self.assertEqual(json.loads(json.dumps(self.fit)), self.fit)

    def test_localization_matches_direct_covering_window_oracle(self):
        array = self.rng.normal(-2, 1, size=(6, 8))
        before, fit_before = array.copy(), copy.deepcopy(self.fit)
        actual = region_readout(array, self.fit)
        expected = np.full(array.shape, -np.inf)
        window_scores = []
        for size in self.fit["sizes"]:
            stats = self.fit["region"][str(size)]
            means = direct_windows(array, size)
            for row in range(means.shape[0]):
                for col in range(means.shape[1]):
                    z = (means[row, col] - stats["median"]) / stats["denominator"]
                    window_scores.append(z)
                    expected[row:row + size, col:col + size] = np.maximum(
                        expected[row:row + size, col:col + size], z
                    )
        np.testing.assert_allclose(actual["localization"], expected, rtol=1e-12, atol=1e-12)
        self.assertAlmostEqual(actual["score"], max(window_scores), places=12)
        self.assertEqual(actual["score"], actual["localization"].max())
        for threshold in (actual["score"] - 1, actual["score"], actual["score"] + 1):
            self.assertEqual(actual["score"] > threshold, bool((actual["localization"] > threshold).any()))
        np.testing.assert_array_equal(array, before)
        self.assertEqual(self.fit, fit_before)

    def test_negative_scores_are_not_clipped_to_zero(self):
        fit = fit_region_readout(np.ones((3, 4, 4)))
        output = region_readout(np.zeros((4, 4)), fit)
        self.assertEqual(output["score"], -1e6)
        np.testing.assert_array_equal(output["localization"], np.full((4, 4), -1e6))

    def test_zero_mad_floor_and_normal_fit_permutation_invariance(self):
        fit = fit_region_readout(np.ones((3, 4, 4)))
        for kind in ("region", "unconnected"):
            for stats in fit[kind].values():
                self.assertEqual(stats["mad"], 0)
                self.assertTrue(stats["floor_triggered"])
                self.assertEqual(stats["denominator"], 1e-6)
        self.assertEqual(region_readout(np.ones((4, 4)) * 2, fit)["score"], 1e6)
        self.assertEqual(self.fit, fit_region_readout(self.normals[::-1]))

    def test_raw_controls_match_native_floor_top1_and_sorted_topk(self):
        array = np.arange(1024, dtype=float).reshape(32, 32)
        fit = fit_region_readout([array, array - 1, array + 1])
        controls = control_readouts(array, fit)
        self.assertEqual(controls["raw_max"], 1023)
        self.assertEqual(controls["top1_mean"], np.arange(1014, 1024).mean())
        for size in (1, 2, 4):
            stats = fit["region"][str(size)]
            expected = (np.sort(array.ravel())[-size * size:].mean() - stats["median"]) / stats["denominator"]
            self.assertEqual(controls["unconnected_by_size"][str(size)], expected)
            self_stats = fit["unconnected"][str(size)]
            expected_self = (np.sort(array.ravel())[-size * size:].mean() - self_stats["median"]) / self_stats["denominator"]
            self.assertEqual(controls["unconnected_self_fit_by_size"][str(size)], expected_self)
        tiny_fit = fit_region_readout([np.zeros((1, 2))], sizes=(1,))
        self.assertEqual(control_readouts(np.array([[1., 3.]]), tiny_fit)["top1_mean"], 3)

    def test_localized_vs_dispersed_toy_is_mechanism_only(self):
        checker = 2 * (np.indices((8, 8)).sum(0) % 2) - 1
        fit = fit_region_readout([checker, -checker])
        localized, dispersed = np.zeros((8, 8)), np.zeros((8, 8))
        localized[3:5, 3:5] = 1
        dispersed[1, 1] = dispersed[1, 6] = dispersed[6, 1] = dispersed[6, 6] = 1
        self.assertEqual(control_readouts(localized, fit), control_readouts(dispersed, fit))
        self.assertGreater(region_readout(localized, fit)["score"], region_readout(dispersed, fit)["score"])

    def test_window_localization_can_expand_beyond_positive_input_patch(self):
        # Decision consistency alone does not certify tight defect boundaries.
        fit = fit_region_readout([np.zeros((6, 6))], sizes=(2,))
        query = np.zeros((6, 6))
        query[2, 2] = 1
        result = region_readout(query, fit)
        self.assertEqual(np.count_nonzero(query), 1)
        self.assertEqual(np.count_nonzero(result["localization"] > 0), 9)

    def test_invalid_maps_sizes_fits_and_scores_fail_explicitly(self):
        for bad in ([], [1, 2], np.zeros((0, 4)), [[np.nan]], [[np.inf]], [[1j]]):
            with self.subTest(map=bad):
                with self.assertRaises(ValueError):
                    window_means(bad, 1)
        for sizes in ((), (0,), (-1,), (1, 1), (1.5,), (True,), (1, 2, 8)):
            with self.subTest(sizes=sizes):
                with self.assertRaises(ValueError):
                    fit_region_readout(self.normals, sizes=sizes)
        with self.assertRaises(ValueError):
            fit_region_readout([])
        with self.assertRaises(ValueError):
            fit_region_readout([np.zeros((6, 8)), np.zeros((8, 6))])
        with self.assertRaises(ValueError):
            region_readout(np.zeros((8, 6)), self.fit)
        for epsilon in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                fit_region_readout(self.normals, epsilon=epsilon)
        for kind in ("region", "unconnected"):
            bad_fit = copy.deepcopy(self.fit)
            bad_fit[kind]["1"]["denominator"] = 0
            with self.assertRaises(ValueError):
                (region_readout if kind == "region" else control_readouts)(self.normals[0], bad_fit)


class ConformalTests(unittest.TestCase):
    def test_ranks_ties_and_insufficient_calibration_budget(self):
        self.assertEqual(conformal_threshold(np.arange(50)), 48)
        self.assertEqual(conformal_threshold(np.ones(50)), 1)
        self.assertEqual(conformal_pvalue(1, np.ones(50)), 1)
        self.assertAlmostEqual(conformal_pvalue(2, np.ones(50)), 1 / 51)
        self.assertEqual(conformal_threshold([0]), math.inf)
        self.assertEqual(conformal_threshold(np.arange(19)), 18)
        self.assertEqual(conformal_pvalue(19, np.arange(19)), 0.05)
        # Binary float ceil can otherwise round 50*(1-.58) above 21.
        self.assertEqual(conformal_threshold(np.arange(49), alpha=.58), 20)

    def test_threshold_pvalue_decisions_agree_and_are_permutation_invariant(self):
        rng = np.random.default_rng(3)
        for n in (1, 9, 19, 49, 50, 99):
            values = rng.integers(-4, 5, size=n)
            for alpha in (.01, .02, .05, .1, .2, .5, .58, .95):
                threshold = conformal_threshold(values, alpha)
                self.assertEqual(threshold, conformal_threshold(values[::-1], alpha))
                for score in np.arange(-5, 6, .5):
                    pvalue = conformal_pvalue(score, values)
                    self.assertEqual(pvalue, conformal_pvalue(score, values[::-1]))
                    self.assertEqual(score > threshold, pvalue <= alpha)

    def test_finite_sample_rank_control_by_exhaustive_leave_one_out(self):
        # Every held-out position is equally likely under exchangeability.
        for population in (np.arange(20), np.repeat(np.arange(5), 4)):
            for alpha in (.05, .1, .2, .5):
                alarms = sum(
                    value > conformal_threshold(np.delete(population, index), alpha)
                    for index, value in enumerate(population)
                )
                self.assertLessEqual(alarms / len(population), alpha)

    def test_51_way_leave_one_out_exact_unique_and_tied_counts(self):
        for population, expected_alarms in ((np.arange(51), 2), (np.zeros(51), 0)):
            alarms = sum(
                value > conformal_threshold(np.delete(population, index), .05)
                for index, value in enumerate(population)
            )
            self.assertEqual(alarms, expected_alarms)

    def test_invalid_inputs_are_rejected(self):
        for values in ([], [[1, 2]], [np.nan], [np.inf], [1j]):
            with self.assertRaises(ValueError):
                conformal_threshold(values)
            with self.assertRaises(ValueError):
                conformal_pvalue(0, values)
        for alpha in (0, 1, -0.1, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                conformal_threshold([1, 2], alpha)
        for score in ([1], np.nan, np.inf, 1j):
            with self.assertRaises(ValueError):
                conformal_pvalue(score, [1, 2])


if __name__ == "__main__":
    unittest.main()
