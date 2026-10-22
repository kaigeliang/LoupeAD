"""Synthetic protocol checks; runnable with unittest or the existing pytest."""

import unittest

import numpy as np

from research.course.p3_hotspot import fit_hotspot, local_maxima, transform_map


class HotspotTests(unittest.TestCase):
    def test_linear_quantiles_and_shared_floor_on_known_distribution(self):
        coefficients = np.array([[0., 1.], [2., 4.]])
        background = np.array([[3., 5.], [7., 9.]])
        maps = background + np.arange(50.)[:, None, None] * coefficients
        original = maps.copy()
        fit = fit_hotspot(maps)
        np.testing.assert_array_equal(fit['b'], background + 24.5 * coefficients)
        np.testing.assert_array_equal(fit['v'], [[0., 24.5], [49., 98.]])
        self.assertEqual(fit['shared_floor'], 36.75)
        np.testing.assert_array_equal(fit['d'], [[36.75, 36.75], [49., 98.]])
        np.testing.assert_array_equal(maps, original)

    def test_constant_normals_have_finite_floor_and_zero_normal_residual(self):
        maps = np.full((50, 3, 4), 7., dtype=np.float32)
        fit = fit_hotspot(maps)
        self.assertEqual(fit['shared_floor'], 0.)
        self.assertEqual(fit['epsilon'], 7e-6)
        np.testing.assert_array_equal(fit['d'], np.full((3, 4), 7e-6))
        for value in transform_map(maps[0], fit).values():
            self.assertEqual(value.dtype, np.float64)
            np.testing.assert_array_equal(value, np.zeros((3, 4)))

    def test_hotspot_removal_retains_anomaly_away_from_normal_hotspot(self):
        background = np.array([[10., 0.], [0., 0.]])
        maps = np.repeat(background[None], 50, axis=0)
        fit = fit_hotspot(maps)
        query = background.copy()
        query[1, 1] = 2.
        self.assertEqual(np.argmax(query), 0)
        result = transform_map(query, fit)
        for value in result.values():
            self.assertEqual(value[0, 0], 0.)
            self.assertEqual(np.argmax(value), 3)
            self.assertGreater(value[1, 1], 0.)
        self.assertEqual(local_maxima(background, fit), {'C': 0., 'H': 0.})
        self.assertEqual(local_maxima(query, fit)['C'], 2.)

    def test_negative_values_and_values_above_one_are_preserved(self):
        fit = fit_hotspot(np.ones((50, 2, 2)))
        result = transform_map(np.array([[-2., 3.], [1., 0.]]), fit)
        np.testing.assert_array_equal(result['C'], [[-3., 2.], [0., -1.]])
        np.testing.assert_array_equal(result['H'], [[-3e6, 2e6], [0., -1e6]])

    def test_query_order_does_not_change_fit_or_existing_outputs(self):
        rng = np.random.default_rng(37)
        fit = fit_hotspot(rng.normal(size=(50, 3, 4)))
        saved_fit = {name: value.copy() for name, value in fit.items() if isinstance(value, np.ndarray)}
        query = rng.normal(size=(3, 4))
        saved_query = query.copy()
        first = transform_map(query, fit)
        transform_map(np.full((3, 4), 1e8), fit)
        transform_map(np.full((3, 4), -1e8), fit)
        repeated = transform_map(query, fit)
        for arm in first:
            np.testing.assert_array_equal(first[arm], repeated[arm])
        for name in saved_fit:
            np.testing.assert_array_equal(fit[name], saved_fit[name])
        np.testing.assert_array_equal(query, saved_query)

    def test_positive_affine_units_preserve_standardized_map_when_floor_inactive(self):
        rng = np.random.default_rng(11)
        maps = rng.normal(size=(50, 3, 4))
        query = rng.normal(size=(3, 4))
        before = transform_map(query, fit_hotspot(maps))
        after = transform_map(4 * query + 3, fit_hotspot(4 * maps + 3))
        np.testing.assert_allclose(after['H'], before['H'], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(after['C'], 4 * before['C'], rtol=1e-13, atol=1e-13)

    def test_fit_rejects_wrong_budget_empty_shape_or_nonfinite_data(self):
        for bad in (np.ones((49, 2, 2)), np.ones((51, 2, 2)),
                    np.ones((50, 4)), np.ones((50, 0, 2)),
                    np.full((50, 2, 2), np.nan), np.full((50, 2, 2), np.inf)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                fit_hotspot(bad)

    def test_transform_rejects_mismatched_or_invalid_parameters(self):
        fit = fit_hotspot(np.ones((50, 2, 2)))
        for bad_query in (np.ones((4,)), np.ones((3, 2)), np.full((2, 2), np.nan)):
            with self.subTest(shape=bad_query.shape), self.assertRaises(ValueError):
                transform_map(bad_query, fit)
        for bad_fit in ({}, {'b': fit['b'], 'd': np.zeros((2, 2))},
                        {'b': fit['b'], 'd': np.full((2, 2), np.inf)}):
            with self.subTest(parameters=list(bad_fit)), self.assertRaises(ValueError):
                transform_map(np.ones((2, 2)), bad_fit)


if __name__ == '__main__':
    unittest.main()
