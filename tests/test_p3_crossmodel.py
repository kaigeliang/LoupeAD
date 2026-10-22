"""Numerical and normal-only isolation tests for the fixed D039 formula."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from research.course.p3_crossmodel import DegenerateNormalScale, fit_alignment, align, fuse, score_expert
from research.course.p3_readout import normal_threshold
from scripts.course.run_p3_crossmodel import immutable_bytes


class CrossmodelTests(unittest.TestCase):
    def test_resume_cannot_replace_frozen_artifact(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'nested/score.json'
            immutable_bytes(path, b'original')
            immutable_bytes(path, b'original')
            with self.assertRaises(RuntimeError):
                immutable_bytes(path, b'changed')
            self.assertEqual(path.read_bytes(), b'original')

    def test_logsumexp_extremes_symmetry_and_independent_identity(self):
        a = np.array([-1000., 1000., 3., -2., .3])
        b = np.array([1000., 1000., -1000., 3., .3])
        result = fuse(a, b)
        oracle = np.maximum(a, b) + np.log1p(np.exp(-np.abs(a-b))) - np.log(2.)
        np.testing.assert_allclose(result['E_soft'], oracle, atol=1e-13)
        np.testing.assert_array_equal(result['E_soft'], fuse(b, a)['E_soft'])
        self.assertTrue(np.all(result['E_soft'] <= result['E_max'] + 1e-13))
        self.assertTrue(np.all(result['E_soft'] >= result['E_max'] - np.log(2.) - 1e-13))
        self.assertAlmostEqual(result['E_soft'][-1], .3)

    def test_soft_is_monotone_in_each_expert(self):
        a, b = np.linspace(-8, 8, 51), np.linspace(9, -9, 51)
        original = fuse(a, b)['E_soft']
        self.assertTrue(np.all(fuse(a+.01, b)['E_soft'] > original))
        self.assertTrue(np.all(fuse(a, b+.01)['E_soft'] > original))

    def test_alignment_uses_iqr_without_floor_replacement(self):
        fit = fit_alignment(np.arange(50, dtype=float))
        self.assertEqual(fit['median'], 24.5)
        self.assertEqual(fit['scale'], 24.5)
        self.assertFalse(fit['floor_triggered'])
        self.assertEqual(float(align(24.5, fit)), 0.)
        with self.assertRaises(DegenerateNormalScale):
            fit_alignment(np.ones(50))
        with self.assertRaises(DegenerateNormalScale):
            fit_alignment(1+np.arange(50)*1e-9)

    def test_threshold_is_49th_and_strict_decision(self):
        values = np.arange(50, dtype=float)
        threshold = normal_threshold(values)
        self.assertEqual(threshold, 48.)
        np.testing.assert_array_equal(np.array([47., 48., 49.]) > threshold, [False, False, True])

    def test_nonfit_values_cannot_change_fit_parameters(self):
        g = np.arange(120, dtype=float) / 10.
        local = .4 + np.arange(120, dtype=float) / 20.
        top = local / 2.
        indices = np.arange(50)
        original, fit, u = score_expert(g, local, top, indices)
        changed_g, changed_l = g.copy(), local.copy()
        changed_g[50:] = 1e6
        changed_l[50:] = -1e6
        changed, after, changed_u = score_expert(changed_g, changed_l, top, indices)
        self.assertEqual(fit, after)
        for arm in original:
            np.testing.assert_array_equal(original[arm][:50], changed[arm][:50])
        np.testing.assert_array_equal(u[:50], changed_u[:50])

    def test_fit_id_order_does_not_change_fit_or_scores(self):
        g, local, top = np.arange(120, dtype=float), np.linspace(1, 7, 120), np.ones(120)
        first = score_expert(g, local, top, np.arange(50))
        second = score_expert(g, local, top, np.arange(49, -1, -1))
        self.assertEqual(first[1], second[1])
        np.testing.assert_array_equal(first[2], second[2])

    def test_rejects_invalid_inputs_and_fit_selection(self):
        for values in [np.ones(49), np.r_[np.arange(49), np.nan]]:
            with self.assertRaises(ValueError):
                fit_alignment(values)
        with self.assertRaises(ValueError):
            fuse([1., np.nan], [1., 2.])
        with self.assertRaises(ValueError):
            fuse([1., 2.], [1.])
        for indices in [np.zeros(50, dtype=int), np.arange(49), np.arange(50, dtype=float)]:
            with self.assertRaises(ValueError):
                score_expert(np.arange(100), np.arange(100), np.arange(100), indices)


if __name__ == '__main__':
    unittest.main()
