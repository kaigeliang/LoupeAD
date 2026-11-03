"""Synthetic regression tests for affine correction, not scientific results."""

import numpy as np
import pytest

from scripts.research.photometric_contamination import correct, fit_affine


@pytest.mark.parametrize("fitted_gain", [0.8, 1.0])
def test_metric_separates_fixed_estimation_error_from_self_contamination(fitted_gain):
    from scripts.research.photometric_contamination import AffineParameters
    from scripts.research.run_photometric_contamination import metrics

    reference = np.full((4, 4, 3), .4)
    edit = np.zeros_like(reference)
    edit[0, 0] = .06
    mask = np.any(edit != 0, axis=2)
    true_gain = .8
    clean = true_gain * reference + .002
    edited = clean + true_gain * edit
    params = AffineParameters(np.full(3, fitted_gain), np.zeros(3))
    measured = metrics(reference, edit, mask, edited-clean, clean/fitted_gain, edited/fitted_gain, params, params)
    assert measured["gain"] == pytest.approx(true_gain/fitted_gain)
    assert measured["frozen_clean_gain"] == pytest.approx(true_gain/fitted_gain)
    assert measured["self_contamination_loss"] == pytest.approx(0, abs=1e-14)
    assert measured["parameter_drift"] == 0
    assert measured["spillover"] == 0


@pytest.mark.parametrize("method", ["ols", "huber", "trimmed10", "block_ols"])
def test_known_affine_recovery_and_forward_parameter_convention(method):
    rng = np.random.default_rng(31)
    reference = rng.uniform(0.1, 0.7, (12, 16, 3))
    gains = np.array([0.7, 1.1, 1.6])
    offsets = np.array([-0.08, 0.04, 0.12])
    query = reference * gains + offsets
    result, parameters = correct(reference, query, method)
    np.testing.assert_allclose(result, reference, atol=1e-12, rtol=0)
    np.testing.assert_allclose(parameters.gain, np.broadcast_to(gains, parameters.gain.shape), atol=1e-12)
    np.testing.assert_allclose(parameters.offset, np.broadcast_to(offsets, parameters.offset.shape), atol=1e-12)
    assert result.dtype == parameters.gain.dtype == parameters.offset.dtype == np.float64


def test_identity_preserves_values_outside_display_range_and_copies_input():
    reference = np.zeros((4, 5, 2), dtype=np.float32)
    query = np.linspace(-0.4, 1.5, reference.size, dtype=np.float32).reshape(reference.shape)
    original = query.copy()
    result, parameters = correct(reference, query, "identity")
    np.testing.assert_array_equal(result, original.astype(np.float64))
    np.testing.assert_array_equal(parameters.gain, [1.0, 1.0])
    np.testing.assert_array_equal(parameters.offset, [0.0, 0.0])
    result[0, 0, 0] = 100
    np.testing.assert_array_equal(query, original)


def test_held_out_tile_never_influences_its_fit():
    rng = np.random.default_rng(5)
    reference = rng.uniform(0.1, 0.8, (16, 20, 3))
    query = reference * [1.1, 0.9, 1.3] + [0.03, -0.02, 0.04]
    region = np.s_[4:8, 10:15]
    clean, first = correct(reference, query, "block_ols")
    changed_query = query.copy()
    changed_query[region] += [0.35, -0.25, 0.6]
    changed_reference = reference.copy()
    changed_reference[region] = rng.uniform(-5, 5, reference[region].shape)
    altered, second = correct(changed_reference, changed_query, "block_ols")
    np.testing.assert_array_equal(first.gain[1, 2], second.gain[1, 2])
    np.testing.assert_array_equal(first.offset[1, 2], second.offset[1, 2])
    np.testing.assert_allclose(
        altered[region] - clean[region],
        (changed_query[region] - query[region]) / first.gain[1, 2],
        atol=1e-14,
    )


def test_block_fit_equals_direct_fit_of_complement_on_uneven_grid():
    rng = np.random.default_rng(8)
    reference = rng.uniform(size=(7, 11, 2))
    query = 1.25 * reference + rng.normal(0, 0.04, reference.shape)
    result, parameters = correct(reference, query, "block_ols", grid=4)
    rows, cols = np.linspace(0, 7, 5, dtype=int), np.linspace(0, 11, 5, dtype=int)
    coverage = np.zeros((7, 11), dtype=int)
    for row in range(4):
        for col in range(4):
            region = np.s_[rows[row]:rows[row + 1], cols[col]:cols[col + 1]]
            keep = np.ones((7, 11), dtype=bool)
            keep[region] = False
            direct = fit_affine(reference[keep], query[keep], "ols")
            np.testing.assert_array_equal(parameters.gain[row, col], direct.gain)
            np.testing.assert_array_equal(parameters.offset[row, col], direct.offset)
            np.testing.assert_allclose(result[region], (query[region] - direct.offset) / direct.gain)
            coverage[region] += 1
    np.testing.assert_array_equal(coverage, np.ones((7, 11), dtype=int))


@pytest.mark.parametrize("method", ["huber", "trimmed10"])
def test_robust_methods_limit_controlled_outlier_bias(method):
    reference = np.linspace(0.1, 0.8, 400).reshape(20, 20, 1)
    query = 1.2 * reference + 0.03
    query[-1] += 0.7
    ordinary = fit_affine(reference, query, "ols")
    robust = fit_affine(reference, query, method)
    ordinary_error = abs(ordinary.gain[0] - 1.2) + abs(ordinary.offset[0] - 0.03)
    robust_error = abs(robust.gain[0] - 1.2) + abs(robust.offset[0] - 0.03)
    assert robust_error < 0.01
    assert robust_error < ordinary_error / 10
    stable = fit_affine(reference, query, method, max_iter=200, tol=1e-12)
    np.testing.assert_allclose(robust.gain, stable.gain, atol=1e-8)
    np.testing.assert_allclose(robust.offset, stable.offset, atol=1e-8)


@pytest.mark.parametrize("method", ["ols", "huber", "trimmed10", "block_ols"])
def test_constant_reference_fallback_is_finite_and_uses_residual_mean(method):
    reference = np.full((8, 8, 2), [0.2, 0.6])
    query = reference + [0.13, -0.18]
    result, parameters = correct(reference, query, method)
    np.testing.assert_array_equal(parameters.gain, np.ones_like(parameters.gain))
    np.testing.assert_allclose(parameters.offset, np.broadcast_to([0.13, -0.18], parameters.offset.shape))
    np.testing.assert_allclose(result, reference, atol=1e-14)
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize("unconstrained_gain,expected_gain", [(0.1, 0.5), (3.0, 2.0), (-1.0, 0.5)])
def test_gain_clipping_refits_intercept_and_inverts(unconstrained_gain, expected_gain):
    reference = np.linspace(0.1, 0.7, 48).reshape(4, 4, 3)
    query = unconstrained_gain * reference + 0.2
    result, parameters = correct(reference, query, "ols")
    np.testing.assert_allclose(parameters.gain, expected_gain)
    expected_offset = np.mean(query - expected_gain * reference, axis=(0, 1))
    np.testing.assert_allclose(parameters.offset, expected_offset)
    np.testing.assert_allclose(result * parameters.gain + parameters.offset, query, atol=1e-14)


def test_variance_floor_on_either_side_and_single_observation():
    below = np.array([[0.2 - 1e-6], [0.2 + 1e-6]])
    above = np.array([[0.2 - 1e-4], [0.2 + 1e-4]])
    np.testing.assert_array_equal(fit_affine(below, 1.4 * below + 0.1).gain, [1.0])
    np.testing.assert_allclose(fit_affine(above, 1.4 * above + 0.1).gain, [1.4], atol=1e-12)
    one = fit_affine([[0.2]], [[0.7]], "trimmed10")
    np.testing.assert_allclose(one.gain, [1.0])
    np.testing.assert_allclose(one.offset, [0.5])


def test_channels_fit_independently_and_inputs_are_unchanged():
    rng = np.random.default_rng(19)
    reference = rng.uniform(size=(10, 12, 2))
    query = reference * [1.2, 0.8] + [0.03, -0.01]
    query[0, :, 0] += 0.2
    before_reference, before_query = reference.copy(), query.copy()
    joint = fit_affine(reference, query, "huber")
    for channel in range(2):
        alone = fit_affine(reference[..., channel:channel + 1], query[..., channel:channel + 1], "huber")
        np.testing.assert_array_equal(joint.gain[channel:channel + 1], alone.gain)
        np.testing.assert_array_equal(joint.offset[channel:channel + 1], alone.offset)
    np.testing.assert_array_equal(reference, before_reference)
    np.testing.assert_array_equal(query, before_query)


@pytest.mark.parametrize("grid", [0, 1, 5, 2.5, True])
def test_invalid_grid_is_rejected(grid):
    image = np.ones((4, 4, 3))
    with pytest.raises(ValueError, match="grid"):
        correct(image, image, "block_ols", grid=grid)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_inputs_are_rejected(bad):
    reference = np.ones((4, 4, 1))
    query = reference.copy()
    query[0, 0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        correct(reference, query)


def test_invalid_shape_method_and_iteration_configuration():
    image = np.ones((4, 4, 1))
    with pytest.raises(ValueError, match="identical"):
        fit_affine(image, image[:2])
    with pytest.raises(ValueError, match="nonempty"):
        fit_affine(np.ones((0, 3)), np.ones((0, 3)))
    with pytest.raises(ValueError, match="shape"):
        correct(np.ones((4, 4)), np.ones((4, 4)))
    with pytest.raises(ValueError, match="method"):
        fit_affine(image, image, "block_ols")
    with pytest.raises(ValueError, match="max_iter"):
        fit_affine(image, image, "huber", max_iter=0)
    with pytest.raises(ValueError, match="tol"):
        fit_affine(image, image, "huber", tol=-1)
