"""Synthetic contracts for interventions and their feature-level controls."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


MODULE = Path(__file__).resolve().parents[1] / "scripts/research/defect_composition_core.py"
SPEC = importlib.util.spec_from_file_location("defect_composition_core", MODULE)
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)


def image(value=0.5):
    return np.full((448, 448, 3), value, dtype=np.float32)


def test_fixed_candidates_are_aligned_and_ties_are_stable():
    for side in (28, 56):
        for box in core.candidate_boxes(side):
            assert all(coordinate % 14 == 0 for coordinate in box)
            assert box[2] - box[0] == box[3] - box[1] == side
    assert core.choose_a_box(image()) == (98, 98, 126, 126)
    assert core.choose_b_box(image(), core.choose_a_box(image())) == (84, 308, 140, 364)


def test_std_order_uses_original_rgb_and_returns_first_eligible():
    rgb = image()
    rgb[308:364, 84:140] = np.indices((56, 56))[0][..., None] % 2
    a = core.choose_a_box(rgb)
    assert a == (322, 98, 350, 126)
    b = core.choose_b_box(rgb, a)
    assert b == (84, 84, 140, 140)
    assert core.boxes_separated(a, b)


@pytest.mark.parametrize("kind", ["checker", "noise", "normal_source", "color"])
def test_edit_retains_a_and_all_other_pixels_byte_exactly(kind):
    rng = np.random.default_rng(5)
    rgb = rng.random((448, 448, 3), dtype=np.float32)
    a = core.choose_a_box(rgb)
    b = core.choose_b_box(rgb, a)
    original = rgb.copy()
    kwargs = {"amplitude": [0.20, -0.15, 0.15]} if kind == "color" else {}
    edited, energy = core.make_patch_edit(rgb, b, kind, donor=image(0.3), seed=29, **kwargs)
    outside = np.ones((448, 448), dtype=bool)
    outside[b[0]:b[2], b[1]:b[3]] = False
    assert edited[outside].tobytes() == rgb[outside].tobytes()
    assert edited[a[0]:a[2], a[1]:a[3]].tobytes() == rgb[a[0]:a[2], a[1]:a[3]].tobytes()
    assert np.array_equal(rgb, original)
    assert edited.dtype == np.float32 and edited.min() >= 0 and edited.max() <= 1
    assert energy > 0


def test_checker_and_noise_have_fixed_energy_without_clipping():
    box = (98, 98, 126, 126)
    checker, energy = core.make_patch_edit(image(), box, "checker")
    assert energy == pytest.approx(0.2, abs=1e-7)
    np.testing.assert_allclose(checker[98:102, 98:102], 0.7)
    np.testing.assert_allclose(checker[98:102, 102:106], 0.3)
    np.random.seed(123)
    expected_next = np.random.random()
    np.random.seed(123)
    noise1, energy1 = core.make_patch_edit(image(), box, "noise", seed=17)
    assert np.random.random() == expected_next
    noise2, _ = core.make_patch_edit(image(), box, "noise", seed=17)
    noise3, _ = core.make_patch_edit(image(), box, "noise", seed=29)
    assert np.array_equal(noise1, noise2)
    assert not np.array_equal(noise1, noise3)
    assert energy1 == pytest.approx(0.2, abs=1e-7)
    assert np.any(noise1[98:126, 98:126, 0] != noise1[98:126, 98:126, 1])


def test_actual_energy_accounts_for_clipping_and_color_offsets():
    box = (98, 98, 126, 126)
    edited, energy = core.make_patch_edit(image(1.0), box, "color", [0.20, -0.15, 0.15])
    np.testing.assert_allclose(edited[98, 98], [1.0, 0.85, 1.0])
    assert energy == pytest.approx(0.15 / np.sqrt(3), abs=1e-7)


def test_normal_source_uses_same_coordinates_without_rescaling():
    donor = image(0.1)
    donor[84:140, 308:364] = np.linspace(0, 1, 56, dtype=np.float32)[None, :, None]
    box = (84, 308, 140, 364)
    edited, energy = core.make_patch_edit(image(), box, "normal_source", donor=donor)
    assert edited[84:140, 308:364].tobytes() == donor[84:140, 308:364].tobytes()
    expected = np.sqrt(np.mean((donor[84:140, 308:364].astype(np.float64) - 0.5)**2))
    assert energy == expected


def test_native_gt_protection_and_invalid_selection():
    a = core.choose_a_box(image())
    mask = np.zeros((448, 448), dtype=bool)
    # Exactly radius 56 from B's first row is still excluded.
    mask[84-56, 308] = True
    b = core.choose_b_box(image(), a, mask)
    assert b == (308, 84, 364, 140)
    mask[:] = True
    assert core.choose_b_box(image(), a, mask) is None


def test_gt_one_pixel_outside_dilation_is_allowed():
    a = core.choose_a_box(image())
    mask = np.zeros((448, 448), dtype=bool)
    mask[84-57, 308] = True
    assert core.choose_b_box(image(), a, mask) == (84, 308, 140, 364)


def test_native_disperse_gt_protects_pixels_without_enclosing_rectangle():
    mask = np.zeros((448, 448), dtype=bool)
    mask[10, 10] = True
    mask[437, 437] = True
    assert core.choose_b_box(image(), a_box=None, gt_mask=mask) == (84, 84, 140, 140)
    mask[84, 84] = True
    assert core.choose_b_box(image(), a_box=None, gt_mask=mask) == (84, 308, 140, 364)
    with pytest.raises(ValueError, match="requires"):
        core.choose_b_box(image())


def test_box_gap_and_nonoverlap_are_explicit():
    a = (98, 98, 126, 126)
    assert core.boxes_separated(a, (182, 98, 210, 126), 56)
    assert not core.boxes_separated(a, (181, 98, 209, 126), 56)
    assert not core.boxes_separated(a, a, 0)


def test_exact_cosine_and_fixed_anchor_scoring():
    query = np.array([[1, 0], [0, -2], [1, 1]], dtype=np.float32)
    bank = np.array([[2, 0], [0, 3], [2, 0]], dtype=np.float32)
    score, indices = core.cosine_1nn(query, bank, chunk_size=1)
    np.testing.assert_array_equal(indices, [0, 0, 0])
    np.testing.assert_allclose(score, [0, 1, 1 - 1 / np.sqrt(2)], atol=1e-7)
    same_score, same_indices = core.cosine_1nn(query, bank, chunk_size=7)
    np.testing.assert_allclose(score, same_score, atol=1e-7)
    np.testing.assert_array_equal(indices, same_indices)
    np.testing.assert_allclose(core.fixed_anchor_cosine(query, bank, indices), score, atol=1e-7)
    np.testing.assert_allclose(core.fixed_anchor_cosine(query, bank, np.array([1, 1, 1])),
                               [1, 2, 1 - 1 / np.sqrt(2)], atol=1e-7)


def test_additive_features_can_create_negative_score_interaction():
    # This is exactly additive in features, yet its cosine scores show negative
    # four-way interaction: score-space interaction alone is not competition.
    f0 = np.array([[1, 0]], dtype=np.float32)
    fa = np.array([[1, 1]], dtype=np.float32)
    fb = np.array([[1, 1]], dtype=np.float32)
    fab = core.additive_null(f0, fa, fb)
    np.testing.assert_array_equal(fab, [[1, 2]])
    s0, sa, sb, sab = [core.cosine_1nn(f, f0)[0][0] for f in (f0, fa, fb, fab)]
    assert (sab - sb) - (sa - s0) < -0.02
    null_score = core.cosine_1nn(core.additive_null(f0, fa, fb), f0)[0][0]
    assert sab - null_score == 0


@pytest.mark.parametrize("bad", [np.zeros((448, 448, 3), dtype=np.float64),
                                 np.zeros((224, 224, 3), dtype=np.float32),
                                 image(1.1), image(np.nan)])
def test_invalid_rgb_is_rejected(bad):
    with pytest.raises(ValueError):
        core.make_patch_edit(bad, (98, 98, 126, 126))


def test_invalid_feature_and_edit_inputs_fail_explicitly():
    with pytest.raises(ValueError, match="nonzero"):
        core.normalize(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        core.make_patch_edit(image(), (98, 98, 126, 126), "color")
    with pytest.raises(ValueError):
        core.make_patch_edit(image(), (98, 98, 126, 126), "normal_source")
    with pytest.raises(ValueError):
        core.make_patch_edit(image(), (-1, 0, 10, 10))
    with pytest.raises(ValueError):
        core.fixed_anchor_cosine(np.ones((1, 2)), np.ones((1, 2)), np.array([1]))
    with pytest.raises(ValueError):
        core.additive_null(np.ones((1, 2)), np.ones((2, 2)), np.ones((1, 2)))
