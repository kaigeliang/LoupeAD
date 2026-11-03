"""Synthetic geometry only: no scientific RGB, features, model, or new results."""
import cv2
import numpy as np
import pytest

from scripts.research.reference_rotation_geometry import (affine_matrices, ideal_outside_weight,
                                         lookup_geometry, outside_weight_map,
                                         reference_token_geometry)


@pytest.fixture(scope="module")
def geometry():
    return reference_token_geometry()


def test_identity_has_no_external_sampling(geometry):
    assert not outside_weight_map(0).any()
    assert not geometry["outside_any"][:1024].any()
    assert np.all(geometry["outside_weight_mean"][:1024] == 0)


@pytest.mark.parametrize("angle,count", [(90, 448), (180, 895), (270, 448)])
def test_cardinal_legacy_center_has_border(angle, count):
    # Center224 shifts the lattice; rotating around223.5 would miss this behavior.
    weight = outside_weight_map(angle)
    assert np.count_nonzero(weight) == count
    assert weight.sum() == count
    expected = np.zeros((448, 448))
    if angle in (90, 180): expected[0, :] = 1
    if angle in (180, 270): expected[:, 0] = 1
    assert np.array_equal(weight, expected)


def test_token_center_is_not_any_pixel_certificate(geometry):
    # Rotation90, first token: center maps to(441.5,6.5), yet its top row reflects.
    d = lookup_geometry(2 * 1024, geometry)
    assert d["center_source_x"] == pytest.approx(441.5)
    assert d["center_source_y"] == pytest.approx(6.5)
    assert d["center_inside_pixel_center_hull"] and d["center_outside_weight_ideal"] == 0
    assert d["outside_any"] and d["outside_pixel_count"] == 14
    assert d["outside_pixel_fraction"] == pytest.approx(1 / 14)
    assert d["outside_weight_mean"] == pytest.approx(1 / 14)


def test_180_corner_token_inclusion_exclusion(geometry):
    d = lookup_geometry(4 * 1024, geometry)
    assert d["outside_pixel_count"] == 14 + 14 - 1
    assert d["outside_pixel_fraction"] == pytest.approx(27 / 196)


def test_index_rotation_row_col_and_batch(geometry):
    idx = 3 * 1024 + 2 * 32 + 7
    d = lookup_geometry(np.array([[idx, 0]]), geometry)
    assert d["angle_degrees"].tolist() == [[135, 0]]
    assert d["patch_row"].tolist() == [[2, 0]]
    assert d["patch_col"].tolist() == [[7, 0]]
    assert d["center_destination_x"][0, 0] == 7 * 14 + 6.5


def test_ideal_bilinear_partial_and_extent_distinction():
    xy = np.array([[-.25, 10], [-.5, -.5], [-1, 10], [447.25, 10], [447, 447]])
    assert np.allclose(ideal_outside_weight(xy), [.25, .75, 1, .25, 0])


def test_weight_equals_linear_response_to_external_fill():
    matrix, _ = affine_matrices(45)
    ones = np.ones((448, 448), np.float64)
    fill_two = cv2.warpAffine(ones, matrix, (448, 448), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=2)
    reflect = cv2.warpAffine(ones, matrix, (448, 448), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_DEFAULT)
    outside = outside_weight_map(45)
    assert np.array_equal(reflect, ones)
    assert np.array_equal(fill_two - ones, outside)
    assert np.any((outside > 0) & (outside < 1))


def test_fraction_and_weight_differ_on_partial_samples(geometry):
    frac, mean = geometry["outside_pixel_fraction"], geometry["outside_weight_mean"]
    assert np.all(mean <= frac) and np.any((frac > 0) & (mean < frac))
    assert np.array_equal(geometry["outside_any"], geometry["outside_pixel_count"] > 0)


@pytest.mark.parametrize("bad", [-1, 8192, 1.5])
def test_invalid_index_rejected(geometry, bad):
    with pytest.raises(ValueError): lookup_geometry(bad, geometry)
