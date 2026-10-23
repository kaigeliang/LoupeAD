"""Synthetic and static checks only: never read real VisA pixels."""
import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('crop_b2_server_v2', ROOT / 'scripts/crop_boundary_server_v2/study_b2.py')
study = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study)


def rectangle():
    a = np.zeros((448, 448, 3), dtype=np.uint8)
    a[130:270, 145:302] = [180, 160, 150]
    return a


def legacy():
    source = study.ENTRY / 'evidence/crop6_boundary_foreground_v1/chewinggum.py'
    nodes = [node for node in ast.parse(source.read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in ('move', 'locate')]
    namespace = dict(np=np, Image=study.Image, gaussian_filter=study.gaussian_filter,
                     label=study.label, binary_fill_holes=study.binary_fill_holes)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), '<frozen geometry only>', 'exec'), namespace)
    return namespace


def test_frozen_protocol_source_and_normal_identities():
    study.validate_protocol(study.read(study.PROTOCOL))


def test_exact_legacy_geometry_and_native_translation_on_synthetic():
    a = np.zeros((629, 811, 3), dtype=np.uint8)
    a[150:410, 160:480] = [190, 170, 150]
    old = legacy()
    b, delta = study.move(a, 12, -8)
    b_old, delta_old = old['move'](a, 12, -8)
    np.testing.assert_array_equal(b, b_old)
    np.testing.assert_array_equal(delta, delta_old)
    z = study.locate(b)
    z_old = old['locate'](b)
    for key in ('center', 'mask', 'box'):
        np.testing.assert_array_equal(z[key], z_old[key])
    for key in ('area', 'contrast', 'touch', 'otsu'):
        assert z[key] == z_old[key]


def test_quantile_pure_translation_and_dim_geometry():
    a = rectangle()
    old = study.locate(a)
    occupancy = old['bright_occupancy']
    clean = study.locate(a, occupancy)
    bright = study.photometric(a, .7)
    light = study.locate(bright, occupancy)
    transformed, delta = study.move(bright, 12, -8)
    z = study.locate(transformed, occupancy)
    errors = study.errors(clean, light, z, delta)
    assert max(errors.values()) < 1e-10
    assert study.coverage(z, clean['mask'], delta)['padded_bbox_proxy_coverage'] == 1


@pytest.mark.parametrize('value,reason', [(0, 'empty_foreground'), (255, 'all_foreground')])
def test_invalid_foreground_explicit_rejection(value, reason):
    z = study.locate(np.full((448, 448, 3), value, dtype=np.uint8))
    assert not z['valid'] and z['invalid_reason'] == reason
    assert study.rejection(z, {}, study.ARMS[2]) == [reason]
    assert z['center'] is None


def test_quantile_saturation_tie_is_rejected_not_spatially_broken():
    a = np.zeros((448, 448, 3), dtype=np.uint8)
    a[70:370, 70:370] = 255
    z = study.locate(a, .05)
    assert z['threshold_tie_fraction'] > .05
    assert not z['valid'] and z['invalid_reason'] == 'empty_foreground'


def row(error=0., reject=False):
    return dict(e_total=error, e_light=error, e_shift=0., reject=reject,
                support_proxy_recall=1., support_proxy_precision=1., support_proxy_iou=1.,
                bbox_proxy_coverage=1., padded_bbox_proxy_coverage=1.)


def test_invalid_error_is_not_dropped_or_fallback_zero():
    rows = [row() for _ in range(24)] + [row(None, True)]
    result = study.summary(rows)
    assert result['invalid_count'] == 1 and result['reject_rate'] == .04
    assert result['e_total_p95_full'] is None and not result['PASS']
    assert result['e_total_p95_accepted_only'] == 0
    assert result['fallback_center_error'] == 'NOT_DEFINED'


def test_accepted_only_does_not_hide_bad_full_geometry():
    rows = [row() for _ in range(23)] + [row(8., True), row(9., True)]
    result = study.summary(rows)
    assert result['e_total_p95_accepted_only'] == 0
    assert result['e_total_max_full'] == 9 and result['reject_rate'] == .08
    assert not result['PASS']


def test_undefined_light_anchor_blocks_geometry_despite_valid_total():
    rows = [row() for _ in range(25)]
    rows[-1].update(e_light=None, e_shift=None, reject=True)
    result = study.summary(rows)
    assert result['e_total_p95_full'] == 0
    assert result['invalid_count'] == 1 and not result['PASS']


def test_no_accepted_cases_remains_undefined():
    result = study.summary([row(2., True) for _ in range(25)])
    assert result['accepted_n'] == 0 and result['e_total_p95_accepted_only'] is None
    assert not result['PASS']


def test_error_components_keep_photometric_bias_separate():
    clean = dict(valid=True, center=np.array([100., 200.]))
    light = dict(valid=True, center=np.array([100., 192.]))
    shifted = dict(valid=True, center=np.array([112., 184.]))
    assert study.errors(clean, light, shifted, np.array([12., -8.])) == dict(e_light=8., e_shift=0., e_total=8.)


def test_coverage_expansion_reports_precision_cost():
    a = rectangle()
    clean = study.locate(a)
    expanded = dict(clean)
    expanded['mask'] = np.ones_like(clean['mask'])
    expanded['box'] = [0, 0, 447, 447]
    result = study.coverage(expanded, clean['mask'], np.zeros(2))
    assert result['padded_bbox_proxy_coverage'] == result['support_proxy_recall'] == 1
    assert result['support_proxy_precision'] < .3 and result['support_proxy_iou'] < .3


def test_output_safety_rejects_existing_overlap_and_frozen_paths(tmp_path):
    assets = tmp_path / 'assets'
    assets.mkdir()
    with pytest.raises(RuntimeError, match='OUTPUT_ALREADY_EXISTS'):
        study.safe_output_paths(assets, tmp_path / 'details', assets)
    with pytest.raises(RuntimeError, match='OUTPUT_PATHS_OVERLAP'):
        study.safe_output_paths(tmp_path / 'new', tmp_path / 'new/details', assets)
    with pytest.raises(RuntimeError, match='FROZEN_EVIDENCE_OUTPUT_PROTECTED'):
        study.safe_output_paths(study.ENTRY / 'evidence/nonexistent_b2_output', tmp_path / 'details', assets)
    broken = tmp_path / 'broken'
    broken.symlink_to(tmp_path / 'uncreated_target')
    with pytest.raises(RuntimeError, match='OUTPUT_ALREADY_EXISTS'):
        study.safe_output_paths(broken, tmp_path / 'details', assets)
