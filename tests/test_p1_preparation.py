"""CPU conformance checks on synthetic arrays/metadata; no learned model forward."""
import ast
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/p1'))
from common import CONFIG
from prepare_data import build_selection
from trace_core import normalize_features, nearest, official_image_score, geometry, decode_matches, query_mask_occupancy


def official_function(file, name):
    tree = ast.parse(file.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[function], type_ignores=[])
    namespace = dict(np=np, cv2=cv2)
    exec(compile(ast.fix_missing_locations(module), str(file), 'exec'), namespace)
    return namespace[name]


def test_original_rotation_at_zero_is_identity():
    rotate = official_function(ROOT / 'third_party/AnomalyDINO/src/utils.py', 'rotate_image')
    rgb = np.random.default_rng(5).integers(0, 256, (91, 143, 3), dtype=np.uint8)
    assert np.array_equal(rotate(rgb, 0), rgb)


@pytest.mark.parametrize('n', [1, 99, 100, 1024, 1536])
def test_top1_matches_official_zero_filled_grid(n):
    official = official_function(ROOT / 'third_party/AnomalyDINO/src/post_eval.py', 'mean_top1p')
    d = np.random.default_rng(9).random(n).astype(np.float32)
    mask = np.random.default_rng(4).random(n) > .25
    grid = np.zeros(n, dtype=float)
    grid[mask] = d[mask]
    assert official_image_score(d, mask) == official(grid)


def test_augmented_neighbour_trace_and_containment():
    original = normalize_features(np.array([[1, 0], [0, 1]], dtype=np.float32))
    bank = np.concatenate([original, normalize_features(np.array([[.8, .6]], dtype=np.float32))])
    query = normalize_features(np.array([[.8, .6]], dtype=np.float32))
    d0, _ = nearest(original, query)
    da, ia = nearest(bank, query)
    assert da[0] == pytest.approx(0, abs=1e-6)
    assert d0[0] == pytest.approx(.2, abs=1e-6)
    blocks = [dict(offset=0, count=2, reference_image='normalA', angle=0,
                   geometry=geometry((28, 14), (14, 28), (1, 2), 0)),
              dict(offset=2, count=1, reference_image='normalA', angle=90,
                   geometry=geometry((14, 14), (14, 14), (1, 1), 90))]
    trace = decode_matches(ia, blocks)
    assert trace['source_block_id'].tolist() == [1]
    assert trace['source_angle_degrees'].tolist() == [90]
    assert (da <= d0 + 1e-6).all()


def test_duplicate_bank_does_not_change_distances():
    rng = np.random.default_rng(7)
    b, q = normalize_features(rng.normal(size=(7, 16))), normalize_features(rng.normal(size=(5, 16)))
    d, _ = nearest(b, q)
    dd, _ = nearest(np.tile(b, (8, 1)), q)
    np.testing.assert_allclose(d, dd, atol=2e-6)
    # Do not assert one unique match ID for tied features; ties are not rotation harm.


def test_provenance_inverse_warp_and_reflected_border_flag():
    block = dict(offset=0, count=4, angle=0, geometry=geometry((28, 28), (28, 28), (2, 2), 0))
    trace = decode_matches(np.array([0, 3]), [block])
    np.testing.assert_allclose(trace['source_original_center_xy'], [[6.5, 6.5], [20.5, 20.5]])
    block.update(angle=90, geometry=geometry((28, 28), (28, 28), (2, 2), 90))
    trace = decode_matches(np.array([0]), [block])
    np.testing.assert_allclose(trace['source_original_center_xy'], [[21.5, 6.5]], atol=1e-5)
    block.update(count=64, angle=45, geometry=geometry((112, 112), (112, 112), (8, 8), 45))
    assert decode_matches(np.array([0]), [block])['source_center_outside_original'][0]


def test_mask_join_preserves_cell_occupancy_and_crop():
    mask = np.zeros((28, 28), dtype=np.uint8)
    mask[:14, :14] = 255
    np.testing.assert_array_equal(query_mask_occupancy(mask, (28, 28), (2, 2)), [[1, 0], [0, 0]])


def test_selection_stable_nested_disjoint_and_confirmation_reserved():
    import csv
    with (ROOT / 'third_party/spot-diff/split_csv/1cls.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    config = json.loads(CONFIG.read_text())
    selection, reserved = build_selection(rows, config)
    second, second_reserved = build_selection(list(reversed(rows)), config)
    assert selection == second
    assert {r['image'] for r in reserved} == {r['image'] for r in second_reserved}
    dev = {r['image'] for r in selection['samples'] if r['role'] == 'development_query'}
    assert len(dev) == 96
    assert not dev & {r['image'] for r in reserved}
    for spec in selection['classes'].values():
        cal = set(spec['calibration'])
        assert len(cal) == 32
        for refs in spec['references'].values():
            assert refs['1'] == refs['4'][:1]
            assert len(set(refs['4'])) == 4
            assert not set(refs['4']) & cal


def test_runner_default_and_incomplete_authorization_refuse_before_torch_import(tmp_path):
    # Trap any premature heavy import. The default entry point must reject immediately.
    (tmp_path / 'torch.py').write_text('raise RuntimeError("FORBIDDEN_EARLY_TORCH_IMPORT")\n')
    import os
    env = dict(os.environ, PYTHONPATH=str(tmp_path), CUDA_VISIBLE_DEVICES='')
    for flags in [[], ['--execute-gpu']]:
        p = subprocess.run([sys.executable, str(ROOT/'scripts/p1/run_diagnostic.py'), *flags],
                           capture_output=True, text=True, env=env)
        assert p.returncode != 0
        assert 'WAIT_FOR_USER_GPU_COMMAND' in p.stderr
        assert 'FORBIDDEN_EARLY_TORCH_IMPORT' not in p.stderr


def test_no_zero_norm_features_or_out_of_range_source_indices():
    with pytest.raises(ValueError):
        normalize_features(np.zeros((1, 3)))
    block = dict(offset=0, count=1, angle=0, geometry=geometry((14, 14), (14, 14), (1, 1), 0))
    with pytest.raises(ValueError):
        decode_matches(np.array([1]), [block])


def test_normal_only_threshold_has_finite_sample_boundary():
    from analyze_diagnostic import normal_threshold
    assert normal_threshold(list(range(32))) == 31
    assert np.isinf(normal_threshold([.1]))


@pytest.mark.parametrize('rotation', [False, True])
def test_end_to_end_synthetic_scores_match_official_cpu_path(tmp_path, monkeypatch, rotation):
    """Exercise original detection.py with deterministic unlearned features, not a DINO forward."""
    sys.path.insert(0, str(ROOT / 'third_party/AnomalyDINO'))
    from src.detection import run_anomaly_detection
    from src.utils import augment_image
    import torch
    # The official CPU-FAISS path contains unconditional CUDA synchronize. Do not call it.
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    cls = 'fixture'
    rng = np.random.default_rng(81)
    images = {}
    for folder, name in [('train/good', '000.JPG'), ('test/good', '001.JPG'), ('test/bad', '002.JPG')]:
        image = rng.integers(1, 255, (28, 28, 3), dtype=np.uint8)
        path = tmp_path / cls / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        # Match the official reader's JPEG decode, rather than comparing with pre-encode pixels.
        images[folder] = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)

    class Dummy:
        def prepare_image(self, rgb):
            return rgb, (2, 2)

        def extract_features(self, rgb):
            return np.stack([rgb[y:y+14, x:x+14].mean(axis=(0, 1))
                             for y in [0, 14] for x in [0, 14]]).astype(np.float32)

        def compute_background_mask(self, features, grid, threshold=10, masking_type=False):
            return np.array([True, False, True, True]) if masking_type else np.ones(4, dtype=bool)

    output = tmp_path / 'official_output'
    scores, _, _ = run_anomaly_detection(Dummy(), cls, str(tmp_path), 1, {cls: ['bad']}, str(output),
                  save_examples=False, masking=True, mask_ref_images=False, rotation=rotation,
                  faiss_on_cpu=True, save_patch_dists=True, save_tiffs=False)
    refs = augment_image(images['train/good']) if rotation else [images['train/good']]
    bank = normalize_features(np.concatenate([Dummy().extract_features(rgb) for rgb in refs]))
    for folder in ['test/good', 'test/bad']:
        query = normalize_features(Dummy().extract_features(images[folder]))
        dist, _ = nearest(bank, query)
        mask = np.array([True, False, True, True])
        name = '001' if folder == 'test/good' else '002'
        kind = folder.split('/')[-1]
        assert official_image_score(dist, mask) == pytest.approx(scores[f'{kind}/{name}.JPG'], abs=1e-7)
        native = np.load(output / 'anomaly_maps/seed=0' / cls / folder / f'{name}.npy')
        np.testing.assert_allclose(native.ravel(), np.where(mask, dist, 0), atol=1e-7)
