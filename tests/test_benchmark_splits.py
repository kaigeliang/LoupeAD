import json
from pathlib import Path

import numpy as np
import pytest

from scripts.benchmark_splits import reference_draws


SPLITS = Path(__file__).resolve().parents[1] / "benchmarks" / "splits"


@pytest.mark.parametrize("dataset,category,expected", [
    ("visa", "candle", "0218.JPG"), ("mvtec", "bottle", "085.png"),
])
def test_frozen_draws_in_prepared_layout(tmp_path, dataset, category, expected):
    spec = json.loads((SPLITS / f"{dataset}.json").read_text())
    entry = spec["classes"][category]
    train = tmp_path / category / "train" / "good"
    cal = [train / Path(name).name for name in entry["calibration"]]
    pool = sorted({train / Path(name).name for cell in entry["references"] for name in cell})
    full = reference_draws(category, cal, pool, [1, 2, 4, 8], [0, 1, 2])
    for cell, names in zip(spec["cells"], entry["references"], strict=True):
        paths = full[tuple(cell)]
        assert [p.name for p in paths] == [Path(name).name for name in names]
        assert set(paths).isdisjoint(cal)
    assert full[1, 0] == [train / expected]
    assert reference_draws(category, cal, pool, [1], [0], dataset)[1, 0] == full[1, 0]
    with pytest.raises(ValueError, match="calibration"):
        reference_draws(category, cal[1:], pool, [1], [0], dataset)
    with pytest.raises(FileNotFoundError, match=expected):
        reference_draws(category, cal, [p for p in pool if p.name != expected], [1], [0], dataset)
    with pytest.raises(ValueError, match="no published"):
        reference_draws(category, cal, pool, [1], [4], dataset)


def test_custom_draws_retain_reproducibility(tmp_path):
    paths = [tmp_path / f"{i}.png" for i in range(12)]
    cal, pool = paths[:2], paths[2:]
    custom = reference_draws("new-product", cal, pool, [1, 3], [9])
    assert custom == reference_draws("new-product", cal, pool, [1, 3], [9], "custom")
    assert custom[3, 9][:1] == custom[1, 9]
    assert len(set(custom[3, 9])) == 3 and set(custom[3, 9]).isdisjoint(cal)
    assert reference_draws("candle", cal, pool, [1], [9], "custom")[1, 9][0] in pool


def test_template_scores_before_map_quantization(tmp_path):
    import cv2
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from scripts.eval_part1_template import load_template_image, score_template_pair, template_descriptor

    rng = np.random.default_rng(23)
    image = Image.fromarray(rng.integers(0, 256, (73, 117, 3), dtype=np.uint8))
    path = tmp_path / "sample.png"
    image.save(path)
    query = load_template_image(path)
    native = np.asarray(image.resize((int(448 * 117 / 73), 448), Image.Resampling.BICUBIC))
    assert np.array_equal(query, native[:, :native.shape[1] // 14 * 14])
    desc = cv2.resize(query, (56, 56), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    np.testing.assert_array_equal(template_descriptor(query), desc)
    ref = query[::2, ::2].copy()
    aligned = cv2.resize(ref, (query.shape[1], query.shape[0]), interpolation=cv2.INTER_LINEAR)
    residual = np.abs(query.astype(np.float32) - aligned.astype(np.float32)).mean(axis=2) / 255
    amap = gaussian_filter(cv2.resize(residual, (448, 448)), 4)
    score, reduced = score_template_pair(query, ref)
    np.testing.assert_array_equal(reduced, amap.astype(np.float16))
    expected = np.sort(amap.ravel())[-(amap.size // 100):].mean()
    assert score == pytest.approx(expected, abs=1e-8)
    assert abs(score - float(reduced.ravel().max())) > 1e-4


def test_dinov3_entrypoint_receives_published_paths(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from scripts import eval_benchmark

    spec = json.loads((SPLITS / "visa.json").read_text())["classes"]["candle"]
    train = tmp_path / "candle" / "train" / "good"
    train.mkdir(parents=True)
    for file in spec["calibration"] + spec["references"][0]:
        (train / Path(file).name).touch()
    for row in spec["test"]:
        directory = tmp_path / "candle" / "test" / ("bad" if row["anomaly"] else "good")
        directory.mkdir(parents=True, exist_ok=True)
        (directory / Path(row["image"]).name).touch()

    fits = []
    class CaptureDetector:
        def __init__(self, **_):
            pass

        def fit(self, paths):
            fits.append(paths)

        def predict(self, path, return_map):
            score = float(path.parent.name == "bad")
            return SimpleNamespace(b_early=score, b_late=score, f_fine=None, concentration_g=0)

    monkeypatch.setattr(eval_benchmark, "DINOv3Backbone", lambda **_: object())
    monkeypatch.setattr(eval_benchmark, "LoupeADDetector", CaptureDetector)
    monkeypatch.setattr(sys, "argv", [
        "eval_benchmark", "--data-root", str(tmp_path), "--shots", "1", "--seeds", "0",
        "--output-csv", str(tmp_path / "output.csv"),
    ])
    eval_benchmark.main()
    assert fits == [[train / "0218.JPG"]]
    assert (tmp_path / "output.csv").read_text().splitlines()[1].startswith("candle,1,0,direct,100.")

    # The same split is valid for image metrics, but an unlabeled defect is invalid for pixel metrics.
    monkeypatch.setattr(sys, "argv", sys.argv + ["--eval-pixel"])
    with pytest.raises(FileNotFoundError, match="Missing .* anomaly masks"):
        eval_benchmark.main()


def test_incomplete_published_test_split_is_rejected():
    from scripts.benchmark_splits import validate_test_split

    with pytest.raises(ValueError, match="official test set mismatch"):
        validate_test_split("candle", [Path("candle/test/good/0790.JPG")], np.array([False]))
    subset = [Path("candle/test/good/0790.JPG")]
    validate_test_split("candle", subset, np.array([False]), allow_subset=True)
    with pytest.raises(ValueError, match="duplicate files 1"):
        validate_test_split("candle", subset * 2, np.array([False, False]), allow_subset=True)
    with pytest.raises(ValueError, match="unexpected 1"):
        validate_test_split("candle", subset, np.array([True]), allow_subset=True)
    validate_test_split("private", [Path("private/test/good/a.png")], np.array([False]))
