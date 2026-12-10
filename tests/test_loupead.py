"""Unit and end-to-end tests for LoupeAD scoring, calibration and CLI inference."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn.functional as F

from loupead import (
    LoupeADDetector,
    OKNGPrediction,
    OPERATING_MODES,
    compute_image_metrics,
    four_corner_boxes,
    foveated_nested_score,
    render_rgb_guided_map,
    rotate8,
    route_scale_semantic,
    stitch_four_windows,
    top_mean,
)
from scripts import predict_loupead


class MockPatchEncoder:
    """Deterministic lightweight ViT-like encoder returning (N, 1024, 16) unit tokens."""

    def __init__(self, dim: int = 16):
        self.device = torch.device("cpu")
        self.dim = dim
        self.view_counts = []

    def encode_early_late(self, images, batch_size: int = 16):
        self.view_counts.append(len(images))
        early_list, late_list = [], []
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, 32), torch.linspace(0.0, 1.0, 32), indexing="ij"
        )
        coords = torch.stack([yy.ravel(), xx.ravel()], dim=-1)
        for im in images:
            arr = np.asarray(im.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            base = torch.cat([torch.from_numpy(arr.reshape(1024, 3)), coords], dim=-1)
            e = F.normalize(torch.cat([base, torch.zeros(1024, self.dim - 5)], dim=-1) + 1e-4, dim=-1)
            l = F.normalize(torch.cat([base * 0.5, torch.full((1024, self.dim - 5), 0.25)], dim=-1) + 1e-4, dim=-1)
            early_list.append(e)
            late_list.append(l)
        return torch.stack(early_list, dim=0), torch.stack(late_list, dim=0)


def _save_img(path: Path, arr: np.ndarray) -> Path:
    Image.fromarray(arr.astype(np.uint8)).save(path)
    return path


def test_default_is_foveated_and_legacy_presets_match_paper_modes():
    assert LoupeADDetector(encoder=MockPatchEncoder()).mode == "foveated"
    assert OPERATING_MODES["foveated"] == OPERATING_MODES["hicrop_route"]
    assert OPERATING_MODES["fast"] == OPERATING_MODES["direct"]


def test_foveated_score_matches_scale_semantic_routing():
    rng = np.random.default_rng(42)
    b_10, fine, b_12 = rng.uniform(0, 2, size=(3, 200))
    g = rng.uniform(0, 1, size=b_10.shape)
    b_10[0] = fine[1] = b_12[2] = 0.0
    nested = foveated_nested_score(b_10, fine, b_12, g)
    routed = route_scale_semantic(b_10, fine, b_12, g, gamma_f=0.50, gamma_l=0.25, tau=0.0)
    np.testing.assert_allclose(nested, routed, rtol=0, atol=1e-12)


def test_foveated_score_boundary_limits():
    b_10, fine, b_12 = 0.30, 0.85, 0.47
    b_bar = np.sqrt(b_10 * b_12)
    assert foveated_nested_score(b_10, fine, b_12, 1.0) == pytest.approx(
        np.sqrt(b_10 * fine), rel=0, abs=1e-12,
    )
    assert foveated_nested_score(b_10, fine, b_12, 0.0) == pytest.approx(
        np.sqrt(b_10 * b_bar), rel=0, abs=1e-12,
    )


def test_image_ap_integrates_recall_at_distinct_score_thresholds():
    labels = np.array([False, True, True, False, True])
    scores = np.array([0.8, 0.9, 0.4, 0.7, 0.8])
    # Recall increases by 1/3 at each of the thresholds 0.9, 0.8, 0.4.
    expected = 100.0 * (1.0 + 2 / 3 + 3 / 5) / 3
    assert compute_image_metrics(labels, scores)["image_ap"] == pytest.approx(expected, rel=0, abs=1e-12)


def test_fast_and_foveated_fit_calibrate_and_predict():
    rng = np.random.default_rng(7)
    base = np.full((112, 112, 3), 120, dtype=np.uint8)
    refs = [Image.fromarray(np.clip(base + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)) for _ in range(2)]
    cals = [Image.fromarray(np.clip(base + rng.integers(-4, 5, base.shape), 0, 255).astype(np.uint8)) for _ in range(20)]
    ng_arr = base.copy()
    ng_arr[42:66, 42:66] = [250, 20, 20]
    query = Image.fromarray(ng_arr)

    maps = {}
    for mode in ("fast", "foveated"):
        enc = MockPatchEncoder()
        det = LoupeADDetector(encoder=enc, mode=mode)
        foveated = mode == "foveated"
        assert det.needs_fine_bank is foveated
        assert det.use_rgb_guide is True
        det.fit(refs)
        assert det._coarse_early_bank.shape[:2] == (len(refs), 32 * 1024)
        if foveated:
            assert enc.view_counts == [32, 72] * len(refs)
            assert det._fine_banks.shape[:3] == (len(refs), 72, 1024)
        else:
            assert enc.view_counts == [32] * len(refs)
            assert det._fine_banks is None

        enc.view_counts.clear()
        thr = det.calibrate_q95(cals)
        assert np.isfinite(thr) and thr >= 0.0
        assert enc.view_counts == ([4, 1] if foveated else [4]) * len(cals)

        prediction = det.predict(query, return_map=False)
        assert prediction.fine_triggered is foveated
        if foveated:
            assert prediction.selected_fine_index == 4
            assert prediction.f_fine is not None
            expected = foveated_nested_score(
                prediction.b_early, prediction.f_fine, prediction.b_late, prediction.concentration_g,
            )
            assert prediction.image_score == pytest.approx(expected, rel=0, abs=1e-12)
        else:
            assert prediction.f_fine is None
            assert prediction.image_score == prediction.b_early

        ok_res = det.predict_ok_ng(refs[0], thr)
        assert isinstance(ok_res, OKNGPrediction)
        assert ok_res.verdict == "OK"
        assert ok_res.anomaly_map.shape == (448, 448)
        ng_res = det.predict_ok_ng(query, thr)
        assert ng_res.verdict == "NG"
        assert ng_res.image_score == prediction.image_score
        assert ng_res.anomaly_map.shape == (448, 448)
        maps[mode] = ng_res.anomaly_map

    np.testing.assert_array_equal(maps["fast"], maps["foveated"])


def test_geometry_and_stitching_parity():
    boxes = four_corner_boxes(700, 700)
    assert boxes == [(0, 0, 400, 400), (300, 0, 700, 400), (0, 300, 400, 700), (300, 300, 700, 700)]
    stitched = stitch_four_windows(np.full((4, 32, 32), 0.31, dtype=np.float64))
    assert stitched.shape == (56, 56)
    assert top_mean(stitched, 31) == pytest.approx(0.31)
    assert len(rotate8(Image.new("RGB", (64, 64)))) == 8

    guided = render_rgb_guided_map(Image.new("RGB", (128, 128), (50, 80, 120)), stitched, stitched, output_size=448)
    assert guided.shape == (448, 448)


@pytest.mark.parametrize("mode", ["fast", "foveated"])
def test_predict_loupead_cli_end_to_end(tmp_path: Path, monkeypatch, mode):
    refs_dir = tmp_path / "refs"
    cal_dir = tmp_path / "cal"
    q_dir = tmp_path / "q"
    out_dir = tmp_path / "out"
    for d in (refs_dir, cal_dir, q_dir):
        d.mkdir()

    base = np.full((112, 112, 3), 100, dtype=np.uint8)
    ref = _save_img(refs_dir / "ref.png", base)
    cal_paths = [_save_img(cal_dir / f"c{i}.png", np.clip(base + (i % 3), 0, 255)) for i in range(6)]
    q_ok = _save_img(q_dir / "ok.png", base)
    ng = base.copy()
    ng[40:68, 40:68] = [255, 10, 10]
    q_ng = _save_img(q_dir / "ng.png", ng)

    monkeypatch.setattr(predict_loupead, "DINOv3Backbone", lambda **kwargs: MockPatchEncoder())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "predict_loupead.py",
            "--mode", mode,
            "--references", str(ref),
            "--calibration-normals", *[str(p) for p in cal_paths],
            "--queries", str(q_ok), str(q_ng),
            "--save-maps",
            "--output-dir", str(out_dir),
        ],
    )
    predict_loupead.main()

    summary = json.loads((out_dir / "predictions.json").read_text())
    assert summary["method"] == "LoupeAD"
    assert summary["mode"] == mode
    assert summary["queries"][0]["verdict"] == "OK"
    assert summary["queries"][1]["verdict"] == "NG"
    assert (out_dir / "query_00000_overlay.png").exists()
    assert (out_dir / "query_00001_heatmap.png").exists()


def test_part1_template_and_cli_entrypoints(tmp_path: Path):
    import subprocess
    from scripts.eval_part1_template import score_template_query

    ref = np.full((448, 448, 3), 0.45, dtype=np.float32)
    normal_q = np.full((448, 448, 3), 0.46, dtype=np.float32)
    defect_q = normal_q.copy()
    defect_q[180:220, 180:220] = [0.95, 0.1, 0.1]

    s_ok, map_ok = score_template_query(normal_q, [ref], use_ecc=False)
    s_ng, map_ng = score_template_query(defect_q, [ref], use_ecc=False)
    assert map_ok.shape == (448, 448) and map_ng.shape == (448, 448)
    assert s_ng > s_ok

    repo_root = Path(__file__).resolve().parent.parent
    for script in [
        "predict_loupead.py", "eval_benchmark.py", "eval_part1_template.py",
        "eval_course_dinov2.py", "eval_spectral_mechanism.py",
    ]:
        proc = subprocess.run([sys.executable, str(repo_root / "scripts" / script), "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"


@pytest.mark.parametrize("ecc", [False, True], ids=["template", "ecc"])
def test_template_csv_reports_image_ap_and_pixel_metrics(tmp_path, monkeypatch, ecc):
    from scripts import eval_part1_template

    category = tmp_path / "custom_product"
    normal = np.full((64, 64, 3), 120, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[24:40, 24:40] = 255
    defect = normal.copy()
    defect[mask > 0] = [250, 20, 20]
    for filename, pixels in (
        ("train/good/0.png", normal),
        ("train/good/1.png", normal),
        ("test/good/0.png", normal),
        ("test/bad/0.png", defect),
        ("ground_truth/bad/0_mask.png", mask),
    ):
        path = category / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        _save_img(path, pixels)

    output = tmp_path / "metrics.csv"
    args = [
        "eval_part1_template", "--data-root", str(tmp_path), "--dataset", "custom",
        "--n-cal", "1", "--shots", "1", "--seeds", "0", "--eval-pixel",
        "--output-csv", str(output),
    ]
    monkeypatch.setattr(sys, "argv", args + (["--ecc"] if ecc else []))
    eval_part1_template.main()
    with output.open(newline="") as handle:
        row, = csv.DictReader(handle)
    assert float(row["image_auroc"]) == float(row["image_ap"]) == 100.0
    assert all(float(row[key]) > 90.0 for key in ("pixel_auroc", "pixel_ap", "aupro_030"))
