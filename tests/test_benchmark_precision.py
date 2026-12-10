from pathlib import Path
import sys

from PIL import Image
import pytest
import torch
import torch.nn.functional as F

from loupead.backbone import DINOv3Backbone
from loupead.detector import _distance_to_banks
from scripts import eval_benchmark


@pytest.mark.parametrize(("mode", "args", "precision", "rotation"), [
    ("direct", [], "fp32", "opencv_reflect"),
    ("fast", ["--dataset", "mvtec"], "fp32", "opencv_reflect"),
    ("foveated", ["--dataset", "visa"], "fp32", "opencv_reflect"),
    ("hicrop_route", [], "mixed", "pillow_black"),
    ("foveated", ["--dataset", "mvtec", "--precision", "mixed", "--rotation-border", "pillow_black"],
     "mixed", "pillow_black"),
])
def test_benchmark_profiles_do_not_depend_on_dataset(monkeypatch, mode, args, precision, rotation):
    monkeypatch.setattr(sys, "argv", ["eval_benchmark", "--mode", mode, "--data-root", ".",
                                     "--output-csv", "x.csv", *args])
    options = eval_benchmark.parse_args()
    assert (options.precision, options.rotation_border) == (precision, rotation)


def test_fp32_encoding_and_retrieval_resist_ambient_autocast(monkeypatch):
    class LocalModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
            self.project = torch.nn.Linear(3, 4)

        def get_intermediate_layers(self, tensor, **kwargs):
            out = self.project(tensor.flatten(2).transpose(1, 2))
            assert out.dtype == torch.float32
            return out, out

    monkeypatch.setattr(torch.hub, "load", lambda *_, **__: LocalModel())
    enc = DINOv3Backbone(device="cpu", repo_dir=Path("."), precision="fp32")
    image = Image.new("RGB", (3, 2), (5, 129, 220))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        encoded, _ = enc.encode_early_late([image])
        assert encoded.dtype == torch.float32
        query = F.normalize(torch.tensor([[0.27, 0.73]], dtype=torch.float32), dim=-1)
        bank = F.normalize(torch.tensor([[[0.31, 0.7]]], dtype=torch.float32), dim=-1)
        distances = _distance_to_banks(query, bank)
    expected = (1 - query @ bank[0].T).item()
    assert distances.item() == pytest.approx(expected, abs=2e-7)
    assert DINOv3Backbone(device="cpu", repo_dir=Path(".")).precision == "mixed"


@pytest.mark.parametrize(("mode", "precision", "rotation"), [
    ("fast", "fp32", "opencv_reflect"),
    ("foveated", "mixed", "pillow_black"),
    ("hicrop_route", "mixed", "pillow_black"),
])
def test_pixel_evaluation_streams_test_masks_and_equal_weights_regions(tmp_path, monkeypatch, mode, precision, rotation):
    import csv
    from types import SimpleNamespace
    import numpy as np

    category = tmp_path / "custom_product"
    train = category / "train" / "good"
    test = category / "test"
    masks = category / "ground_truth" / "defect"
    for folder in (train, test / "good", test / "defect", masks):
        folder.mkdir(parents=True)
    for name in ("0.png", "1.png", "2.png"):
        (train / name).touch()
    for label in ("good", "defect"):
        (test / label / "0.png").touch()
    native = np.zeros((7, 13), dtype=np.uint8)
    native[1, 1] = 1
    native[4:6, 7:10] = 2
    mask_image = Image.fromarray(native)
    mask_image.save(masks / "0_mask.png")
    target = np.asarray(mask_image.resize((448, 448), Image.Resampling.NEAREST))
    expected_calls = []

    class Detector:
        def __init__(self, encoder, **kwargs):
            assert encoder == precision
            assert kwargs["mode"] == mode
            assert (kwargs["rotation"], kwargs["batch_size"]) == (rotation, 4)

        def fit(self, refs):
            assert refs == [train / "2.png"]

        def predict(self, path, return_map):
            expected_calls.append((path, return_map))
            score = float(path.parent.name == "defect")
            heat = None
            if return_map:
                heat = np.full(target.shape, .2, dtype=np.float32)
                if score:
                    heat[target == 1] = .9
                    heat[target == 2] = .1
            return SimpleNamespace(
                image_score=score,
                fine_triggered=mode != "fast",
                b_early=1 - score if mode == "foveated" else score,
                b_late=score,
                f_fine=score if mode != "fast" else None,
                concentration_g=0.6 if score else 0.2,
                anomaly_map=heat,
            )

    output = tmp_path / "scores.csv"
    monkeypatch.setattr(eval_benchmark, "DINOv3Backbone", lambda **kwargs: kwargs["precision"])
    monkeypatch.setattr(eval_benchmark, "LoupeADDetector", Detector)
    monkeypatch.setattr(sys, "argv", [
        "eval_benchmark", "--mode", mode, "--data-root", str(tmp_path), "--dataset", "custom", "--n-cal", "2",
        "--shots", "1", "--seeds", "0", "--eval-pixel", "--bank-batch-size", "4",
        "--precision", precision, "--rotation-border", rotation, "--output-csv", str(output),
    ])
    eval_benchmark.main()
    assert expected_calls == [(train / "0.png", False), (train / "1.png", False),
                              (test / "defect" / "0.png", True), (test / "good" / "0.png", True)]
    with output.open(newline="") as handle:
        rows = {row["arm"]: row for row in csv.DictReader(handle)}
    if mode == "hicrop_route":
        assert list(rows) == [
            "direct", "fixed_0.25", "conc_zoom", "hicrop_route_l015", "hicrop_route", "hicrop_route_hinge",
        ]
        assert float(rows["hicrop_route_hinge"]["fine_trigger_pct"]) == 50.0
    else:
        assert list(rows) == [mode]
    row = rows[mode]
    assert float(row["image_auroc"]) == float(row["image_ap"]) == 100.0
    assert float(row["fine_trigger_pct"]) == (0.0 if mode == "fast" else 100.0)
    positive = np.count_nonzero(target)
    high_fraction = np.count_nonzero(target == 1) / positive
    assert float(row["pixel_auroc"]) == pytest.approx(100 * high_fraction)
    assert float(row["pixel_ap"]) == pytest.approx(100 * (high_fraction + (1 - high_fraction) * positive / (2 * target.size)))
    assert float(row["aupro_030"]) == pytest.approx(50.)
