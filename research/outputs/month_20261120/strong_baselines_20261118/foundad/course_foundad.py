"""Replay final FoundAD checkpoints, then apply the frozen VisA course evaluator."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np


ROOT = Path("/mnt/data/kaigeliang/strong_baselines_20261118")
REPO = ROOT / "source/FoundAD/foundad"
OUTPUT = ROOT / "foundad_course/course_eval_seed0_k124_v1"
GATE_EVAL_SHA = "ad226c50ef12c93470a5d79259252d1d4757cacb69c4277a878161913409887b"
WEIGHT_SHA = "c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998"
SCRIPT = Path(__file__).resolve()
CHECKPOINT_STEPS = {1: 2000, 2: 6000, 4: 12000}
SHOTS = tuple(CHECKPOINT_STEPS)


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def protocol():
    common = load_module("frozen_course_evaluator", ROOT / "course_gate.py")
    assert common.sha(ROOT / "course_gate.py") == GATE_EVAL_SHA
    common.OUTPUT, common.SHOTS = OUTPUT, SHOTS
    # Only the powered comparison rows are projected; the underlying manifest stays frozen.
    def load_comparison_manifest():
        manifest = common.json.loads(common.COURSE.read_text())
        assert common.sha(common.COURSE) == common.MANIFEST_SHA
        assert len(manifest["classes"]) == 12 and set(manifest["shots"]) == {1, 2, 4, 8}
        return manifest["classes"]
    common.load_manifest = load_comparison_manifest
    return common


def load_checkpoint(common, manifest, k, ad, torch):
    name = f"visa_k{k}_s0"
    folder = ROOT / "foundad_course/production" / name
    receipt = common.json.loads((folder / "complete.json").read_text())
    assert (receipt["status"], receipt["k"], receipt["seed"], receipt["epochs"], receipt["smoke"]) == (
        "TRAIN_COMPLETE", k, 0, 2000, False)
    cfg = common.json.loads((folder / "config.json").read_text())
    view = ROOT / "normal_reference_views" / name
    view_receipt = common.json.loads((view / "identity.json").read_text())
    assert (view_receipt["manifest_sha256"], view_receipt["seed"], view_receipt["k"]) == (
        common.MANIFEST_SHA, 0, k)
    assert cfg["data"]["train_root"] == str(view) and cfg["data"]["dataset"] == "visa"
    assert set(cfg["data"]["visa_classnames"]) == set(manifest)
    assert cfg["meta"] == cfg["app"]["meta"] and cfg["meta"]["model"] == "dinov3"
    assert cfg["meta"]["crop_size"] == 512 and cfg["meta"]["n_layer"] == 3
    assert cfg["testing"]["K_top_visa"] == 6
    for cls, spec in manifest.items():
        refs = spec["seeds"]["0"][str(k)]["references"]
        cal = spec["seeds"]["0"][str(k)]["calibration"]
        assert len(refs) == k and len(cal) == 20 and not set(refs) & set(cal + spec["test"])
        assert cal == spec["seeds"]["0"]["4"]["calibration"]
        assert view_receipt["references"][cls] == refs
        assert sorted(p.resolve(strict=True) for p in (view / "train" / cls).iterdir()) == sorted(
            (common.DATA / "data" / x).resolve(strict=True) for x in refs)
    ckpt = folder / f"train-step{CHECKPOINT_STEPS[k]}.pth.tar"
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert state["epoch"] == 2000 and state["projector"] is None
    model = ad._build_model(cfg["meta"]).eval()
    model.predictor.load_state_dict(state["predictor"], strict=True)
    return model, cfg, ckpt, {
        "checkpoint_sha256": common.sha(ckpt), "checkpoint": ckpt.name,
        "config_sha256": common.sha(folder / "config.json"),
        "reference_identity_sha256": common.sha(view / "identity.json"),
        "epochs": 2000, "normal_images_joint": 12 * k,
    }


def score(common, smoke, batch_size):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    sys.path.insert(0, str(REPO))
    from src import AD as ad
    from src.datasets.dataset import build_base_transform

    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    weight = ROOT / "dinov3_vitb16_hf_reverse_candidate.pth"
    weight_sha = common.sha(weight)
    assert weight_sha == WEIGHT_SHA
    assert common.json.loads((ROOT / "dinov3_parity.json").read_text())["status"] == "PASS"
    hub_load = torch.hub.load
    encoder = None

    def local_hub(repo, model, *args, **kwargs):
        nonlocal encoder
        assert (repo, model) == ("facebookresearch/dinov3", "dinov3_vitb16")
        if encoder is None:
            encoder = hub_load(str(ROOT / "source/dinov3"), model, source="local", weights=str(weight))
        return encoder

    manifest = common.load_manifest()
    with patch.object(torch.hub, "load", local_hub):
        loaded = {k: load_checkpoint(common, manifest, k, ad, torch) for k in SHOTS}
    base_cfg = loaded[SHOTS[0]][1]
    assert all(cfg["meta"] == base_cfg["meta"] for _, cfg, _, _ in loaded.values())
    assert all(model.encoder is encoder and model.projector is None for model, _, _, _ in loaded.values())
    transform = transforms.Compose(build_base_transform(512))
    score_dir = OUTPUT / "scores"
    score_dir.mkdir(parents=True, exist_ok=True)
    script_sha = common.sha(SCRIPT)
    check_info = {str(k): loaded[k][3] for k in SHOTS}

    def prepare(name):
        path = str(common.DATA / "data" / name)
        with Image.open(path) as img:
            return transform(img.convert("RGB")), path

    def encode(inputs, paths):
        return loaded[SHOTS[0]][0].target_features(inputs, paths, n_layer=3)

    def readout(model, z):
        err = F.mse_loss(z, model.predict(z), reduction="none").mean(dim=2)
        score = torch.topk(err, 6, dim=1).values.mean(dim=1)
        edge = math.isqrt(err.shape[1])
        assert edge**2 == err.shape[1]
        native_map = F.interpolate(err.view(-1, 1, edge, edge), size=(512, 512),
                                   mode="bilinear", align_corners=False)
        return score, native_map

    def common_map(native_map):
        return F.interpolate(native_map, size=(448, 448), mode="bilinear", align_corners=False)[:, 0]

    def normalize(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)

    if smoke:
        # Run the actual author scoring loop on a batch of calibration-only images; do not use test labels.
        cls = "candle"
        ids = manifest[cls]["seeds"]["0"]["4"]["calibration"][:batch_size]
        pairs = [prepare(name) for name in ids]
        inputs = torch.stack([t for t, _ in pairs]).cuda()
        paths = [p for _, p in pairs]
        batches = [{"image": t.unsqueeze(0), "mask": torch.zeros(1, 1, 512, 512), "image_path": [p],
                    "is_anomaly": [0], "image_name": [name]} for name, (t, p) in zip(ids, pairs)]
        report = {}
        for k, (model, cfg, ckpt, _) in loaded.items():
            captured = {}
            cfg = {**cfg, "data": {**cfg["data"], "test_root": "visa", "visa_classnames": [cls]},
                   "testing": {**cfg["testing"], "segmentation_vis": False}}

            def capture_image(values, *_):
                captured["score"] = values.copy()
                return {"auroc": 0., "aupr": 0.}

            def capture_pixels(values, *_):
                captured["map"] = values.copy()
                return {"auroc": 0.}

            with tempfile.TemporaryDirectory() as tmp:
                cfg["logging"] = {"folder": tmp, "write_tag": "native"}
                with patch.object(torch.hub, "load", local_hub), patch.object(
                        ad, "build_dataloader", return_value=(None, batches, None)), patch.object(
                        ad, "compute_imagewise_retrieval_metrics", capture_image), patch.object(
                        ad, "compute_pixelwise_retrieval_metrics", capture_pixels), patch.object(
                        ad, "calculate_pro", return_value=0.):
                    ad._evaluate_single_ckpt(ckpt, cfg)
            one = [readout(model, encode(inputs[i:i + 1], paths[i:i + 1])) for i in range(len(ids))]
            one_score = torch.cat([s for s, _ in one])
            one_map = torch.cat([m for _, m in one])
            multi_score, multi_map = readout(model, encode(inputs, paths))
            score_delta = float(np.max(abs(normalize(one_score).cpu().numpy() - captured["score"])))
            map_delta = float(np.max(abs(normalize(one_map).cpu().numpy()[:, 0] - captured["map"])))
            torch.testing.assert_close(multi_score, one_score, atol=2e-6, rtol=2e-4)
            torch.testing.assert_close(multi_map, one_map, atol=2e-6, rtol=2e-4)
            assert max(score_delta, map_delta) < 1e-6
            assert common_map(multi_map).shape == (len(ids), 448, 448)
            report[k] = {"author_normalized_image_max_abs": score_delta,
                         "author_normalized_native_map_max_abs": map_delta,
                         "batch_native_map_max_abs": float((multi_map - one_map).abs().max())}
        common.write_json(OUTPUT / "smoke.json", {"status": "PASS", "script_sha256": script_sha,
                          "manifest_sha256": common.MANIFEST_SHA, "checks": report,
                          "device": torch.cuda.get_device_name(), "batch_size": batch_size, "checkpoints": check_info})
        print("FOUNDAD_NATIVE_PARITY_PASS", report, flush=True)
        return

    gate = common.json.loads((OUTPUT / "smoke.json").read_text())
    assert gate["batch_size"] == batch_size and gate["status"] == "PASS" and gate["script_sha256"] == script_sha and gate["checkpoints"] == check_info
    seals = {}
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for cls, spec in manifest.items():
            ids = spec["seeds"]["0"]["4"]["calibration"] + spec["test"]
            assert len(ids) == len(set(ids))
            file, receipt_file = score_dir / f"{cls}.npz", score_dir / f"{cls}.json"
            if receipt_file.exists():
                seal = common.json.loads(receipt_file.read_text())
                assert seal["script_sha256"] == script_sha and seal["checkpoints"] == check_info
                assert seal["manifest_sha256"] == common.MANIFEST_SHA
                assert seal["score_sha256"] == common.sha(file)
                seals[cls] = seal
                continue
            maps = np.empty((len(SHOTS), len(ids), 448, 448), dtype=np.float32)
            scores = np.empty((len(SHOTS), len(ids)), dtype=np.float32)
            for i in range(0, len(ids), batch_size):
                j = min(i + batch_size, len(ids))
                pairs = list(pool.map(prepare, ids[i:j]))
                features = encode(torch.stack([t for t, _ in pairs]).cuda(), [p for _, p in pairs])
                for a, k in enumerate(SHOTS):
                    values, native = readout(loaded[k][0], features)
                    scores[a, i:j] = values.cpu().numpy()
                    maps[a, i:j] = common_map(native).cpu().numpy()
            assert np.isfinite(maps).all() and np.isfinite(scores).all()
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp, ids=np.array(ids), shots=np.array(SHOTS), scores=scores, maps=maps)
            tmp.replace(file)
            seals[cls] = {"script_sha256": script_sha, "checkpoints": check_info, "queries": len(ids),
                          "manifest_sha256": common.MANIFEST_SHA, "score_sha256": common.sha(file)}
            common.write_json(receipt_file, seals[cls])
            print("FOUNDAD_SCORE_CLASS_COMPLETE", cls, len(ids), round(time.perf_counter() - started, 1), flush=True)

    common.write_json(OUTPUT / "scores_sealed.json", {"status": "SCORES_SEALED", "manifest_sha256": common.MANIFEST_SHA,
                      "shots": SHOTS, "seed": 0, "backbone_sha256": weight_sha, "device": torch.cuda.get_device_name(),
                      "seconds": time.perf_counter() - started, "batch_size": batch_size,
                      "peak_gpu_allocated_bytes_joint": torch.cuda.max_memory_allocated(), "classes": seals})
    print("FOUNDAD_SCORES_SEALED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "score", "evaluate"])
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    ev = protocol()
    if args.stage == "evaluate":
        ev.evaluate()
    else:
        import torch
        with torch.inference_mode():
            score(ev, args.stage == "smoke", args.batch_size)
