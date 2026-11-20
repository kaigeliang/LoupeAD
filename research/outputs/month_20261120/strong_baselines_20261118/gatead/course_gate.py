"""Export frozen GATE-AD scores and evaluate them under the VisA course protocol."""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/data/kaigeliang/strong_baselines_20261118")
DATA = ROOT.parent / "hiad_course_20261117"
RUN = ROOT / "gate_course"
OUTPUT = RUN / "course_eval_seed0_v1"
COURSE = DATA / "course_runtime/course_manifest.json"
FULL = DATA / "course_runtime/full_manifest.json"
MANIFEST_SHA = "b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c"
FULL_SHA = "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
CKPT_DIR = RUN / "production"
SHOTS = (4, 1, 2, 8)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def load_manifest():
    assert sha(COURSE) == MANIFEST_SHA
    manifest = json.loads(COURSE.read_text())
    assert len(manifest["classes"]) == 12 and set(manifest["shots"]) == set(SHOTS)
    return manifest["classes"]


def score(smoke):
    import torch
    from gate_ad.backbones import BackboneConfig, get_backbone
    from gate_ad.cli.run_one import FIXED_BORDER_PATCHES, FIXED_GRID_K, FIXED_GAT_HEADS, _set_backbone_env
    from gate_ad.eval import evaluator
    from gate_ad.eval.scoring import score_single_pass
    from gate_ad.graph.builder import build_grid_graph
    from gate_ad.models.autoencoder import PatchGraphAutoencoder
    from gate_ad.utils.io import read_image_rgb
    from gate_ad.utils.seed import set_all_seeds

    torch.set_num_threads(2)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    set_all_seeds(0, device)
    manifest = load_manifest()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    shots = (4,) if smoke else SHOTS
    classes = ("candle",) if smoke else tuple(manifest)
    score_dir = OUTPUT / "scores"
    score_dir.mkdir(exist_ok=True)
    if not smoke:
        assert json.loads((OUTPUT / "smoke.json").read_text())["status"] == "PASS"
        assert sha(Path(__file__)) == json.loads((OUTPUT / "smoke.json").read_text())["script_sha256"]
    weight = ROOT / "dinov3_vitb16_hf_reverse_candidate.pth"
    weight_sha = sha(weight)
    assert weight_sha == "c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998"
    backbone = None
    seals = {}
    start = time.perf_counter()
    for cls in classes:
        spec = manifest[cls]
        models = {}
        receipts = {}
        for k in shots:
            path = CKPT_DIR / f"{cls}_k{k}_s0.train.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            a = state["args"]
            cell = spec["seeds"]["0"][str(k)]
            expected = [str(DATA / "data" / name) for name in cell["references"]]
            assert sorted(state["train_paths"]) == sorted(expected)
            assert a["dataset"] == "visa" and a["object_name"] == cls and a["shots"] == k and a["seed"] == 0
            assert (a["model_name"], a["resolution"], a["backbone_last_n_layers"], a["backbone_layer_agg"], a["backbone_layer_ids"]) == ("dinov3_vitb16", 512, 8, "avg", "")
            assert Path(a["backbone_ckpt"]) == weight
            assert a["topk_ratio"] == .01 and a["image_score_pool"] == "topk_mean" and not a["test_time_masking"]
            if backbone is None:
                _set_backbone_env(a["backbone_last_n_layers"], a["backbone_layer_agg"], a["backbone_layer_ids"])
                os.environ["GATEAD_DINOV3_CKPT"] = str(weight)
                backbone = get_backbone(BackboneConfig(model_name=a["model_name"], device=device,
                                                      smaller_edge_size=a["resolution"], half_precision=False))
            hidden = [int(value) for value in a["gnn_hidden_dims"].split(",")] if a["gnn_hidden_dims"] else None
            model = PatchGraphAutoencoder(
                in_dim=state["in_dim"], gnn_layers=a["gnn_layers"], gnn_hidden_dims=hidden,
                gat_heads=FIXED_GAT_HEADS, gat_self_loops=a["gat_self_loops"], latent_dim=a["latent_dim"],
                use_pred_head=not a["no_pred_head"], use_target_proj=not a["no_target_proj"],
                use_mlp=not a["no_mlp"], use_residual=a["gnn_residual"], dropout=a["dropout"],
            )
            model.load_state_dict(state["model"], strict=True)
            models[k] = (model.to(device).eval(), a)
            receipts[k] = {"checkpoint_sha256": sha(path), "references": cell["references"]}
        calibration = spec["seeds"]["0"]["4"]["calibration"]
        assert len(calibration) == 20
        for k in shots:
            assert spec["seeds"]["0"][str(k)]["calibration"] == calibration
            assert not (set(calibration + spec["test"]) & set(receipts[k]["references"]))
        ids = calibration[:2] if smoke else calibration + spec["test"]
        assert len(ids) == len(set(ids))
        file = score_dir / f"{cls}.npz"
        existing = score_dir / f"{cls}.json"
        if not smoke and existing.exists():
            seal = json.loads(existing.read_text())
            assert seal["score_sha256"] == sha(file) and seal["checkpoints"] == {str(k): receipts[k] for k in shots}
            assert seal["manifest_sha256"] == MANIFEST_SHA and seal["script_sha256"] == sha(Path(__file__))
            seals[cls] = seal
            print("SKIP_SEALED", cls, flush=True)
            continue
        images = {k: [] for k in shots}
        maps = {k: [] for k in shots}
        elapsed = []
        parity = []
        for index, name in enumerate(ids):
            tick = time.perf_counter()
            rgb = read_image_rgb(str(DATA / "data" / name))
            assert rgb is not None, name
            wh = rgb.shape[:2]
            with torch.inference_mode():
                tensor, grid_shape = backbone.prepare_image(rgb)
                features = backbone.extract_features(tensor)
                graph, grid_shape = build_grid_graph(features, grid_shape, border_patches=0, grid_k=FIXED_GRID_K)
                for k, (model, a) in models.items():
                    err = score_single_pass(model, graph.x.to(device), graph.edge_index.to(device), a["a"])
                    grid = err.detach().cpu().numpy().reshape(grid_shape).astype(np.float32)
                    assert np.isfinite(grid).all()
                    image_score = evaluator._pool_image_score(
                        evaluator._crop_border(grid, FIXED_BORDER_PATCHES),
                        method=a["image_score_pool"], topk_ratio=a["topk_ratio"],
                    )
                    raw_map = evaluator._resize_and_smooth(grid, wh, sigma=4.)
                    common_map = evaluator._resize_bilinear(raw_map, (448, 448))
                    assert np.isfinite(common_map).all() and np.isfinite(image_score)
                    images[k].append(image_score)
                    maps[k].append(common_map)
                    if smoke:
                        # Capture outputs where the unmodified author loop passes them to its metrics.
                        author_image_metric = evaluator.image_metrics
                        author_pixel_metric = evaluator.pixel_metrics
                        captured = {}
                        def capture_pixels(pixel_scores, *_args, **_kwargs):
                            captured["map"] = np.asarray(pixel_scores).copy().reshape(wh)
                            return {}
                        evaluator.image_metrics = lambda *_args: {}
                        evaluator.pixel_metrics = capture_pixels
                        try:
                            cfg = evaluator.EvalConfig(device=device, topk_ratio=a["topk_ratio"],
                                                       border_patches=FIXED_BORDER_PATCHES,
                                                       image_score_pool=a["image_score_pool"], a=a["a"],
                                                       return_image_scores=True)
                            record = (graph, np.zeros(wh, dtype=np.uint8), False, grid_shape, wh, name)
                            ref = evaluator.evaluate_streaming(model, [record], wh[0] * wh[1], cfg)
                        finally:
                            evaluator.image_metrics = author_image_metric
                            evaluator.pixel_metrics = author_pixel_metric
                        image_delta = abs(ref["__image_scores__"][0]["image_score"] - image_score)
                        map_delta = float(np.max(abs(captured["map"] - raw_map)))
                        assert max(image_delta, map_delta) < 1e-6
                        parity.append({"image": name, "score_max_abs": image_delta, "native_map_max_abs": map_delta})
            elapsed.append(time.perf_counter() - tick)
            if index % 40 == 0:
                print("SCORE_PROGRESS", cls, index + 1, len(ids), flush=True)
        if smoke:
            write_json(OUTPUT / "smoke.json", {"status": "PASS", "device": device, "checks": parity,
                                               "script_sha256": sha(Path(__file__)), "seconds": time.perf_counter() - start})
        else:
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp, ids=np.array(ids), shots=np.array(shots), scores=np.stack([images[k] for k in shots]),
                     maps=np.stack([maps[k] for k in shots]), joint_seconds=np.array(elapsed))
            tmp.replace(file)
            seals[cls] = {"score_sha256": sha(file), "checkpoints": receipts, "manifest_sha256": MANIFEST_SHA,
                          "script_sha256": sha(Path(__file__)), "queries": len(ids)}
            write_json(existing, seals[cls])
        print("SCORE_CLASS_COMPLETE", cls, flush=True)
    if not smoke:
        write_json(OUTPUT / "scores_sealed.json", {"status": "SCORES_SEALED", "manifest_sha256": MANIFEST_SHA,
                   "backbone_sha256": weight_sha, "shots": shots, "seed": 0, "device": device,
                   "seconds": time.perf_counter() - start, "classes": seals})


def evaluate():
    from PIL import Image
    from sklearn.metrics import average_precision_score, roc_auc_score

    manifest = load_manifest()
    score_dir = OUTPUT / "scores"
    seal = json.loads((OUTPUT / "scores_sealed.json").read_text())
    assert seal["status"] == "SCORES_SEALED" and set(seal["classes"]) == set(manifest)
    assert sha(FULL) == FULL_SHA
    rows = {r["image"]: r for r in json.loads(FULL.read_text())["samples"]}
    src = DATA / "course_runtime/crop6_evaluate.py"
    spec = importlib.util.spec_from_file_location("course_pixel_eval", src)
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    cell_dir = OUTPUT / "metrics"
    cell_dir.mkdir(exist_ok=True)
    cells = []
    for cls, c in manifest.items():
        labels = np.array([bool(rows[im]["label"]) for im in c["test"]])
        masks = []
        for im in c["test"]:
            row = rows[im]
            gt = np.zeros((448, 448), dtype=bool)
            if row["label"]:
                path = DATA / "data" / row["mask"]
                assert sha(path) == row["mask_audit"]["sha256"]
                with Image.open(path) as image:
                    gt = np.asarray(image.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
            _, n, _, weights = ev.components(gt)
            masks.append((gt, n, weights))
        path = score_dir / f"{cls}.npz"
        receipt = seal["classes"][cls]
        assert sha(path) == receipt["score_sha256"]
        with np.load(path, allow_pickle=False) as z:
            assert z["shots"].tolist() == list(SHOTS)
            assert z["ids"].tolist() == c["seeds"]["0"]["4"]["calibration"] + c["test"]
            all_maps, all_scores = z["maps"], z["scores"]
        for i, k in enumerate(SHOTS):
            dest = cell_dir / f"{cls}_k{k}_s0.json"
            if dest.exists():
                record = json.loads(dest.read_text())
                assert record["score_sha256"] == receipt["score_sha256"] and record["evaluator_sha256"] == sha(Path(__file__))
            else:
                maps, scores = all_maps[i][20:], all_scores[i]
                assert len(maps) == len(labels) and np.isfinite(maps).all() and np.isfinite(scores).all()
                scores_cal, scores_test = scores[:20], scores[20:]
                threshold = float(np.quantile(scores_cal, .95, method="linear"))
                pred = scores_test > threshold
                lo, hi = float(maps.min()), float(maps.max())
                assert lo < hi
                bound = hi + max((hi - lo) * 1e-6, 1e-12)
                histograms = [ev.PixelHistogram(lo, bound, bins) for bins in (65536, 131072)]
                for amap, (gt, n, weights) in zip(maps, masks):
                    for hist in histograms:
                        hist.add(amap, gt, weights, n)
                low, high = [hist.result() for hist in histograms]
                delta = max(abs(low[j] - high[j]) for j in ("pixel_auroc", "pixel_ap", "aupro_030"))
                record = {"class": cls, "k": k, "seed": 0, "image_auroc": float(roc_auc_score(labels, scores_test)),
                          "image_ap": float(average_precision_score(labels, scores_test)), "threshold": threshold,
                          "recall": float(pred[labels].mean()), "fpr": float(pred[~labels].mean()),
                          "pixel_auroc": low["pixel_auroc"], "pixel_ap": low["pixel_ap"], "aupro_030": low["aupro_030"],
                          "bin_max_delta": delta, "bin_review_required": bool(delta > .001),
                          "score_sha256": receipt["score_sha256"], "evaluator_sha256": sha(Path(__file__))}
                write_json(dest, record)
            cells.append(record)
        print("METRIC_CLASS_COMPLETE", cls, flush=True)
    result = {}
    groups = {"visa12": set(manifest), "course6": {"candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"}}
    for group, names in groups.items():
        result[group] = {}
        for k in SHOTS:
            selected = [r for r in cells if r["k"] == k and r["class"] in names]
            assert len(selected) == len(names)
            result[group][k] = {j: float(np.mean([r[j] for r in selected]))
                                for j in ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro_030", "recall", "fpr")}
    write_json(OUTPUT / "results.json", {"status": "COMPLETE_SELF_CHECKED", "seed": 0, "manifest_sha256": MANIFEST_SHA,
                "full_manifest_sha256": FULL_SHA, "scores_seal_sha256": sha(OUTPUT / "scores_sealed.json"),
                "pixel_evaluator_sha256": sha(src), "pixel_bins": [65536, 131072],
                "summary": result, "bin_max_delta": max(r["bin_max_delta"] for r in cells),
                "bin_review_count": sum(r["bin_review_required"] for r in cells), "cells": cells})
    print("GATE_METRICS_COMPLETE", json.dumps(result["visa12"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "score", "evaluate"))
    options = parser.parse_args()
    if options.stage == "evaluate":
        evaluate()
    else:
        score(options.stage == "smoke")
