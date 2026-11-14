"""Extend the frozen crop6-v1 clean scorer to the additional VisA classes."""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.update(XFORMERS_DISABLED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                  OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")
import numpy as np

SEEDS = (17, 29, 43)
ARMS = ("W_same_readout", "HiFusion", "LoFusion")
MANIFEST_SHA = "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
ARCHIVE_SHA = "44052e584d86d32adafb3e69e1397d955f76eb05f6ae005623bf53696e414529"
FROZEN_SHA = {
    "run.py": "dc1753ceffceaf56ff62ca23d64bde5b695343af07aaa7ead8da171c7777c4c3",
    "geometry.py": "424aaf1250198e1cdac8374798fbc46240cba6ff2a64dc1b7a7722407c1a498f",
    "pilot_core.py": "c3c3e5561da845d2847fb21a5b4371bd636cf2dff69ecdbaafada84dabb706d5",
    "evaluate.py": "0864df34b31c259c19958e30e4916efe695914838078b796a19a2cc356f01234",
}


def load_protocol(root, manifest, archive):
    sys.path.insert(0, str(root))
    import pilot_core as core

    for name, digest in FROZEN_SHA.items():
        assert core.sha(root / name) == digest, name
    assert core.sha(manifest) == MANIFEST_SHA
    assert core.sha(archive) == ARCHIVE_SHA
    full, old = core.read(manifest), core.read(archive)
    specs = {}
    for category, data in full["classes"].items():
        fit, threshold = (full["p3_normal_split"][category][key] for key in
                          ("normal_fit", "normal_threshold"))
        refs = {str(seed): data["references"][str(seed)]["4"] for seed in SEEDS}
        assert len(fit) == len(threshold) == 50
        assert set(fit + threshold) == set(data["calibration"])
        assert all(len(v) == len(set(v)) == 4 for v in refs.values())
        union_refs = {image for images in refs.values() for image in images}
        ids = fit + threshold + data["test"]
        assert len(set(ids)) == len(ids) and not (set(ids) & union_refs)
        spec = dict(normal_fit=fit, normal_threshold=threshold, test=data["test"], references=refs)
        if category in old["classes"]:
            assert spec == old["classes"][category], category
        specs[category] = spec
    return core, full, old, specs


def model_setup(core, project):
    import cv2
    import torch

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(20261023)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(0.20)
    weights = project / "weights/dinov2_vits14_pretrain.pth"
    assert core.sha(weights) == core.WEIGHT_SHA
    dino = project / "third_party/dinov2"
    sys.path.insert(0, str(dino))
    sys.path.insert(0, str(project / "third_party/AnomalyDINO"))
    from dinov2.hub.backbones import dinov2_vits14
    model = dinov2_vits14(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.eval().requires_grad_(False).cuda()
    return model, {
        "torch": str(torch.__version__), "numpy": np.__version__, "opencv": cv2.__version__,
        "weights": core.WEIGHT_SHA, "resources": core.resource(),
        "dino_sources": {str(path.relative_to(dino)): core.sha(path)
                         for path in sorted((dino / "dinov2").rglob("*.py"))},
    }


def encode_query(model, frozen, root, image, backbone):
    whole, high, low, dimensions = frozen.load_views(root, image, "clean")
    raw, whole_features = frozen.whole_features(model, [whole])
    crop_features = frozen.core.encode(model, high + low)
    keep = frozen.foreground_mask(raw[0], backbone)
    return whole_features, crop_features[:4], crop_features[4:], dimensions, keep


def check_parity(model, frozen, root, backbone, specs, parity):
    if parity is None:
        raise ValueError("Normal-only cross-host parity fixture is required")
    with np.load(parity) as fixture:
        category = str(fixture["category"])
        banks, meta = frozen.make_banks(model, specs[category])
        differences = []
        for i, image in enumerate(fixture["images"].tolist()):
            query = encode_query(model, frozen, root, image, backbone)
            assert np.array_equal(query[-1], fixture["keep"][i]), image
            for j, seed in enumerate(SEEDS):
                maps, _, _ = frozen.maps_from_query(query, banks[seed])
                error = np.max(np.abs(maps - fixture["maps"][i, j]), axis=(1, 2))
                assert max(error) < 2e-5, (image, seed, error)
                differences.append(error.tolist())
        return dict(category=category, queries=len(fixture["images"]),
                    max_abs_w_h_l=np.max(differences, axis=0).tolist(),
                    forward_views=meta["new_forward_images"] + 9 * len(fixture["images"]))


def calibrate(core, maps, images):
    scales = {branch: core.fit([core.top(maps[i, j]) for i in range(50)])
              for j, branch in enumerate(("W", "H", "L"))}
    scalars = {arm: np.empty((len(images), 2), dtype=np.float64) for arm in ARMS}
    for i, raw in enumerate(maps):
        for arm, anomaly_map in core.arm_maps(raw, scales).items():
            if arm in scalars:
                scalars[arm][i] = core.top(anomaly_map), anomaly_map.max()
    params, scores = {}, {}
    for arm, (top, maxima) in ((arm, values.T) for arm, values in scalars.items()):
        p_top, p_max = core.fit(top[:50]), core.fit(maxima[:50])
        s = np.maximum(core.z(top, p_top), core.z(maxima, p_max))
        params[arm] = dict(top=p_top, max=p_max, threshold=float(np.sort(s[50:100])[48]),
                           pixel_threshold=float(np.sort(maxima[50:100])[48]))
        scores[arm] = s.tolist()
    return dict(scales=scales, arms=params), scores


def main(args):
    core, full, archive, specs = load_protocol(args.frozen, args.manifest, args.archive)
    import run as frozen

    root = args.output.resolve()
    assert root.is_dir() and not (root / "run_receipt.json").exists()
    added = [c for c in specs if c not in archive["classes"]]
    assert len(added) == 6 and sum(len(specs[c]["test"]) for c in added) == 1202
    frozen.ROOT = root
    (root / "assets").mkdir(exist_ok=True)
    link = root / "assets/rgb"
    if not link.exists():
        link.symlink_to(args.rgb.resolve(), target_is_directory=True)
    assert link.resolve() == args.rgb.resolve()
    filehashes = {s["image"]: s["image_audit"]["sha256"] for s in full["samples"]}
    test_views = 0
    for category in added:
        spec = specs[category]
        refs = {image for row in spec["references"].values() for image in row}
        inputs = spec["normal_fit"] + spec["normal_threshold"] + spec["test"]
        test_views += 9 * len(inputs) + 72 * len(refs)
        for image in set(inputs) | refs:
            assert core.sha(link / image) == filehashes[image], image
    needed = sum((100 + len(specs[c]["test"])) * 3 * 3 * 448**2 * 4 for c in added)
    existing_bytes = sum(p.stat().st_size for p in root.glob("*/raw_s*.npy"))
    assert shutil.disk_usage(root).free >= max(0, needed - existing_bytes) + 2 * 1024**3
    print(f"INPUTS_VERIFIED planned_added_forward_views={test_views}", flush=True)

    start = time.monotonic()
    model, model_info = model_setup(core, args.project)
    backbone = args.project / "third_party/AnomalyDINO/src/backbones.py"
    parity = check_parity(model, frozen, root, backbone, specs, args.parity)
    print(f"PARITY_PASS {parity}", flush=True)
    core.save(root / "execution.json", dict(model=model_info, parity=parity,
              parity_fixture_sha256=core.sha(args.parity), forward_views_planned=test_views,
              runner_sha256=core.sha(Path(__file__)), manifest_sha256=MANIFEST_SHA,
              archive_manifest_sha256=ARCHIVE_SHA, frozen_sources=FROZEN_SHA, training_updates=0))

    sealed = {}
    for category in added:
        group = root / category
        group.mkdir(exist_ok=True)
        receipt = group / "receipt.json"
        if receipt.exists():
            assert all(core.sha(group / n) == sha for n, sha in core.read(receipt)["files"].items())
            sealed[category] = core.sha(receipt)
            print(f"REUSED_SEALED {category}", flush=True)
            continue
        spec = specs[category]
        images = spec["normal_fit"] + spec["normal_threshold"] + spec["test"]
        banks, bank_info = frozen.make_banks(model, spec)
        maps = {seed: np.lib.format.open_memmap(group / f"raw_s{seed}.npy", mode="w+",
                                               dtype=np.float32, shape=(len(images), 3, 448, 448))
                for seed in SEEDS}
        print(f"SCORE_START {category} {len(images)}", flush=True)
        for i, image in enumerate(images):
            query = encode_query(model, frozen, root, image, backbone)
            for seed in SEEDS:
                maps[seed][i], _, _ = frozen.maps_from_query(query, banks[seed])
            if (i + 1) % 25 == 0 or i + 1 == len(images):
                print(f"SCORE_PROGRESS {category} {i + 1}/{len(images)} "
                      f"elapsed={time.monotonic() - start:.1f}s", flush=True)
        del banks
        class_scores = {}
        for seed, mmap in maps.items():
            mmap.flush()
            parameters, scores = calibrate(core, mmap, images)
            class_scores[str(seed)] = dict(parameters=parameters, scores=scores)
        core.save(group / "scores.json", dict(images=images, seeds=class_scores))
        names = ["scores.json", *(f"raw_s{seed}.npy" for seed in SEEDS)]
        core.save(receipt, dict(category=category, bank_info=bank_info,
                               files={name: core.sha(group / name) for name in names}))
        sealed[category] = core.sha(receipt)
        print(f"SCORE_SEALED {category}", flush=True)
    import torch
    core.save(root / "run_receipt.json", dict(status="SCORES_SEALED",
              groups=sealed, execution_sha256=core.sha(root / "execution.json"),
              wall_seconds=time.monotonic() - start, peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    print("RUN_SEALED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "manifest", "archive", "project", "rgb", "output", "parity"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
