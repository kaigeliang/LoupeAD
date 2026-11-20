import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image


VISA_SHA = "b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c"
VISA_FULL_SHA = "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
MVTEC_SHA = "4387fd2a526b34063cc6944af1c93487aefc76948669bfb28b0e4f3c05fdd6eb"
EVAL_SHA = "0864df34b31c259c19958e30e4916efe695914838078b796a19a2cc356f01234"
KLI = Path.home() / "projects/related_baselines_setup_20261117"
ORI = Path.home() / "runs/visa12_shot_comparison_20261116"
TAI = Path("/mnt/data/kaigeliang")
BINS = (65536, 131072)
UPPER = 2.0001
SEEDS = (0, 1, 2)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def key(name):
    return hashlib.sha256(name.encode()).hexdigest()[:20] + ".npz"


def load_module(name, path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def setup(mode):
    if mode == "visa840":
        course = TAI / "hiad_course_20261117/course_runtime"
        geometry = TAI / "p3_native_crop6_v1_20261023/pilot_core.py"
        manifest, gt = course / "course_manifest.json", course / "full_manifest.json"
        source = TAI / "hifusion_compute_match_20261118/production"
        rgb = course.parent / "data"
        evpath = course / "crop6_evaluate.py"
    elif mode == "mvtec":
        course = KLI / "mvtec_course_20261118"
        geometry = ORI / "source/pilot_core.py"
        manifest, gt = course / "manifest.json", course / "ground_truth.json"
        source, rgb = course / "hifusion_native_grids", course / "core_input/assets/rgb"
        evpath = KLI / "crop6_evaluate.py"
    else:
        course = KLI / "course_runtime"
        geometry = ORI / "source/pilot_core.py"
        manifest, gt = course / "course_manifest.json", ORI / "inputs/full_manifest.json"
        source, rgb = course / "hifusion_native_grids", ORI / "source/assets/rgb"
        evpath = KLI / "crop6_evaluate.py"
    hashes = {"manifest": sha(manifest), "ground_truth": sha(gt), "geometry": sha(geometry),
              "evaluator": sha(evpath), "source_seal": sha(source / "complete.json")}
    assert hashes["evaluator"] == EVAL_SHA
    seal = read(source / "complete.json")
    assert hashes["manifest"] == seal["manifest_sha256"]
    if mode == "mvtec":
        assert hashes["manifest"] == MVTEC_SHA
        assert hashes["ground_truth"] == read(course / "frozen_receipt.json")["ground_truth_sha256"]
        rows = read(gt)
    else:
        assert hashes["manifest"] == VISA_SHA and hashes["ground_truth"] == VISA_FULL_SHA
        rows = {x["image"]: x for x in read(gt)["samples"]}
    assert seal["status"] == ("SCORES_SEALED" if mode == "visa840" else "SCORES_COMPLETE")
    if mode == "visa840":
        sel = source.parent / "selection.json"
        assert seal["selection_sha256"] == sha(sel) and read(sel)["selected"] == 840
    import cv2
    cv2.setNumThreads(1)
    return (read(manifest), rows, source, rgb, load_module("pilot_core", geometry),
            load_module("course_metrics", evpath), hashes)


def mask(rgb, row):
    if not row["label"]:
        return np.zeros((448, 448), dtype=bool)
    p = rgb / row["mask"]
    expected = row.get("mask_sha256") or row["mask_audit"]["sha256"]
    assert sha(p) == expected
    with Image.open(p) as f:
        return np.asarray(f.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0


def frozen_sources():
    d = Path(__file__).resolve().parent
    return {x: sha(d / x) for x in ("PROTOCOL.md", "common.py")}
