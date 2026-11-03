"""Frozen offline CPU extraction for defect-composition necessity screening."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import time
import traceback

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "4"
import numpy as np
from PIL import Image, __version__ as pillow_version

if __package__:
    from .defect_composition_core import OfflineDINOv2, additive_null, choose_a_box, choose_b_box, cosine_1nn, fixed_anchor_cosine, make_patch_edit
else:
    from defect_composition_core import OfflineDINOv2, additive_null, choose_a_box, choose_b_box, cosine_1nn, fixed_anchor_cosine, make_patch_edit

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/outputs/defect_composition_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def region_weights(mask):
    return mask.astype(np.float64).reshape(32, 14, 32, 14).mean(axis=(1, 3)).reshape(-1)


def aggregate(scores, weights):
    return float(np.dot(scores.astype(np.float64), weights) / weights.sum())


def hit(scores, weights, tau):
    return bool(np.any(scores[weights > 0] > tau))


def load_sample(tar, sample, mask=False):
    name = sample["mask"] if mask else sample["image"]
    expected = sample["mask_sha256"] if mask else sample["image_sha256"]
    raw = tar.extractfile(name).read()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Input hash mismatch: {name}")
    with Image.open(io.BytesIO(raw)) as im:
        if mask:
            return np.asarray(im.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
        return np.asarray(im.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC), dtype=np.float32) / np.float32(255.)


def box_mask(box):
    mask = np.zeros((448, 448), dtype=bool)
    mask[box[0]:box[2], box[1]:box[3]] = True
    return mask


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--asset-root", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, default=OUT / "protocol.json")
    ap.add_argument("--input-manifest", type=Path, default=OUT / "input_manifest.json")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    args = ap.parse_args()
    p = json.loads(args.protocol.read_text())
    manifest = json.loads(args.input_manifest.read_text())
    args.run_dir.mkdir(parents=True, exist_ok=False)
    args.cache_dir.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    weights_path = args.asset_root / "weights/dinov2_vits14_pretrain.pth"
    source = args.asset_root / "third_party/dinov2"
    source_paths = [args.protocol, args.input_manifest, Path(__file__), Path(__file__).with_name("defect_composition_core.py"), Path(__file__).with_name("evaluate_defect_composition.py")]
    receipt = {"status": "RUNNING", "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
               "protocol_sha256": sha(args.protocol), "input_manifest_sha256": sha(args.input_manifest),
               "source_hashes": {str(f.relative_to(ROOT)): sha(f) for f in source_paths},
               "source_validation_passed": False, "pixel_integrity_passed": False,
               "python": platform.python_version(), "numpy": np.__version__, "pillow": pillow_version,
               "device": "cpu", "training_updates": 0, "forwards": 0, "cache_files": [], "invalid_native": [],
               "cache_dir": str(args.cache_dir.resolve()), "thresholds": {}, "geometries": [], "failure": None}
    save(args.run_dir / "receipt.json", receipt)
    synthetic, native = [], []
    try:
        if sha(weights_path) != p["model"]["weights_sha256"]:
            raise ValueError("Unexpected checkpoint hash")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=source, text=True)
        if revision != p["model"]["source_commit"] or dirty:
            raise ValueError("Unexpected or modified DINO source checkout")
        receipt.update({"weights_sha256": sha(weights_path), "dinov2_source_commit": revision, "source_validation_passed": True})
        import torch
        torch.set_num_threads(p["budget"]["cpu_threads"])
        model = OfflineDINOv2(source, weights_path, device="cpu")
        receipt["torch"] = torch.__version__

        def encode(image):
            if receipt["forwards"] >= p["budget"]["main_forward_max"] or time.monotonic()-start > p["budget"]["main_wall_seconds"]:
                raise TimeoutError("Frozen main forward/wall budget exhausted")
            result = model.extract(image)
            receipt["forwards"] += 1
            return result

        def cache(name, **arrays):
            path = args.cache_dir / (name + ".npz")
            np.savez(path, **arrays)
            receipt["cache_files"].append({"name": path.name, "sha256": sha(path), "bytes": path.stat().st_size})
            if sum(f["bytes"] for f in receipt["cache_files"]) > p["budget"]["feature_cache_bytes_max"]:
                raise RuntimeError("Feature-cache budget exceeded")

        pixel_ok = True
        with tarfile.open(args.archive, "r:") as tar:
            for ci, category in enumerate(p["classes"]):
                group = [s for s in manifest["samples"] if s["class_name"] == category]
                roles = {role: [s for s in group if s["role"] == role] for role in ("reference", "normal_calibration", "synthetic_background", "native_anomaly")}
                references = [load_sample(tar, s) for s in roles["reference"]]
                bank = np.concatenate([encode(im) for im in references], axis=0)
                donor = references[0]
                cache(category + "_bank", bank=bank)
                cal_scores = []
                for j, sample in enumerate(roles["normal_calibration"]):
                    f = encode(load_sample(tar, sample))
                    score, _ = cosine_1nn(f, bank)
                    cal_scores.append(score)
                    cache(f"{category}_cal_{j}", features=f, scores=score)
                tau = float(np.quantile(np.concatenate(cal_scores), .995, method="linear"))
                receipt["thresholds"][category] = tau
                for j, sample in enumerate(roles["synthetic_background"]):
                    x = load_sample(tar, sample)
                    a_box = choose_a_box(x)
                    b_box = choose_b_box(x, a_box, gap=56)
                    if b_box is None:
                        raise ValueError("No synthetic B location despite fixed separated candidates")
                    a_mask, b_mask = box_mask(a_box), box_mask(b_box)
                    wa, wb = region_weights(a_mask), region_weights(b_mask)
                    xa, a_energy = make_patch_edit(x, a_box, "color", amplitude=[.20, -.15, .15])
                    f0, fa = encode(x), encode(xa)
                    s0, _ = cosine_1nn(f0, bank)
                    sa, anchors = cosine_1nn(fa, bank)
                    fixed_a = fixed_anchor_cosine(fa, bank, anchors)
                    fixed_0 = fixed_anchor_cosine(f0, bank, anchors)
                    values = {"f0": f0, "fa": fa, "weights_a": wa, "weights_b": wb, "s0": s0, "sa": sa, "anchors": anchors}
                    seed = 20261029 + ci*4 + j
                    for kind in p["interventions"]["kinds"]:
                        xb, energy = make_patch_edit(x, b_box, kind, amplitude=.20, donor=donor, seed=seed)
                        xab, _ = make_patch_edit(xa, b_box, kind, amplitude=.20, donor=donor, seed=seed)
                        intact = bool(np.array_equal(xa[a_mask], xab[a_mask]) and np.array_equal(x[b_mask], xa[b_mask]) and np.array_equal(xb[b_mask], xab[b_mask]))
                        pixel_ok &= intact
                        if not intact:
                            raise ValueError("Synthetic intervention contaminated protected pixels")
                        fb, fab = encode(xb), encode(xab)
                        sb, _ = cosine_1nn(fb, bank)
                        sab, _ = cosine_1nn(fab, bank)
                        fadd = additive_null(f0, fa, fb)
                        sadd, _ = cosine_1nn(fadd, bank)
                        fixed_ab = fixed_anchor_cosine(fab, bank, anchors)
                        fixed_add = fixed_anchor_cosine(fadd, bank, anchors)
                        fixed_b = fixed_anchor_cosine(fb, bank, anchors)
                        d0, db = (fa-f0).astype(np.float64), (fab-fb).astype(np.float64)
                        norm = float(np.sum(wa[:, None]*d0*d0))
                        proj = float(np.sum(wa[:, None]*db*d0) / max(norm, 1e-15))
                        v0, va, vb, vab, vadd = [aggregate(v, wa) for v in (s0, sa, sb, sab, sadd)]
                        synthetic.append({"image": sample["image"], "class_name": category, "kind": kind,
                                          "base_a_score": v0, "a_score": va, "b_a_score": vb, "ab_a_score": vab, "additive_a_score": vadd,
                                          "a_increment": va-v0, "interaction": vab-vb-va+v0,
                                          "actual_drop": (va-vab)/max(va, 1e-15), "encoder_gap": (vadd-vab)/max(va, 1e-15),
                                          "feature_projection": proj, "fixed_a_score": aggregate(fixed_a, wa),
                                          "fixed_base_a_score": aggregate(fixed_0, wa), "fixed_b_a_score": aggregate(fixed_b, wa),
                                          "fixed_interaction": aggregate(fixed_ab-fixed_b-fixed_a+fixed_0, wa),
                                          "fixed_ab_a_score": aggregate(fixed_ab, wa), "fixed_additive_a_score": aggregate(fixed_add, wa),
                                          "baseline_hit": hit(sa, wa, tau), "modified_hit": hit(sab, wa, tau),
                                          "b_score": aggregate(sb, wb), "tau": tau, "energy": energy, "pixel_integrity": intact})
                        values.update({"fb_"+kind: fb, "fab_"+kind: fab, "sb_"+kind: sb, "sab_"+kind: sab, "sadd_"+kind: sadd})
                    receipt["geometries"].append({"role": "synthetic_background", "image": sample["image"], "a_box": a_box, "b_box": b_box, "a_energy": a_energy, "protected_sha256": hashlib.sha256(xa[a_mask].tobytes()).hexdigest()})
                    cache(f"{category}_synthetic_{j}", **values)
                for j, sample in enumerate(roles["native_anomaly"]):
                    x, mask = load_sample(tar, sample), load_sample(tar, sample, mask=True)
                    if not mask.any():
                        receipt["invalid_native"].append({"image": sample["image"], "reason": "empty_native_GT"})
                        continue
                    b_box = choose_b_box(x, None, gt_mask=mask, gap=56)
                    if b_box is None:
                        receipt["invalid_native"].append({"image": sample["image"], "reason": "no_B_outside_GT_guard"})
                        continue
                    wa, wb = region_weights(mask), region_weights(box_mask(b_box))
                    fa = encode(x)
                    sa, anchors = cosine_1nn(fa, bank)
                    va = aggregate(sa, wa)
                    values = {"fa": fa, "sa": sa, "weights_a": wa, "weights_b": wb, "anchors": anchors}
                    for kind in p["interventions"]["kinds"]:
                        modified, energy = make_patch_edit(x, b_box, kind, amplitude=.20, donor=donor, seed=20261129+ci*4+j)
                        intact = bool(np.array_equal(x[mask], modified[mask]))
                        pixel_ok &= intact
                        if not intact:
                            raise ValueError("Native defect pixels changed")
                        f = encode(modified)
                        score, _ = cosine_1nn(f, bank)
                        fixed = fixed_anchor_cosine(f, bank, anchors)
                        v = aggregate(score, wa)
                        native.append({"image": sample["image"], "class_name": category, "kind": kind,
                                       "baseline_a_score": va, "modified_a_score": v, "drop_ratio": (va-v)/max(va, 1e-15),
                                       "baseline_hit": hit(sa, wa, tau), "modified_hit": hit(score, wa, tau),
                                       "b_score": aggregate(score, wb), "tau": tau, "energy": energy,
                                       "pixel_integrity": intact, "fixed_modified_a_score": aggregate(fixed, wa)})
                        values.update({"f_"+kind: f, "s_"+kind: score})
                    receipt["geometries"].append({"role": "native_anomaly", "image": sample["image"], "b_box": b_box, "gt_positive_pixels": int(mask.sum()), "protected_sha256": hashlib.sha256(x[mask].tobytes()).hexdigest()})
                    cache(f"{category}_native_{j}", **values)
                save(args.run_dir / "receipt.json", receipt)
                print(json.dumps({"class": category, "forwards": receipt["forwards"], "elapsed_seconds": time.monotonic()-start, "native_invalid": len(receipt["invalid_native"])}), flush=True)
        if time.monotonic()-start > p["budget"]["main_wall_seconds"]:
            raise TimeoutError("Frozen main wall budget exceeded after readout/cache")
        receipt["pixel_integrity_passed"] = pixel_ok
        receipt["status"] = "COMPLETE"
    except Exception as exc:
        receipt.update({"status": "INVALID", "failure": repr(exc), "traceback": traceback.format_exc()})
    write_rows(args.run_dir / "synthetic.csv", synthetic)
    write_rows(args.run_dir / "native.csv", native)
    receipt.update({"elapsed_seconds": time.monotonic()-start,
                    "result_hashes": {name: sha(args.run_dir/name) for name in ("synthetic.csv", "native.csv")},
                    "synthetic_rows": len(synthetic), "native_rows": len(native),
                    "feature_cache_bytes": sum(f["bytes"] for f in receipt["cache_files"])})
    save(args.run_dir / "receipt.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "forwards", "elapsed_seconds", "synthetic_rows", "native_rows", "failure")}), flush=True)
    if receipt["status"] != "COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
