"""End-to-end benchmark evaluation for LoupeAD (mode=direct) and routed ablations on VisA / MVTec AD.

Evaluates standard folder-layout datasets across configurable K-shot budgets
and deterministic random reference draws (reserving the first 20 sorted normal
training images for q95 alarm-threshold calibration, matching the paper protocol).

Expected directory layouts:
  MVTec AD:
    <data-root>/<category>/train/good/*.png
    <data-root>/<category>/test/good/*.png
    <data-root>/<category>/test/<defect_type>/*.png
    <data-root>/<category>/ground_truth/<defect_type>/*_mask.png  (optional, for pixel metrics)

  VisA (1cls split):
    <data-root>/<category>/train/good/*
    <data-root>/<category>/test/good/*
    <data-root>/<category>/test/bad/*
    <data-root>/<category>/ground_truth/bad/*                     (optional, for pixel metrics)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hicrop_route import (
    DINOv3Backbone,
    LoupeADDetector,
    compute_image_metrics,
    compute_pixel_metrics,
    route_scale_semantic,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _deterministic_seed(base_seed: int, category: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{category}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def load_category_split(
    data_root: Path,
    category: str,
    n_cal: int = 20,
) -> tuple[list[Path], list[Path], list[Path], np.ndarray, list[Path | None]]:
    """Return (cal_normals, ref_pool, test_images, y_test, gt_masks)."""
    cat_dir = data_root / category
    train_normals = _list_images(cat_dir / "train" / "good")
    if len(train_normals) <= n_cal:
        raise ValueError(
            f"Category {category} has only {len(train_normals)} train normals (need > {n_cal})"
        )
    cal_normals = train_normals[:n_cal]
    ref_pool = train_normals[n_cal:]

    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"
    test_images: list[Path] = []
    labels: list[bool] = []
    masks: list[Path | None] = []

    for sub in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        is_anom = sub.name != "good"
        for img_path in _list_images(sub):
            test_images.append(img_path)
            labels.append(is_anom)
            if not is_anom:
                masks.append(None)
            else:
                cand1 = gt_dir / sub.name / f"{img_path.stem}_mask.png"
                cand2 = gt_dir / sub.name / f"{img_path.stem}.png"
                masks.append(cand1 if cand1.exists() else (cand2 if cand2.exists() else None))

    return cal_normals, ref_pool, test_images, np.array(labels, dtype=bool), masks


def load_binary_mask(mask_path: Path | None, size: int = 448) -> np.ndarray:
    if mask_path is None:
        return np.zeros((size, size), dtype=bool)
    with Image.open(mask_path) as m:
        arr = np.asarray(m.convert("L"), dtype=np.uint8)
    resized = cv2.resize(arr, (size, size), interpolation=cv2.INTER_NEAREST)
    return resized > 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True, help="Root directory containing category folders")
    ap.add_argument("--categories", nargs="+", default=None, help="Subset of categories (default: all subdirectories)")
    ap.add_argument("--mode", choices=["direct", "hicrop_route"], default="direct", help="direct = LoupeAD 32K single-pass (default)")
    ap.add_argument("--no-rgb-guide", action="store_true", help="Use Bilinear+sigma=4 instead of RGB-guided 448x448 localization")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-cal", type=int, default=20, help="Reserved normal images for q95 calibration")
    ap.add_argument("--eval-pixel", "--eval-pixel-ap", dest="eval_pixel", action="store_true", help="Also compute 448x448 Pixel AUROC & Pixel AP")
    ap.add_argument("--output-csv", type=Path, required=True)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dinov3-repo", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--timm-name", type=str, default="vit_base_patch16_dinov3.lvd1689m")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cats = args.categories or sorted(
        p.name for p in args.data_root.iterdir() if p.is_dir() and (p / "train" / "good").is_dir()
    )
    if not cats:
        raise SystemExit(f"No valid category directories found under {args.data_root}")

    encoder = DINOv3Backbone(
        device=args.device,
        repo_dir=args.dinov3_repo,
        weights_path=args.weights,
        timm_name=args.timm_name,
    )

    if args.mode == "direct":
        arm_specs = {"direct": (0.0, 0.0, 0.0, False)}
    else:
        arm_specs = {
            "direct": (0.0, 0.0, 0.0, False),
            "fixed_0.25": (0.25, 0.0, 0.0, True),
            "conc_zoom": (0.50, 0.0, 0.0, False),
            "hicrop_route_l015": (0.50, 0.15, 0.0, False),
            "hicrop_route": (0.50, 0.25, 0.0, False),
            "hicrop_route_hinge": (0.50, 0.25, 0.30, False),
        }

    rows: list[dict[str, object]] = []
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    for cat in cats:
        t0 = time.monotonic()
        cal_normals, ref_pool, test_images, y_test, gt_masks = load_category_split(
            args.data_root, cat, n_cal=args.n_cal
        )
        if args.eval_pixel:
            missing = [image for image, bad, mask in zip(test_images, y_test, gt_masks, strict=True) if bad and mask is None]
            if missing:
                raise FileNotFoundError(f"Missing {len(missing)} anomaly masks for {cat}; first: {missing[0]}")
        all_queries = cal_normals + test_images
        n_cal = len(cal_normals)

        for seed in args.seeds:
            rng = np.random.default_rng(_deterministic_seed(seed, cat))
            max_k = max(args.shots)
            if len(ref_pool) < max_k:
                raise ValueError(f"{cat}: only {len(ref_pool)} refs available for {max_k}-shot")
            nested_refs = [ref_pool[int(i)] for i in rng.choice(len(ref_pool), size=max_k, replace=False)]

            for k in args.shots:
                detector = LoupeADDetector(encoder=encoder, mode=args.mode, use_rgb_guide=not args.no_rgb_guide)
                detector.fit(nested_refs[:k])

                preds = [detector.predict(q, return_map=args.eval_pixel) for q in all_queries]
                b_e = np.array([p.b_early for p in preds], dtype=np.float64)
                b_l = np.array([p.b_late for p in preds], dtype=np.float64)
                f_f = np.array([p.b_early if p.f_fine is None else p.f_fine for p in preds], dtype=np.float64)
                g_v = np.array([p.concentration_g for p in preds], dtype=np.float64)

                pixel_ap = float("nan")
                pixel_auroc = float("nan")
                if args.eval_pixel and any(m is not None for m in gt_masks):
                    gt_arr = np.stack([load_binary_mask(m, 448) for m in gt_masks], axis=0)
                    map_arr = np.stack([p.anomaly_map for p in preds[n_cal:]], axis=0)
                    pm = compute_pixel_metrics(gt_arr, map_arr)
                    pixel_ap = pm["pixel_ap"]
                    pixel_auroc = pm["pixel_auroc"]

                for arm_name, (gf, gl, tau, is_fixed) in arm_specs.items():
                    if is_fixed:
                        scores = b_e * np.exp(gf * np.log(np.maximum(f_f, 1e-12) / np.maximum(b_e, 1e-12)))
                        trig_pct = 100.0
                    elif gf == 0.0 and gl == 0.0:
                        scores = b_e
                        trig_pct = 0.0
                    else:
                        scores = np.asarray(
                            route_scale_semantic(b_e, f_f, b_l, g_v, gamma_f=gf, gamma_l=gl, tau=tau),
                            dtype=np.float64,
                        )
                        trig_pct = float((g_v[n_cal:] > tau).mean() * 100.0) if tau > 0.0 else 100.0

                    m = compute_image_metrics(y_test, scores[n_cal:], cal_normal_scores=scores[:n_cal])
                    rows.append(
                        {
                            "category": cat,
                            "k": k,
                            "seed": seed,
                            "arm": arm_name,
                            **m,
                            "pixel_auroc": pixel_auroc,
                            "pixel_ap": pixel_ap,
                            "fine_trigger_pct": trig_pct,
                        }
                    )

        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[DONE] {cat} in {time.monotonic() - t0:.1f}s -> {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
