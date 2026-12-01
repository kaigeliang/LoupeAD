"""End-to-end benchmark evaluation for LoupeAD (mode=direct) and routed ablations on VisA / MVTec AD.

Evaluates standard folder-layout datasets across configurable K-shot budgets
and the published reference draws for VisA and MVTec AD (excluding the 20
calibration images from each bank). Other datasets use deterministic sampling.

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
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loupead import (
    DINOv3Backbone,
    LoupeADDetector,
    compute_image_metrics,
    route_scale_semantic,
)

from loupead.pixel_metrics import PixelHistogram, mask_regions
from scripts.benchmark_splits import reference_draws, validate_test_split

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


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
    ap.add_argument("--dataset", choices=("auto", "visa", "mvtec", "custom"), default="auto",
                    help="Auto uses the published split for recognized classes. Use custom to draw new references.")
    ap.add_argument("--categories", nargs="+", default=None, help="Subset of categories (default: all subdirectories)")
    ap.add_argument("--mode", choices=["direct", "hicrop_route"], default="direct", help="direct = LoupeAD 32K single-pass (default)")
    ap.add_argument("--precision", choices=("fp32", "mixed"),
                    help="Feature and retrieval precision (default: fp32 for direct, mixed for routing)")
    ap.add_argument("--rotation-border", choices=("opencv_reflect", "pillow_black"),
                    help="Reference rotations (default: opencv_reflect for direct, pillow_black for routing)")
    ap.add_argument("--bank-batch-size", type=int, default=16, help="Number of reference views per encoder batch")
    ap.add_argument("--no-rgb-guide", action="store_true", help="Use bilinear upsampling instead of RGB-guided 448x448 localization")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-cal", type=int, default=20, help="Reserved normal images for q95 calibration")
    ap.add_argument("--eval-pixel", "--eval-pixel-ap", dest="eval_pixel", action="store_true", help="Compute 448x448 pixel AUROC, AP and 8-connected AUPRO@0.30")
    ap.add_argument("--output-csv", type=Path, required=True)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dinov3-repo", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--timm-name", type=str, help="timm backbone name (default loader when no local repo is supplied)")
    args = ap.parse_args()
    if args.bank_batch_size < 1:
        ap.error("--bank-batch-size must be positive")
    if args.precision is None:
        args.precision = "fp32" if args.mode == "direct" else "mixed"
    if args.rotation_border is None:
        args.rotation_border = "opencv_reflect" if args.mode == "direct" else "pillow_black"
    if args.timm_name is None and args.dinov3_repo is None:
        args.timm_name = "vit_base_patch16_dinov3.lvd1689m"
    return args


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
        precision=args.precision,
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
        validate_test_split(cat, test_images, y_test, args.dataset)
        if args.eval_pixel:
            missing = [image for image, bad, mask in zip(test_images, y_test, gt_masks, strict=True) if bad and mask is None]
            if missing:
                raise FileNotFoundError(f"Missing {len(missing)} anomaly masks for {cat}; first: {missing[0]}")
        all_queries = cal_normals + test_images
        n_cal = len(cal_normals)

        draws = reference_draws(cat, cal_normals, ref_pool, args.shots, args.seeds, args.dataset)
        for (k, seed), references in draws.items():
            detector = LoupeADDetector(
                encoder=encoder, mode=args.mode, use_rgb_guide=not args.no_rgb_guide,
                rotation=args.rotation_border, batch_size=args.bank_batch_size,
            )
            detector.fit(references)

            components = np.empty((len(all_queries), 4), dtype=np.float64)
            pixel_hist = PixelHistogram(65536, 2.0001) if args.eval_pixel else None
            for i, query in enumerate(all_queries):
                score_pixels = pixel_hist is not None and i >= n_cal
                prediction = detector.predict(query, return_map=score_pixels)
                fine = prediction.b_early if prediction.f_fine is None else prediction.f_fine
                components[i] = prediction.b_early, prediction.b_late, fine, prediction.concentration_g
                if score_pixels:
                    pixel_hist.add(prediction.anomaly_map, *mask_regions(gt_masks[i - n_cal]))
            b_e, b_l, f_f, g_v = components.T
            pixel_metrics = dict(pixel_auroc=float("nan"), pixel_ap=float("nan"), aupro_030=float("nan"))
            if pixel_hist is not None and pixel_hist.regions:
                pixel_metrics = pixel_hist.metrics()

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
                        **pixel_metrics,
                        "fine_trigger_pct": trig_pct,
                        "precision": args.precision,
                        "rotation_border": args.rotation_border,
                        "bank_batch_size": args.bank_batch_size,
                    }
                )

        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[DONE] {cat} in {time.monotonic() - t0:.1f}s -> {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
