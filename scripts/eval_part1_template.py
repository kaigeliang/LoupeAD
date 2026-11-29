"""Standalone Part 1 Classical Template Difference evaluator (optional ECC alignment).

Evaluates 448x448 mean absolute RGB residuals against the closest normal reference
across K-shot draws and reserves the first n_cal sorted normal training images for
q95 threshold calibration, matching the exact split protocol of eval_benchmark.py.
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

from hicrop_route import compute_image_metrics, compute_pixel_metrics, top_mean
from scripts.eval_benchmark import _deterministic_seed, load_binary_mask, load_category_split


def _load_rgb_448(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB").resize((448, 448), Image.Resampling.BILINEAR), dtype=np.float32)
    return arr / 255.0


def _ecc_align_448(query_rgb: np.ndarray, ref_rgb: np.ndarray) -> np.ndarray:
    """Align ref_rgb to query_rgb via Euclidean ECC estimated at 224x224."""
    q_gray = cv2.cvtColor(cv2.resize(query_rgb, (224, 224)), cv2.COLOR_RGB2GRAY)
    r_gray = cv2.cvtColor(cv2.resize(ref_rgb, (224, 224)), cv2.COLOR_RGB2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    try:
        _, warp = cv2.findTransformECC(q_gray, r_gray, warp, cv2.MOTION_EUCLIDEAN, criteria)
        warp_full = warp.copy()
        warp_full[0, 2] *= 2.0
        warp_full[1, 2] *= 2.0
        return cv2.warpAffine(
            ref_rgb, warp_full, (448, 448), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
        )
    except cv2.error:
        return ref_rgb


def score_template_query(
    query_rgb: np.ndarray,
    refs_rgb: list[np.ndarray],
    use_ecc: bool = False,
) -> tuple[float, np.ndarray]:
    """Compare query against K normal references; return (TopMean_1% score, 448^2 map)."""
    best_map: np.ndarray | None = None
    best_mean = float("inf")
    for ref in refs_rgb:
        aligned = _ecc_align_448(query_rgb, ref) if use_ecc else ref
        diff = np.abs(query_rgb - aligned).mean(axis=2)
        mean_val = float(diff.mean())
        if mean_val < best_mean:
            best_mean = mean_val
            best_map = diff
    assert best_map is not None
    blurred = cv2.GaussianBlur(best_map.astype(np.float32), (0, 0), sigmaX=4.0, sigmaY=4.0)
    k_top = max(1, round(0.01 * blurred.size))
    return float(top_mean(blurred, k_top)), blurred


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True, help="Root directory containing category folders")
    ap.add_argument("--categories", nargs="+", default=None, help="Subset of categories (default: all subdirectories)")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-cal", type=int, default=20, help="Reserved normal images for q95 calibration")
    ap.add_argument("--ecc", action="store_true", help="Enable Euclidean ECC registration before pixel residual")
    ap.add_argument("--eval-pixel", action="store_true", help="Also compute 448x448 Pixel AUROC & Pixel AP")
    ap.add_argument("--output-csv", type=Path, required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cats = args.categories or sorted(
        p.name for p in args.data_root.iterdir() if p.is_dir() and (p / "train" / "good").is_dir()
    )
    if not cats:
        raise SystemExit(f"No valid category directories found under {args.data_root}")

    rows: list[dict[str, object]] = []
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    variant = "template_ecc" if args.ecc else "template"

    for cat in cats:
        t0 = time.monotonic()
        cal_normals, ref_pool, test_images, y_test, gt_masks = load_category_split(
            args.data_root, cat, n_cal=args.n_cal
        )
        all_queries = [_load_rgb_448(p) for p in (cal_normals + test_images)]
        n_cal = len(cal_normals)
        gt_arr = np.stack([load_binary_mask(m, 448) for m in gt_masks], axis=0) if args.eval_pixel else None

        for seed in args.seeds:
            rng = np.random.default_rng(_deterministic_seed(seed, cat))
            max_k = max(args.shots)
            nested_refs = [_load_rgb_448(ref_pool[int(i)]) for i in rng.choice(len(ref_pool), size=max_k, replace=False)]

            for k in args.shots:
                refs_k = nested_refs[:k]
                scored = [score_template_query(q, refs_k, use_ecc=args.ecc) for q in all_queries]
                scores = np.array([s for s, _ in scored], dtype=np.float64)
                m = compute_image_metrics(y_test, scores[n_cal:], cal_normal_scores=scores[:n_cal])
                pixel_auroc = float("nan")
                pixel_ap = float("nan")
                if gt_arr is not None and gt_arr.any():
                    maps = np.stack([amap for _, amap in scored[n_cal:]], axis=0)
                    pm = compute_pixel_metrics(gt_arr, maps)
                    pixel_auroc = pm["pixel_auroc"]
                    pixel_ap = pm["pixel_ap"]
                rows.append({
                    "category": cat,
                    "k": k,
                    "seed": seed,
                    "variant": variant,
                    **m,
                    "pixel_auroc": pixel_auroc,
                    "pixel_ap": pixel_ap,
                })

        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[DONE] {cat} ({variant}) in {time.monotonic() - t0:.1f}s -> {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
