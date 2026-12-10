"""Part 1 course baseline: native short-edge 448 RGB, 56x56 MSE template selection.

The optional --ecc experiment retains its square-448 registration and scoring.
Both variants report image AUROC and AP, with pixel AUROC, AP and AUPRO@0.30
when --eval-pixel is enabled.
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
from scipy.ndimage import gaussian_filter
from torchvision.transforms import InterpolationMode, Resize

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from loupead import compute_image_metrics, compute_pixel_metrics, top_mean
from loupead.pixel_metrics import PixelHistogram, mask_regions, summarize_pixel_histogram
from scripts.eval_benchmark import load_binary_mask, load_category_split
from scripts.benchmark_splits import reference_draws, validate_test_split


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
    """Score preprocessed square [0,1] RGB arrays for the separate registration experiment."""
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


_short_edge_resize = Resize(448, interpolation=InterpolationMode.BICUBIC, antialias=True)


def load_template_image(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        native = np.asarray(_short_edge_resize(im.convert("RGB")))
    h, w = native.shape[:2]
    return native[:h - h % 14, :w - w % 14]


def template_descriptor(rgb: np.ndarray) -> np.ndarray:
    return cv2.resize(rgb, (56, 56), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def score_template_pair(query: np.ndarray, ref: np.ndarray) -> tuple[float, np.ndarray]:
    if ref.shape != query.shape:
        h, w = query.shape[:2]
        ref = cv2.resize(ref, (w, h), interpolation=cv2.INTER_LINEAR)
    residual = np.abs(query.astype(np.float32) - ref.astype(np.float32)).mean(axis=2) / 255
    residual = cv2.resize(residual, (448, 448), interpolation=cv2.INTER_LINEAR)
    anomaly_map = gaussian_filter(residual, 4)
    flat = anomaly_map.ravel()
    n = max(1, flat.size // 100)
    score = float(np.partition(flat, flat.size - n)[-n:].mean())
    return score, anomaly_map.astype(np.float16)


def evaluate_template_draws(cal, tests, labels, masks, draws, eval_pixel):
    """Reuse shared query/reference matches across the fixed shot/seed cells."""
    refs = {path: load_template_image(path) for paths in draws.values() for path in paths}
    descriptors = {path: template_descriptor(im) for path, im in refs.items()}
    scores = {cell: [] for cell in draws}
    # Rows accumulate positive pixels, negative pixels and equally weighted 8-connected regions.
    hist = {cell: np.zeros((3, 65536), dtype=np.float64) for cell in draws} if eval_pixel else {}
    total_regions = 0
    for i, query_path in enumerate(cal + tests):
        query = load_template_image(query_path)
        q_desc = template_descriptor(query)
        distances = {path: float(np.mean((q_desc - desc) ** 2)) for path, desc in descriptors.items()}
        selected = {cell: min(paths, key=distances.__getitem__) for cell, paths in draws.items()}
        matched_cells = {}
        for cell, path in selected.items():
            matched_cells.setdefault(path, []).append(cell)
        measure_pixels = eval_pixel and i >= len(cal)
        if measure_pixels:
            gt, weights, n_regions = mask_regions(masks[i - len(cal)])
            total_regions += n_regions
        for ref, cells in matched_cells.items():
            score, anomaly_map = score_template_pair(query, refs[ref])
            if measure_pixels:
                # Match the archived evaluation of FP16 maps in 65,536 bins over [0, 1.0001].
                bins = (anomaly_map.astype(np.float64) * (65535 / 1.0001)).astype(np.int32)
                positive = bins[gt]
                counts = np.stack((np.bincount(positive, minlength=65536),
                                   np.bincount(bins[~gt], minlength=65536),
                                   np.bincount(positive, weights=weights, minlength=65536)))
            for cell in cells:
                scores[cell].append(score)
                if measure_pixels:
                    hist[cell] += counts

    results = {}
    for cell, raw in scores.items():
        image_scores = np.asarray(raw)
        result = compute_image_metrics(labels, image_scores[len(cal):], image_scores[:len(cal)])
        result.update(pixel_auroc=float("nan"), pixel_ap=float("nan"), aupro_030=float("nan"))
        if eval_pixel and total_regions:
            result.update(summarize_pixel_histogram(hist[cell], total_regions))
        results[cell] = result
    return results


def evaluate_ecc_draws(cal, tests, labels, masks, draws, eval_pixel):
    queries = [_load_rgb_448(path) for path in cal + tests]
    gt = np.stack([load_binary_mask(path) for path in masks]) if eval_pixel else None
    regions = [mask_regions(mask) for mask in gt] if gt is not None and gt.any() else []
    refs = {path: _load_rgb_448(path) for paths in draws.values() for path in paths}
    results = {}
    for cell, paths in draws.items():
        bank = [refs[path] for path in paths]
        scored = [score_template_query(query, bank, use_ecc=True) for query in queries]
        scores = np.array([s for s, _ in scored])
        result = compute_image_metrics(labels, scores[len(cal):], scores[:len(cal)])
        result.update(pixel_auroc=float("nan"), pixel_ap=float("nan"), aupro_030=float("nan"))
        if regions:
            maps = np.stack([m for _, m in scored[len(cal):]])
            result.update(compute_pixel_metrics(gt, maps))
            histogram = PixelHistogram(65536, 1.0001)
            for anomaly_map, region in zip(maps, regions, strict=True):
                histogram.add(anomaly_map, *region)
            result["aupro_030"] = histogram.metrics()["aupro_030"]
        results[cell] = result
    return results


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True, help="Root directory containing category folders")
    ap.add_argument("--dataset", choices=("auto", "visa", "mvtec", "custom"), default="auto",
                    help="Recognized categories use published reference filenames unless custom is selected.")
    ap.add_argument("--categories", nargs="+", default=None, help="Subset of categories (default: all subdirectories)")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-cal", type=int, default=20, help="Reserved normal images for q95 calibration")
    ap.add_argument("--ecc", action="store_true", help="Run the separate square-448 Euclidean ECC variant")
    ap.add_argument("--eval-pixel", action="store_true", help="Compute pixel metrics on the 448x448 evaluation grid")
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
        validate_test_split(cat, test_images, y_test, args.dataset)
        draws = reference_draws(cat, cal_normals, ref_pool, args.shots, args.seeds, args.dataset)
        if args.eval_pixel:
            for image, bad, mask in zip(test_images, y_test, gt_masks, strict=True):
                if bad and mask is None:
                    raise FileNotFoundError(f"Missing anomaly mask for {image}")
        evaluate = evaluate_ecc_draws if args.ecc else evaluate_template_draws
        metrics = evaluate(cal_normals, test_images, y_test, gt_masks, draws, args.eval_pixel)
        for (k, seed), values in metrics.items():
            rows.append({"category": cat, "k": k, "seed": seed, "variant": variant, **values})

        with open(args.output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"[DONE] {cat} ({variant}) in {time.monotonic() - t0:.1f}s -> {args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
