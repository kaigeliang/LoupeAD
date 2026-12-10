"""Run full Foveated LoupeAD or single-pass LoupeAD-Fast with q95 OK/NG calibration and RGB-guided maps.

Example:
    python scripts/predict_loupead.py \
        --mode foveated \
        --references ref1.png ref2.png ref3.png ref4.png \
        --calibration-normals calibration/cal_*.png \
        --queries test_ok.png test_ng.png \
        --timm-name vit_base_patch16_dinov3.lvd1689m \
        --save-maps --output-dir outputs/loupead_demo
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
from PIL import Image
import torch

from loupead import DINOv3Backbone, LoupeADDetector, OPERATING_MODES


def save_heatmap_and_overlay(image_path: Path, anomaly_map: np.ndarray, heat_path: Path, overlay_path: Path) -> None:
    lo, hi = float(anomaly_map.min()), float(anomaly_map.max())
    norm = np.clip((anomaly_map - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(heat_path), heat_bgr)

    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB").resize((anomaly_map.shape[1], anomaly_map.shape[0]), Image.Resampling.BILINEAR))
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(rgb_bgr, 0.45, heat_bgr, 0.55, 0.0)
    cv2.imwrite(str(overlay_path), overlay)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", nargs="+", type=Path, required=True, help="Normal reference image paths (K shots)")
    parser.add_argument("--calibration-normals", nargs="*", type=Path, default=[], help="Held-out normal images (typically 20) for q95 OK/NG calibration")
    parser.add_argument("--threshold-q95", type=float, default=None, help="Explicit q95 threshold (optional if --calibration-normals is provided)")
    parser.add_argument("--queries", nargs="+", type=Path, required=True, help="Query image paths to score")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for predictions.json and optional heatmaps/overlays")
    parser.add_argument("--mode", choices=sorted(OPERATING_MODES), default="direct",
                        help="foveated = full LoupeAD (104K views). fast or direct (default) = "
                             "single-pass LoupeAD-Fast (32K views).")
    parser.add_argument("--precision", choices=("fp32", "mixed"), default="mixed")
    parser.add_argument("--rotation-border", choices=("opencv_reflect", "pillow_black"), default="pillow_black")
    parser.add_argument("--bank-batch-size", type=int, default=16, help="Reference encoder batch size (4 for the recorded 4-shot examples)")
    parser.add_argument("--no-rgb-guide", action="store_true", help="Use bilinear upsampling instead of RGB-guided 448x448 filtering")
    parser.add_argument("--save-maps", action="store_true", help="Save 448x448 anomaly maps (.npz, heatmap .png, overlay .png)")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. cuda:0, cpu)")
    parser.add_argument("--dinov3-repo", type=Path, default=None, help="Local facebookresearch/dinov3 repository path")
    parser.add_argument("--weights", type=Path, default=None, help="Local DINOv3-B/16 checkpoint path")
    parser.add_argument("--timm-name", type=str, default=None, help="Load backbone via timm (e.g. vit_base_patch16_dinov3.lvd1689m)")
    args = parser.parse_args()
    if args.bank_batch_size < 1:
        parser.error("--bank-batch-size must be positive")
    return args


def main() -> None:
    args = parse_args()
    refs = [p.resolve(strict=True) for p in args.references]
    cal = [p.resolve(strict=True) for p in args.calibration_normals]
    queries = [p.resolve(strict=True) for p in args.queries]
    if len(set(refs)) != len(refs):
        raise SystemExit("Error: --references must be distinct files.")
    if set(refs) & set(queries):
        raise SystemExit("Error: --references and --queries must not overlap.")
    if set(refs) & set(cal):
        raise SystemExit("Error: --references and --calibration-normals must not overlap.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    encoder = DINOv3Backbone(
        device=args.device,
        repo_dir=args.dinov3_repo,
        weights_path=args.weights,
        timm_name=args.timm_name,
        precision=args.precision,
    )
    detector = LoupeADDetector(
        encoder=encoder,
        mode=args.mode,
        rotation=args.rotation_border,
        batch_size=args.bank_batch_size,
        use_rgb_guide=not args.no_rgb_guide,
    )

    if encoder.device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    detector.fit(refs)
    if encoder.device.type == "cuda":
        torch.cuda.synchronize()
    fit_ms = (time.perf_counter() - t0) * 1000.0

    q95_thr = args.threshold_q95
    cal_ms = None
    if cal:
        tc = time.perf_counter()
        q95_thr = detector.calibrate_q95(cal)
        if encoder.device.type == "cuda":
            torch.cuda.synchronize()
        cal_ms = (time.perf_counter() - tc) * 1000.0

    records = []
    for idx, qpath in enumerate(queries):
        if encoder.device.type == "cuda":
            torch.cuda.synchronize()
        tq = time.perf_counter()
        if q95_thr is not None:
            okng = detector.predict_ok_ng(qpath, q95_thr, return_map=args.save_maps)
            score, verdict, thr, ratio, amap = okng.image_score, okng.verdict, okng.threshold_q95, okng.ratio, okng.anomaly_map
        else:
            res = detector.predict(qpath, return_map=args.save_maps)
            score, verdict, thr, ratio, amap = res.image_score, None, None, None, res.anomaly_map
        if encoder.device.type == "cuda":
            torch.cuda.synchronize()
        q_ms = (time.perf_counter() - tq) * 1000.0

        rec = {
            "query": str(qpath),
            "image_score": score,
            "q95_threshold": thr,
            "verdict": verdict,
            "threshold_ratio": ratio,
            "latency_ms": q_ms,
        }
        if args.save_maps and amap is not None:
            npz_path = args.output_dir / f"query_{idx:05d}.npz"
            heat_path = args.output_dir / f"query_{idx:05d}_heatmap.png"
            overlay_path = args.output_dir / f"query_{idx:05d}_overlay.png"
            np.savez_compressed(npz_path, anomaly_map=amap.astype(np.float32))
            save_heatmap_and_overlay(qpath, amap, heat_path, overlay_path)
            rec["map_npz"] = npz_path.name
            rec["heatmap_png"] = heat_path.name
            rec["overlay_png"] = overlay_path.name
        records.append(rec)

    summary = {
        "method": "LoupeAD",
        "mode": args.mode,
        "precision": args.precision,
        "rotation_border": args.rotation_border,
        "bank_batch_size": args.bank_batch_size,
        "use_rgb_guide": detector.use_rgb_guide,
        "references": [str(p) for p in refs],
        "calibration_normals_count": len(cal),
        "q95_threshold": q95_thr,
        "fit_ms": fit_ms,
        "calibration_ms": cal_ms,
        "queries": records,
    }
    out_json = args.output_dir / "predictions.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Indexed {len(refs)} refs ({fit_ms:.1f} ms); scored {len(queries)} queries -> {out_json}")


if __name__ == "__main__":
    main()
