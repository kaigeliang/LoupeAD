"""LoupeAD Runnable Demo: supports live few-shot OK/NG inspection and zero-dependency offline VisA replay.

Usage (Offline Verified Replay — zero weights/dataset download needed):
    python demo/run_loupead_demo.py --sample-bundle demo/sample_visa_cases.npz --output-dir demo/out

Usage (Live Inference on Custom Industrial Images):
    python demo/run_loupead_demo.py \
        --references ref1.png ref2.png ref3.png ref4.png \
        --calibration-normals cal_01.png ... cal_20.png \
        --queries test_ok.png test_ng.png \
        --timm-name vit_base_patch16_dinov3.lvd1689m \
        --output-dir demo/out
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from hicrop_route.guided_filter import render_rgb_guided_map
from hicrop_route.routing import top_mean


def _render_card(
    title: str,
    rgb: np.ndarray,
    heatmap: np.ndarray,
    score: float,
    q95: float,
    verdict: str,
    gt_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Render a side-by-side (RGB | 448x448 RGB-Guided Overlay | Status Banner) inspection card."""
    h, w = 448, 448
    rgb_448 = np.asarray(Image.fromarray(rgb).resize((w, h), Image.Resampling.BILINEAR))
    map_448 = cv2.resize(heatmap.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(map_448.min()), float(map_448.max())
    norm = np.clip((map_448 - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    rgb_bgr = cv2.cvtColor(rgb_448, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(rgb_bgr, 0.45, heat_bgr, 0.55, 0.0)

    if gt_mask is not None and gt_mask.any():
        gt_u8 = (cv2.resize(gt_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        contours, _ = cv2.findContours(gt_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb_bgr, contours, -1, (255, 230, 60), 2)
        cv2.drawContours(overlay, contours, -1, (255, 230, 60), 2)

    pad = 12
    banner_h = 54
    canvas = np.full((banner_h + h + pad, w * 2 + pad * 3, 3), 248, dtype=np.uint8)
    canvas[banner_h : banner_h + h, pad : pad + w] = rgb_bgr
    canvas[banner_h : banner_h + h, pad * 2 + w : pad * 2 + w * 2] = overlay

    badge_col = (48, 66, 214) if verdict == "NG" else (62, 148, 42)
    cv2.rectangle(canvas, (pad, 10), (105, 44), badge_col, -1)
    cv2.putText(canvas, verdict, (33, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    txt = f"{title} | s(I)={score:.4f} vs q95={q95:.4f} ({score / max(q95, 1e-8):.2f}x)"
    cv2.putText(canvas, txt, (122, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 30, 42), 2, cv2.LINE_AA)
    return canvas


def run_offline_bundle(bundle_path: Path, output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(bundle_path, allow_pickle=False) as z:
        meta = json.loads(z["cases_json"].item())
        records = []
        cards = []
        for idx, rec in enumerate(meta["cases"]):
            cid = rec["id"]
            rgb = z[f"{cid}_rgb"]
            gt = z[f"{cid}_gt"]
            t0 = time.perf_counter()
            if f"{cid}_canvas10" in z and f"{cid}_canvas12" in z:
                c10 = z[f"{cid}_canvas10"]
                c12 = z[f"{cid}_canvas12"]
                score = float(top_mean(c10, 31))
                amap = render_rgb_guided_map(Image.fromarray(rgb), c10, c12, output_size=448, radius=8, eps=0.04**2)
            else:
                score = float(rec["measured_score"])
                amap = z[f"{cid}_guided"].astype(np.float32)

            if f"{cid}_cal_scores" in z:
                q95 = float(np.quantile(z[f"{cid}_cal_scores"], 0.95, method="linear"))
            else:
                q95 = float(rec["measured_q95"])
            verdict = "NG" if score > q95 else "OK"
            ms = (time.perf_counter() - t0) * 1000.0

            card = _render_card(rec["label"], rgb, amap, score, q95, verdict, gt_mask=gt)
            out_png = output_dir / f"{idx:02d}_{cid}_{verdict}.png"
            out_npz = output_dir / f"{idx:02d}_{cid}.npz"
            cv2.imwrite(str(out_png), card)
            np.savez_compressed(out_npz, anomaly_map=amap.astype(np.float32))
            cards.append(card)

            item = {
                "case_id": cid,
                "label": rec["label"],
                "ground_truth": rec["ground_truth"],
                "s_I": round(score, 6),
                "q95_threshold": round(q95, 6),
                "threshold_ratio": round(score / max(q95, 1e-8), 4),
                "verdict": verdict,
                "heatmap_shape": list(amap.shape),
                "postproc_ms": round(ms, 2),
                "card_png": out_png.name,
                "map_npz": out_npz.name,
            }
            records.append(item)
            print(f"[{cid}] verdict={verdict} | s(I)={score:.4f} | q95={q95:.4f} ({score/q95:.2f}x) -> {out_png.name}")

        if cards:
            grid = np.vstack(cards)
            cv2.imwrite(str(output_dir / "loupead_demo_summary.png"), grid)

    summary = {"mode": "offline_verified_visa_replay", "method": "LoupeAD (direct, 4-win 1-NN, RGB-guided 448^2)", "cases": records}
    (output_dir / "demo_predictions.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_live(args: argparse.Namespace) -> dict:
    from hicrop_route import DINOv3Backbone, LoupeADDetector

    refs = [p.resolve(strict=True) for p in args.references]
    cal = [p.resolve(strict=True) for p in args.calibration_normals]
    queries = [p.resolve(strict=True) for p in args.queries]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    encoder = DINOv3Backbone(
        device=args.device,
        repo_dir=args.dinov3_repo,
        weights_path=args.weights,
        timm_name=args.timm_name,
    )
    detector = LoupeADDetector(encoder=encoder, mode="direct", use_rgb_guide=True)
    t0 = time.perf_counter()
    detector.fit(refs)
    fit_ms = (time.perf_counter() - t0) * 1000.0
    q95 = args.threshold_q95 if args.threshold_q95 is not None else detector.calibrate_q95(cal)

    records = []
    for idx, qp in enumerate(queries):
        tq = time.perf_counter()
        res = detector.predict_ok_ng(qp, q95, return_map=True)
        q_ms = (time.perf_counter() - tq) * 1000.0
        with Image.open(qp) as im:
            rgb = np.asarray(im.convert("RGB"))
        card = _render_card(qp.name, rgb, res.anomaly_map, res.image_score, res.threshold_q95, res.verdict)
        out_png = args.output_dir / f"query_{idx:03d}_{res.verdict}.png"
        cv2.imwrite(str(out_png), card)
        records.append({
            "query": str(qp),
            "s_I": round(res.image_score, 6),
            "q95_threshold": round(res.threshold_q95, 6),
            "verdict": res.verdict,
            "latency_ms": round(q_ms, 2),
            "card_png": out_png.name,
        })
        print(f"[{qp.name}] verdict={res.verdict} | s(I)={res.image_score:.4f} | q95={q95:.4f} ({q_ms:.1f} ms)")

    summary = {"mode": "live_loupead_direct", "fit_ms": round(fit_ms, 2), "q95_threshold": round(q95, 6), "queries": records}
    (args.output_dir / "demo_predictions.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample-bundle", type=Path, default=None, help="Run offline verified VisA sample replay (zero weights needed)")
    ap.add_argument("--references", nargs="*", type=Path, default=[])
    ap.add_argument("--calibration-normals", nargs="*", type=Path, default=[])
    ap.add_argument("--queries", nargs="*", type=Path, default=[])
    ap.add_argument("--threshold-q95", type=float, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dinov3-repo", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=None)
    ap.add_argument("--timm-name", type=str, default="vit_base_patch16_dinov3.lvd1689m")
    ap.add_argument("--output-dir", type=Path, default=Path("demo/out"))
    args = ap.parse_args()

    if args.sample_bundle is not None:
        run_offline_bundle(args.sample_bundle.resolve(strict=True), args.output_dir)
    elif args.references and args.queries and (args.calibration_normals or args.threshold_q95 is not None):
        run_live(args)
    else:
        raise SystemExit("Pass either --sample-bundle demo/sample_visa_cases.npz OR (--references + --calibration-normals + --queries).")


if __name__ == "__main__":
    main()
