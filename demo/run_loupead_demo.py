"""Replay the archived four VisA inspection cases on CPU. See demo/README.md."""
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

from loupead.guided_filter import render_rgb_guided_map
from loupead.routing import top_mean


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
            ground_truth_verdict = rec["ground_truth"].split()[0]
            missed = "_missed" if ground_truth_verdict == "NG" and verdict == "OK" else ""
            out_png = output_dir / f"{idx:02d}_{cid}_{verdict}{missed}.png"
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("demo/out"))
    args = parser.parse_args()
    run_offline_bundle(args.sample_bundle.resolve(strict=True), args.output_dir)


if __name__ == "__main__":
    main()
