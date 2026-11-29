"""Reproduce the Covariance Spectral Mechanism analysis (Table 3 & Fig. 2).

Compares the exact 384x384 covariance eigenspectrum (Roy-Vetterli effective rank,
participation ratio, and 90/95/99%-variance subspace dimensions d_90, d_95, d_99)
of unit-normalized DINOv2-S/14 reference tokens under Whole-840 vs Four-Window
(448x448) geometries across dataset categories.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from hicrop_route.backbone import pil_to_normalized_tensor
from hicrop_route.geometry import four_corner_windows, rotate8
from hicrop_route.spectral import spectral_stats

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_dinov2_vits14(
    device: torch.device,
    repo_dir: Path | None = None,
    weights_path: Path | None = None,
) -> torch.nn.Module:
    if repo_dir is not None:
        model = torch.hub.load(
            str(repo_dir), "dinov2_vits14", source="local", pretrained=(weights_path is None)
        )
    else:
        model = torch.hub.load(
            "facebookresearch/dinov2", "dinov2_vits14", pretrained=(weights_path is None)
        )
    if weights_path is not None:
        state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def encode_dinov2_views(
    model: torch.nn.Module,
    views: list[Image.Image],
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    feats = []
    for i in range(0, len(views), batch_size):
        batch = torch.cat([pil_to_normalized_tensor(v) for v in views[i : i + batch_size]], dim=0).to(device)
        out = model.forward_features(batch)["x_norm_patchtokens"]
        out = F.normalize(out, dim=-1)
        feats.append(out.reshape(-1, out.shape[-1]).cpu().numpy().astype(np.float32))
    return np.concatenate(feats, axis=0)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True, help="Dataset root (<category>/train/good/*)")
    ap.add_argument("--dataset-name", type=str, default="dataset")
    ap.add_argument("--k", type=int, default=4, help="Number of normal reference images per category")
    ap.add_argument("--skip-cal", type=int, default=20, help="Skip first N calibration normals")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dinov2-repo", type=Path, default=None)
    ap.add_argument("--weights", type=Path, default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_dinov2_vits14(device, repo_dir=args.dinov2_repo, weights_path=args.weights)

    cats = sorted(
        p.name for p in args.data_root.iterdir() if p.is_dir() and (p / "train" / "good").is_dir()
    )
    if not cats:
        raise SystemExit(f"No category folders found under {args.data_root}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    spectra = {}
    t0 = time.monotonic()

    for cat in cats:
        imgs_all = sorted(
            p
            for p in (args.data_root / cat / "train" / "good").iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        refs = imgs_all[args.skip_cal : args.skip_cal + args.k]
        if len(refs) < args.k:
            refs = imgs_all[: args.k]

        w840_views: list[Image.Image] = []
        crop_views: list[Image.Image] = []
        for rp in refs:
            with Image.open(rp) as im:
                rgb = im.convert("RGB")
                w840_views.extend(rotate8(rgb.resize((840, 840), Image.Resampling.BILINEAR)))
                for win in four_corner_windows(rgb, size=448):
                    crop_views.extend(rotate8(win))

        xw = encode_dinov2_views(model, w840_views, device, batch_size=4)
        xc = encode_dinov2_views(model, crop_views, device, batch_size=16)
        sw = spectral_stats(xw)
        sc = spectral_stats(xc)
        spectra[f"{args.dataset_name}_{cat}_w840"] = sw["eigvals_norm"]
        spectra[f"{args.dataset_name}_{cat}_crop"] = sc["eigvals_norm"]

        rows.append(
            {
                "dataset": args.dataset_name,
                "category": cat,
                "w840_tokens": sw["n_tokens"],
                "crop_tokens": sc["n_tokens"],
                "w840_erank": sw["erank"],
                "crop_erank": sc["erank"],
                "delta_erank": float(sc["erank"]) - float(sw["erank"]),
                "w840_d95": sw["d95"],
                "crop_d95": sc["d95"],
                "delta_d95": int(sc["d95"]) - int(sw["d95"]),
                "w840_d99": sw["d99"],
                "crop_d99": sc["d99"],
                "delta_d99": int(sc["d99"]) - int(sw["d99"]),
            }
        )
        print(
            f"[{args.dataset_name}/{cat}] erank {sw['erank']:.2f}->{sc['erank']:.2f} "
            f"| d99 {sw['d99']}->{sc['d99']} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )

    csv_path = args.output_dir / "spectral_stats.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(args.output_dir / "spectra.npz", **spectra)
    print(f"Saved spectral statistics to {csv_path}")


if __name__ == "__main__":
    main()
