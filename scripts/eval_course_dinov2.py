"""Evaluate the two frozen DINOv2-S/14 course arms on the published VisA draws.

The CSV reports image AUROC and AP, q95 alarm rates, and pixel AUROC, AP and AUPRO@0.30.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

os.environ.setdefault("XFORMERS_DISABLED", "1")
if sys.platform == "darwin":
    # The macOS FAISS and PyTorch wheels each bundle an OpenMP runtime.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
import torch
from torch.nn import functional as F
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from loupead.metrics import compute_image_metrics
from loupead.pixel_metrics import PixelHistogram, mask_regions
from scripts.benchmark_splits import reference_draws, validate_test_split
from scripts.eval_benchmark import load_category_split

CORE = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
DINO_REV = "e1277af2ba9496fbadf7aec6eba56e8d882d1e35"
WEIGHT_SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
OFFICIAL = {
    "backbones": "2eabacad58f9fa2295afac29120d27a3143c25fb95e0293fcc3542e4905f6540",
    "utils": "8d33d953bf0103503dca2788f367779c49d5ab0a77f11c6488f6e4e88c1f672e",
}


def official_module(root, name):
    path = root / "src" / (name + ".py")
    if hashlib.sha256(path.read_bytes()).hexdigest() != OFFICIAL[name]:
        raise ValueError(f"Unexpected {path}. Check out AnomalyDINO at bd7501c3923453021a14c2b0f41df51aeaf6311c.")
    spec = importlib.util.spec_from_file_location("course_dino_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_backbone(args):
    wrapper = official_module(args.anomalydino_repo, "backbones").DINOv2Wrapper

    class CourseWrapper(wrapper):
        def load_model(self):
            source = str(args.dinov2_repo) if args.dinov2_repo else f"facebookresearch/dinov2:{DINO_REV}"
            model = torch.hub.load(source, "dinov2_vits14", source="local" if args.dinov2_repo else "github",
                                   pretrained=args.weights is None, trust_repo=True, skip_validation=True)
            if args.weights is not None:
                if hashlib.sha256(args.weights.read_bytes()).hexdigest() != WEIGHT_SHA:
                    raise ValueError("Unexpected DINOv2-S/14 weight checksum")
                model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
            # The archived wrapper loads an unpinned hub model in load_model.
            # Keep its transform and use the pinned or local model instead.
            self.transform = transforms.Compose([
                transforms.Resize(448, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                transforms.ToTensor(),
                transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
            ])
            return model.eval().requires_grad_(False).to(self.device)

    return CourseWrapper("dinov2_vits14", args.device, smaller_edge_size=448)


def corner_boxes(w, h):
    cw, ch = round(4*w/7), round(4*h/7)
    return [(x, y, x+cw, y+ch) for y in (0, h-ch) for x in (0, w-cw)]


def stitch(grids, wh, keep):
    w, h = wh
    heat = np.zeros((448, 448), np.float32)
    count = np.zeros_like(heat)
    for grid, box in zip(grids, corner_boxes(w, h), strict=True):
        x0, y0, x1, y1 = [round(v*448/d) for v, d in zip(box, (w, h, w, h))]
        heat[y0:y1, x0:x1] += cv2.resize(grid, (x1-x0, y1-y0), interpolation=cv2.INTER_LINEAR)
        count[y0:y1, x0:x1] += 1
    heat /= count
    heat *= cv2.resize(keep.astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
    return gaussian_filter(heat, sigma=4)


def square_views(path):
    with Image.open(path) as src:
        rgb = src.convert("RGB")
        def square(view):
            return np.asarray(view.resize((448, 448), Image.Resampling.BILINEAR))
        return [square(rgb.crop(box)) for box in corner_boxes(*rgb.size)], square(rgb), rgb.size


def square_features(wrapper, views):
    out = []
    for start in range(0, len(views), 8):
        image = torch.from_numpy(np.stack(views[start:start+8])).permute(0, 3, 1, 2).contiguous()
        image = image.to(wrapper.device, torch.float32) / 255
        image = (image - image.new_tensor([.485, .456, .406])[None, :, None, None]) / image.new_tensor(
            [.229, .224, .225])[None, :, None, None]
        out.append(wrapper.model.get_intermediate_layers(image)[0])
    return torch.cat(out)


def native_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Could not decode {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class CourseDetector:
    def __init__(self, args):
        self.part = args.part
        self.wrapper = load_backbone(args)
        self.utils = official_module(args.anomalydino_repo, "utils")
        if self.part == "2":
            import faiss
            self.faiss = faiss
            faiss.omp_set_num_threads(args.cpu_threads)

    def bank(self, path):
        if self.part == "2":
            bank = []
            for view in self.utils.augment_image(native_rgb(path)):
                tensor, _ = self.wrapper.prepare_image(view)
                feats = self.wrapper.extract_features(tensor)
                self.faiss.normalize_L2(feats)
                bank.append(feats)
            index = self.faiss.IndexFlatL2(bank[0].shape[-1])
            index.add(np.concatenate(bank))
            return index
        corners, _, _ = square_views(path)
        rotated = [view for group in zip(*(self.utils.augment_image(v) for v in corners)) for view in group]
        return F.normalize(square_features(self.wrapper, rotated), dim=-1).flatten(0, 1)

    def query(self, path, banks):
        if self.part == "2":
            rgb = native_rgb(path)
            wh = rgb.shape[1::-1]
            tensor, shape = self.wrapper.prepare_image(rgb)
            raw = self.wrapper.extract_features(tensor)
            keep = self.mask(raw, shape)
            self.faiss.normalize_L2(raw)
            distances = {ref: bank.search(raw, 1)[0].reshape(shape) / 2 for ref, bank in banks.items()}
        else:
            corners, whole, wh = square_views(path)
            raw = square_features(self.wrapper, [whole])[0].cpu().numpy()
            keep = self.mask(raw, (32, 32))
            q = F.normalize(square_features(self.wrapper, corners), dim=-1).flatten(0, 1)
            distances = {}
            for ref, bank in banks.items():
                d = torch.cat([(1 - (patches @ bank.T).amax(1)).clamp_min(0) for patches in q.split(256)])
                distances[ref] = d.reshape(4, 32, 32).cpu().numpy()
        return distances, keep, wh

    def mask(self, raw, shape):
        np.random.seed(0)
        return self.wrapper.compute_background_mask(raw, shape, threshold=10, masking_type=True).reshape(shape)

    def readout(self, grid, wh, keep):
        if self.part == "2":
            masked = np.where(keep, grid, 0)
            values = masked.ravel()
            # Official mean_top1p sorts the native grid and keeps floor(1%).
            score = np.mean(np.sort(values)[::-1][:max(1, values.size // 100)])
            native = self.utils.dists2map(masked, (wh[1], wh[0], 3))
            return float(score), cv2.resize(native, (448, 448), interpolation=cv2.INTER_LINEAR)
        heat = stitch(grid, wh, keep)
        values = heat.astype(np.float64).ravel()
        n = max(1, values.size // 100)
        return float(np.partition(values, -n)[-n:].mean()), heat


def evaluate_category(args, detector, cat):
    cal, pool, test, labels, masks = load_category_split(args.data_root, cat)
    draws = reference_draws(cat, cal, pool, args.shots, args.seeds, dataset="visa")
    validate_test_split(cat, test, labels, dataset="visa", allow_subset=args.allow_test_subset)
    scope = "smoke" if args.allow_test_subset else "full"
    missing = [p for p, abnormal, mask in zip(test, labels, masks) if abnormal and mask is None]
    if missing:
        raise FileNotFoundError(f"Missing ground-truth mask for {missing[0]}")
    banks = {p: detector.bank(p) for p in sorted({p for refs in draws.values() for p in refs})}
    scores = {cell: [] for cell in draws}
    bins, upper = (65536, 2.0001) if args.part == "2" else (131072, 2.01)
    hist = {cell: PixelHistogram(bins, upper) for cell in draws}
    for i, path in enumerate(cal + test):
        distances, keep, wh = detector.query(path, banks)
        regions = mask_regions(masks[i-len(cal)]) if i >= len(cal) else None
        for cell, refs in draws.items():
            grid = np.minimum.reduce([distances[r] for r in refs])
            score, heat = detector.readout(grid, wh, keep)
            scores[cell].append(score)
            if regions is not None:
                hist[cell].add(heat, *regions)
    rows = []
    for (k, seed), values in scores.items():
        calibration, tests = values[:len(cal)], values[len(cal):]
        rows.append(dict(part=args.part, category=cat, k=k, seed=seed, scope=scope, n_test=len(tests),
                         q95_threshold=float(np.quantile(calibration, .95)),
                         **compute_image_metrics(labels, tests, calibration), **hist[k, seed].metrics()))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("2", "3a"), required=True)
    ap.add_argument("--anomalydino-repo", type=Path, required=True)
    ap.add_argument("--dinov2-repo", type=Path, help="Local DINOv2 source checkout for offline inference")
    ap.add_argument("--weights", type=Path, help="Local official dinov2_vits14_pretrain.pth")
    ap.add_argument("--data-root", type=Path, required=True, help="VisA_pytorch/1cls directory")
    ap.add_argument("--categories", nargs="+", default=CORE)
    ap.add_argument("--shots", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--allow-test-subset", action="store_true",
                    help="Accept an incomplete published test split for a smoke run; marks rows as smoke in the CSV")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cpu-threads", type=int, default=1 if sys.platform == "darwin" else 4,
                    help="CPU threads (default 1 on macOS, 4 elsewhere)")
    ap.add_argument("--output-csv", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    detector = CourseDetector(args)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with torch.inference_mode():
        for cat in args.categories:
            rows.extend(evaluate_category(args, detector, cat))
            print(f"Finished {cat}", flush=True)
    with args.output_csv.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
