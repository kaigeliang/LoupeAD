"""End-to-end training-free LoupeAD detector (image scoring + RGB-guided localization)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .backbone import EncoderProtocol
from .geometry import (
    fine_boxes,
    four_corner_windows,
    rotate8,
    select_peak_fine_index,
    stitch_four_windows,
)
from .guided_filter import prepare_rgb_guide, render_rgb_guided_map
from .routing import (
    OPERATING_MODES,
    concentration_index,
    foveated_nested_score,
    fuse_scores,
    route_scale_semantic,
    top_mean,
)


@dataclass
class PredictionResult:
    """Outputs of LoupeAD / HiCropRouteDetector.predict() for a single query image."""

    image_score: float
    b_early: float
    b_late: float
    f_fine: float | None
    concentration_g: float
    fine_triggered: bool
    selected_fine_index: int | None
    coarse_early: np.ndarray
    coarse_late: np.ndarray
    anomaly_map: np.ndarray | None = None


@dataclass
class OKNGPrediction:
    """Deployable OK/NG inspection output with 20-normal q95 threshold comparison."""

    image_score: float
    threshold_q95: float
    verdict: str
    ratio: float
    anomaly_map: np.ndarray | None = None


def _open_rgb(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as img:
        return img.convert("RGB")


def _distance_to_banks(query: torch.Tensor, banks: torch.Tensor) -> np.ndarray:
    """For each reference bank, return exact 1-NN distances for the query tokens."""
    query = query.to(device=banks.device, dtype=banks.dtype)
    distances = []
    # Bound the similarity matrix size independently of the total reference count.
    for group in banks.split(4):
        bank_t = group.transpose(1, 2)
        chunks = []
        for part in query.split(512):
            # Honor the bank precision even when a caller wraps prediction in autocast.
            with torch.autocast(device_type=banks.device.type, enabled=False):
                similarities = torch.bmm(part.expand(len(group), -1, -1), bank_t)
            chunks.append((1 - similarities.amax(dim=-1)).clamp_min_(0))
        distances.append(torch.cat(chunks, dim=-1))
    return torch.cat(distances).float().cpu().numpy()


class LoupeADDetector:
    """Training-free, single-backbone LoupeAD anomaly detector and localizer.

    Paper operating points:
      - `foveated` (default): full LoupeAD with 104K views for K references, one
        extra foveal query crop, and the nested geometric score from Eq. (3).
      - `fast` (alias `direct`): LoupeAD-Fast with 32K views, a single four-window
        query pass, and the block-10 tail score.

    Both share the same 448x448 RGB-guided map from blocks 10 and 12.

    Legacy ablations:
      - `fixed_0.25`:         fixed geometric fusion b_early^0.75 * f_fine^0.25
      - `conc_zoom`:          concentration-gated fine crop (gamma_f=0.50, gamma_l=0)
      - `hicrop_route`:       symmetric scale-semantic routing (gamma_f=0.50, gamma_l=0.25)
      - `hicrop_route_l015`:  symmetric routing with gamma_l=0.15
      - `hicrop_route_hinge`: continuous hinge routing (gamma_f=0.50, gamma_l=0.25, tau=0.30)
                              which skips the 5th ViT forward pass whenever g(C) <= tau.
    """

    def __init__(
        self,
        encoder: EncoderProtocol,
        mode: str = "foveated",
        gamma_f: float | None = None,
        gamma_l: float | None = None,
        tau: float | None = None,
        window_size: int = 512,
        fine_ratio: float = 0.4,
        fine_top_views: int = 4,
        use_rgb_guide: bool = True,
        output_size: int = 448,
        batch_size: int = 16,
        rotation: str = "pillow_black",
    ):
        if mode not in OPERATING_MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose from {sorted(OPERATING_MODES)}")
        cfg = OPERATING_MODES[mode]
        self.encoder = encoder
        self.mode = mode
        self.gamma_f = float(cfg["gamma_f"] if gamma_f is None else gamma_f)
        self.gamma_l = float(cfg["gamma_l"] if gamma_l is None else gamma_l)
        self.tau = float(cfg["tau"] if tau is None else tau)
        self.fixed_fine = bool(cfg["fixed_fine"])
        self.window_size = int(window_size)
        self.fine_ratio = float(fine_ratio)
        self.fine_top_views = int(fine_top_views)
        self.use_rgb_guide = bool(use_rgb_guide)
        self.output_size = int(output_size)
        self.batch_size = int(batch_size)
        self.rotation = rotation

        self._coarse_early_bank: torch.Tensor | None = None
        self._coarse_late_bank: torch.Tensor | None = None
        self._fine_banks: torch.Tensor | None = None
        self._fine_summaries: list[torch.Tensor] = []
        self._reference_sets: list[np.ndarray] = []

    @property
    def needs_fine_bank(self) -> bool:
        return self.fixed_fine or self.gamma_f > 0.0

    def _fine_window(self, image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
        return image.crop(box).resize(
            (self.window_size, self.window_size), Image.Resampling.BILINEAR
        )

    def fit(self, reference_images: Sequence[Image.Image | str | Path]) -> LoupeADDetector:
        """Index K normal reference images (zero gradient updates, zero training)."""
        if not reference_images:
            raise ValueError("fit() requires at least one normal reference image")
        return self.fit_episodes(reference_images, [range(len(reference_images))])

    @torch.inference_mode()
    def fit_episodes(
        self,
        reference_images: Sequence[Image.Image | str | Path],
        reference_sets: Sequence[Sequence[int]],
    ) -> LoupeADDetector:
        """Encode unique references once for multiple frozen draws of the same category."""
        sets = [np.asarray(indices, dtype=np.intp) for indices in reference_sets]
        for indices in sets:
            if (
                indices.ndim != 1
                or not 0 < indices.size <= len(reference_images)
                or len(np.unique(indices)) != len(indices)
                or indices.min() < 0
                or indices.max() >= len(reference_images)
            ):
                raise ValueError("Every draw must contain distinct, valid reference indices")
        if not sets:
            raise ValueError("At least one reference draw is required")

        device = self.encoder.device
        mixed_cuda = device.type == "cuda" and getattr(self.encoder, "precision", "mixed") == "mixed"
        dtype = torch.float16 if mixed_cuda else torch.float32
        early_banks, late_banks, fine_banks, fine_summaries = [], [], [], []
        for item in reference_images:
            img = _open_rgb(item)
            views = [rot for win in four_corner_windows(img, self.window_size)
                     for rot in rotate8(win, rotation=self.rotation)]
            early, late = self.encoder.encode_early_late(views, batch_size=self.batch_size)
            early_banks.append(early.flatten(0, 1).to(device=device, dtype=dtype))
            late_banks.append(late.flatten(0, 1).to(device=device, dtype=dtype))
            if self.needs_fine_bank:
                boxes = fine_boxes(*img.size, ratio=self.fine_ratio)
                views = [rot for box in boxes
                         for rot in rotate8(self._fine_window(img, box), rotation=self.rotation)]
                fine, _ = self.encoder.encode_early_late(views, batch_size=self.batch_size)
                fine_summaries.append(F.normalize(fine.mean(dim=1), dim=-1))
                fine_banks.append(fine.to(device=device, dtype=dtype))

        early = torch.stack(early_banks)
        del early_banks
        late = torch.stack(late_banks)
        del late_banks
        fine = torch.stack(fine_banks) if fine_banks else None
        self._coarse_early_bank = early
        self._coarse_late_bank = late
        self._fine_banks = fine
        self._fine_summaries = fine_summaries
        self._reference_sets = sets
        return self

    def _fine_distances(self, fine_image: Image.Image) -> np.ndarray:
        assert self._fine_banks is not None
        query, _ = self.encoder.encode_early_late([fine_image], batch_size=1)
        tokens = query[0]
        summary = F.normalize(tokens.mean(dim=0, keepdim=True), dim=-1)
        views = torch.cat([
            (summary @ ref_summary.T).topk(min(self.fine_top_views, len(ref_summary)), dim=-1).indices
            for ref_summary in self._fine_summaries
        ]).to(self._fine_banks.device)
        indices = torch.arange(len(views), device=views.device)[:, None]
        banks = self._fine_banks[indices, views].flatten(1, 2)
        return _distance_to_banks(tokens, banks)

    def _image_score(self, early: float, late: float, fine: float | None, g: float) -> float:
        if self.fixed_fine:
            assert fine is not None
            return float(fuse_scores(early, fine, self.gamma_f))
        if self.gamma_f == self.gamma_l == 0.0:
            return early
        if self.mode == "foveated" and (self.gamma_f, self.gamma_l, self.tau) == (0.50, 0.25, 0.0):
            assert fine is not None
            return float(foveated_nested_score(early, fine, late, g))
        return float(route_scale_semantic(
            early, early if fine is None else fine, late, g,
            gamma_f=self.gamma_f, gamma_l=self.gamma_l, tau=self.tau,
        ))

    def predict(
        self,
        query_image: Image.Image | str | Path,
        return_map: bool = True,
    ) -> PredictionResult:
        """Score a single query using the draw indexed by fit()."""
        if len(self._reference_sets) > 1:
            raise RuntimeError("Use predict_episodes() after indexing multiple draws")
        return self.predict_episodes(query_image, return_map=return_map)[0]

    @torch.inference_mode()
    def predict_episodes(
        self,
        query_image: Image.Image | str | Path,
        return_map: bool = True,
    ) -> list[PredictionResult]:
        """Score each draw using shared encodes of the same query windows."""
        if self._coarse_early_bank is None or self._coarse_late_bank is None:
            raise RuntimeError("Call fit(reference_images) before predict()")
        img = _open_rgb(query_image)
        views = four_corner_windows(img, size=self.window_size)
        early, late = self.encoder.encode_early_late(views, batch_size=4)
        if early.shape[1] != 1024:
            raise ValueError(f"Expected 1024 patch tokens per 512px window, got {early.shape[1]}")
        de = _distance_to_banks(early.flatten(0, 1), self._coarse_early_bank)
        dl = _distance_to_banks(late.flatten(0, 1), self._coarse_late_bank)
        guide = prepare_rgb_guide(img, self.output_size) if return_map and self.use_rgb_guide else None
        boxes = fine_boxes(*img.size, ratio=self.fine_ratio)
        fine_by_window: dict[int, np.ndarray] = {}

        predictions = []
        for indices in self._reference_sets:
            coarse_early = stitch_four_windows(de[indices].min(axis=0).reshape(4, 32, 32))
            coarse_late = stitch_four_windows(dl[indices].min(axis=0).reshape(4, 32, 32))
            b_early, b_late = top_mean(coarse_early, 31), top_mean(coarse_late, 31)
            g = concentration_index(coarse_early)
            trigger = self.fixed_fine or (self.gamma_f > 0 and (self.tau == 0 or g > self.tau))
            fine, selected = None, None
            if trigger:
                selected = select_peak_fine_index(coarse_early, *img.size, ratio=self.fine_ratio)
                if selected not in fine_by_window:
                    fine_by_window[selected] = self._fine_distances(self._fine_window(img, boxes[selected]))
                fine = top_mean(fine_by_window[selected][indices].min(axis=0), 10)

            anomaly_map = None
            if guide is not None:
                anomaly_map = render_rgb_guided_map(
                    img, coarse_early, coarse_late, output_size=self.output_size, guide=guide
                )
            elif return_map:
                avg = 0.5 * (coarse_early + coarse_late).astype(np.float32)
                anomaly_map = cv2.resize(
                    avg, (self.output_size, self.output_size), interpolation=cv2.INTER_LINEAR
                )
            predictions.append(PredictionResult(
                image_score=self._image_score(b_early, b_late, fine, g),
                b_early=b_early,
                b_late=b_late,
                f_fine=fine,
                concentration_g=g,
                fine_triggered=trigger,
                selected_fine_index=selected,
                coarse_early=coarse_early,
                coarse_late=coarse_late,
                anomaly_map=anomaly_map,
            ))
        return predictions

    def calibrate_q95(
        self,
        calibration_images: Sequence[Image.Image | str | Path],
    ) -> float:
        """Compute linear-interpolated 95th percentile q95 threshold on held-out normal images."""
        if not calibration_images:
            raise ValueError("calibrate_q95() requires at least one held-out normal image")
        scores = [float(self.predict(im, return_map=False).image_score) for im in calibration_images]
        return float(np.quantile(np.asarray(scores, dtype=np.float64), 0.95, method="linear"))

    def predict_ok_ng(
        self,
        query_image: Image.Image | str | Path,
        threshold_q95: float,
        return_map: bool = True,
    ) -> OKNGPrediction:
        """Score a query and classify OK vs. NG against the calibrated q95 threshold."""
        res = self.predict(query_image, return_map=return_map)
        thr = float(threshold_q95)
        verdict = "NG" if res.image_score > thr else "OK"
        ratio = float(res.image_score / max(thr, 1e-8))
        return OKNGPrediction(
            image_score=float(res.image_score),
            threshold_q95=thr,
            verdict=verdict,
            ratio=ratio,
            anomaly_map=res.anomaly_map,
        )


HiCropRouteDetector = LoupeADDetector
