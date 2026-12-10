"""Training-free RGB-guided defect localization filter (r=8, eps=0.04^2)."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def _mean_filter(x: np.ndarray, radius: int = 8) -> np.ndarray:
    ksize = 2 * radius + 1
    return cv2.boxFilter(
        np.asarray(x, dtype=np.float32),
        cv2.CV_32F,
        (ksize, ksize),
        normalize=True,
        borderType=cv2.BORDER_REFLECT,
    )


class FastColorGuide:
    """Vectorized 3-channel RGB guided filter with exact 3x3 symmetric inverse.

    Matches the paper setting: radius r=8 (17x17 box filter, BORDER_REFLECT)
    and diagonal covariance regularizer eps=0.04^2 for RGB values in [0, 1].
    """

    def __init__(self, rgb: np.ndarray, radius: int = 8, eps: float = 0.04**2):
        arr = np.asarray(rgb, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
        if arr.max() > 1.0:
            arr = arr / 255.0
        self.radius = radius
        self.eps = float(eps)
        self.rgb = arr
        self.mean = _mean_filter(self.rgb, radius=radius)

        def covariance(i: int, j: int) -> np.ndarray:
            entry = (
                _mean_filter(self.rgb[:, :, i] * self.rgb[:, :, j], radius=radius)
                - self.mean[:, :, i] * self.mean[:, :, j]
            )
            if i == j:
                entry = entry + self.eps
            return entry.astype(np.float64)

        a, b, c = (covariance(0, i) for i in range(3))
        d, e, f = covariance(1, 1), covariance(1, 2), covariance(2, 2)
        aa, ab, ac = d * f - e * e, c * e - b * f, b * e - c * d
        bb, bc, cc = a * f - c * c, b * c - a * e, a * d - b * b
        determinant = a * aa + b * ab + c * ac
        if not np.all(determinant > 0):
            raise ValueError("Expected a positive definite regularized RGB covariance")
        self.inverse = np.empty((*a.shape, 3, 3), dtype=np.float32)
        for (i, j), val in zip(
            ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)),
            (aa, ab, ac, bb, bc, cc),
            strict=True,
        ):
            self.inverse[:, :, i, j] = val / determinant
            if i != j:
                self.inverse[:, :, j, i] = self.inverse[:, :, i, j]

    def project(self, signal: np.ndarray) -> np.ndarray:
        """Filter a 2D anomaly distance map using the RGB guidance image."""
        sig = np.asarray(signal, dtype=np.float32)
        if sig.shape != self.rgb.shape[:2]:
            raise ValueError(
                f"Signal shape {sig.shape} must match RGB spatial shape {self.rgb.shape[:2]}"
            )
        avg = _mean_filter(sig, radius=self.radius)
        cross = (
            _mean_filter(self.rgb * sig[:, :, None], radius=self.radius)
            - self.mean * avg[:, :, None]
        )
        coeff = np.einsum("...ij,...j->...i", self.inverse, cross, optimize=False)
        bias = avg - (coeff * self.mean).sum(axis=-1)
        pred = (_mean_filter(coeff, radius=self.radius) * self.rgb).sum(axis=-1) + _mean_filter(
            bias, radius=self.radius
        )
        return np.clip(pred, 0.0, 2.0)


def prepare_rgb_guide(
    query_rgb: Image.Image | np.ndarray,
    output_size: int = 448,
    radius: int = 8,
    eps: float = 0.04**2,
) -> FastColorGuide:
    """Prepare the RGB covariance once for all draws of the same query."""
    if isinstance(query_rgb, Image.Image):
        rgb_resized = np.asarray(
            query_rgb.convert("RGB").resize((output_size, output_size), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
    else:
        rgb_arr = np.asarray(query_rgb)
        if rgb_arr.shape[:2] != (output_size, output_size):
            rgb_resized = cv2.resize(
                rgb_arr, (output_size, output_size), interpolation=cv2.INTER_LINEAR
            )
        else:
            rgb_resized = rgb_arr

    return FastColorGuide(rgb_resized, radius=radius, eps=eps)


def render_rgb_guided_map(
    query_rgb: Image.Image | np.ndarray,
    coarse_early: np.ndarray,
    coarse_late: np.ndarray,
    output_size: int = 448,
    radius: int = 8,
    eps: float = 0.04**2,
    *,
    guide: FastColorGuide | None = None,
) -> np.ndarray:
    """Produce the 448x448 single-backbone RGB-guided pixel anomaly map.

    Averages the third-to-last and final-layer stitched 56x56 distance grids,
    upsamples via nearest neighbor to output_size x output_size, and applies
    FastColorGuide using the resized query RGB photograph.
    """
    avg_grid = 0.5 * (
        np.asarray(coarse_early, dtype=np.float32) + np.asarray(coarse_late, dtype=np.float32)
    )
    signal = cv2.resize(avg_grid, (output_size, output_size), interpolation=cv2.INTER_NEAREST)
    if guide is None:
        guide = prepare_rgb_guide(query_rgb, output_size, radius, eps)
    return guide.project(signal)
