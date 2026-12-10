"""Window geometry, view augmentation, and 56x56 grid stitching for LoupeAD."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image


def four_corner_boxes(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """Return four overlapping corner windows spanning 4/7 of width and height."""
    cw = max(1, int(round(width * 4.0 / 7.0)))
    ch = max(1, int(round(height * 4.0 / 7.0)))
    return [
        (0, 0, cw, ch),
        (width - cw, 0, width, ch),
        (0, height - ch, cw, height),
        (width - cw, height - ch, width, height),
    ]


def four_corner_windows(img: Image.Image, size: int = 512) -> list[Image.Image]:
    """Extract and resize the four overlapping corner windows."""
    rgb = img.convert("RGB")
    return [
        rgb.crop(box).resize((size, size), Image.Resampling.BILINEAR)
        for box in four_corner_boxes(*rgb.size)
    ]


def fine_boxes(
    width: int,
    height: int,
    ratio: float = 0.4,
) -> list[tuple[int, int, int, int]]:
    """Return the 3x3 candidate grid of fine-scale crops (40% span by default)."""
    fw = max(1, int(round(width * ratio)))
    fh = max(1, int(round(height * ratio)))
    xs = [0, (width - fw) // 2, width - fw]
    ys = [0, (height - fh) // 2, height - fh]
    return [(x, y, x + fw, y + fh) for y in ys for x in xs]


def fine_centers(width: int, height: int, ratio: float = 0.4) -> np.ndarray:
    """Return normalized (cy, cx) centers in [0, 1]^2 for the 3x3 fine boxes."""
    return np.array(
        [
            [(y0 + y1) / (2.0 * height), (x0 + x1) / (2.0 * width)]
            for x0, y0, x1, y1 in fine_boxes(width, height, ratio=ratio)
        ],
        dtype=np.float64,
    )


def select_peak_fine_index(
    coarse_grid: np.ndarray,
    width: int,
    height: int,
    ratio: float = 0.4,
) -> int:
    """Select the 3x3 fine-crop index closest to the peak cell of coarse_grid."""
    h_grid, w_grid = coarse_grid.shape
    py, px = np.unravel_index(int(np.argmax(coarse_grid)), coarse_grid.shape)
    peak_yx = np.array([(py + 0.5) / h_grid, (px + 0.5) / w_grid], dtype=np.float64)
    centers = fine_centers(width, height, ratio=ratio)
    return int(np.sum((centers - peak_yx) ** 2, axis=1).argmin())


def rotate8(img: Image.Image, *, rotation: str = "pillow_black") -> list[Image.Image]:
    """Build the eight reference views with the specified benchmark rotation."""
    if rotation == "pillow_black":
        return [img.rotate(angle, resample=Image.Resampling.BILINEAR) for angle in range(0, 360, 45)]
    if rotation != "opencv_reflect":
        raise ValueError(f"Unknown reference rotation: {rotation!r}")
    width, height = img.size
    center = (width / 2, height / 2)
    rgb = img.convert("RGB")
    pixels = np.asarray(rgb)
    views = [rgb]
    for angle in range(45, 360, 45):
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            pixels, matrix, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        views.append(Image.fromarray(rotated))
    return views


def stitch_four_windows(dists_4: np.ndarray) -> np.ndarray:
    """Stitch four 32x32 corner distance grids onto a 56x56 canvas.

    Because each corner window spans 4/7 of each image axis, 32 / (4/7) = 56,
    so the four 32x32 grids map onto offsets (0, 0), (0, 24), (24, 0), (24, 24)
    and are averaged in overlapping regions.
    """
    arr = np.asarray(dists_4, dtype=np.float64)
    if arr.shape != (4, 32, 32):
        raise ValueError(f"Expected shape (4, 32, 32), got {arr.shape}")
    canvas = np.zeros((56, 56), dtype=np.float64)
    counts = np.zeros((56, 56), dtype=np.float64)
    offsets = ((0, 0), (0, 24), (24, 0), (24, 24))
    for grid, (oy, ox) in zip(arr, offsets, strict=True):
        canvas[oy : oy + 32, ox : ox + 32] += grid
        counts[oy : oy + 32, ox : ox + 32] += 1.0
    return canvas / np.maximum(counts, 1.0)
