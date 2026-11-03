"""Input-pixel reflection geometry for the frozen common448 reference rotations.

This audits the 14x14 input footprint, not the transformer receptive field.
An interior token can still depend on reflected pixels through self-attention.
No image contents or model features are needed. Do not clip/edit source data.
"""
from typing import Mapping

import cv2
import numpy as np

ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)


def affine_matrices(angle: float, image_size: int = 448):
    """Exact legacy center is (W/2,H/2), NOT ((W-1)/2,(H-1)/2)."""
    if image_size < 1:
        raise ValueError("image_size must be positive")
    forward = cv2.getRotationMatrix2D((image_size / 2, image_size / 2), angle, 1.0)
    return forward, cv2.invertAffineTransform(forward)


def outside_weight_map(angle: float, image_size: int = 448) -> np.ndarray:
    """Fraction of each output pixel's actual OpenCV interpolation weight outside.

    The baseline uses INTER_LINEAR + BORDER_DEFAULT (= REFLECT_101). Warp the
    original-domain indicator with the SAME transform and INTER_LINEAR but
    BORDER_CONSTANT=0. Its complement gives the weights that reflection would
    redirect to inside pixels. It preserves OpenCV's interpolation quantization.
    """
    matrix, _ = affine_matrices(angle, image_size)
    validity = cv2.warpAffine(np.ones((image_size, image_size), np.float64), matrix,
                             (image_size, image_size), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    outside = 1.0 - validity
    if not np.isfinite(outside).all() or np.any((outside < 0) | (outside > 1)):
        raise ValueError("Unexpected interpolation weight outside [0,1]")
    return outside


def ideal_outside_weight(source_xy: np.ndarray, image_size: int = 448) -> np.ndarray:
    """Unquantized bilinear outside weight at continuous SOURCE pixel coordinates.

    Pixel centers span [0,W-1]; cell extent spans [-.5,W-.5]. A point may be
    inside the latter while still requiring extrapolation for bilinear sampling.
    This continuous-center diagnostic is not an exact OpenCV sampled-pixel mask.
    """
    xy = np.asarray(source_xy, dtype=np.float64)
    if xy.shape[-1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite (...,2) source coordinates")
    axis_validity = np.clip(xy + 1.0, 0, 1) * np.clip(image_size - xy, 0, 1)
    return 1.0 - axis_validity[..., 0] * axis_validity[..., 1]


def reference_token_geometry(image_size: int = 448, patch_size: int = 14,
                             angles=ANGLES) -> dict[str, np.ndarray]:
    """Return arrays indexed by rotation*grid**2 + patch_row*grid + patch_col.

    Default arrays have length 8192. Pixel affected_fraction counts nonzero
    external sampling weights; outside_weight_mean also reflects partial mixing.
    The token center is the mean of its integer pixel centers, i.e. +6.5 for 14.
    """
    if patch_size < 1 or image_size % patch_size or not angles:
        raise ValueError("Need positive patch_size dividing image_size and nonempty angles")
    grid = image_size // patch_size
    row, col = np.indices((grid, grid))
    center = np.stack((col * patch_size + (patch_size - 1) / 2,
                       row * patch_size + (patch_size - 1) / 2), axis=-1).astype(np.float64)
    blocks = []
    for rotation, angle in enumerate(angles):
        _, inverse = affine_matrices(angle, image_size)
        src = cv2.transform(center, inverse)
        weight = outside_weight_map(angle, image_size)
        shaped = weight.reshape(grid, patch_size, grid, patch_size)
        count = np.count_nonzero(shaped > 0, axis=(1, 3))
        d = {"rotation_index": np.full(row.shape, rotation, np.int64),
             "angle_degrees": np.full(row.shape, angle, np.float64),
             "patch_row": row, "patch_col": col,
             "center_destination_x": center[..., 0], "center_destination_y": center[..., 1],
             "center_source_x": src[..., 0], "center_source_y": src[..., 1],
             "center_inside_pixel_center_hull": np.all((src >= 0) & (src <= image_size - 1), axis=-1),
             "center_inside_image_extent": np.all((src >= -.5) & (src <= image_size - .5), axis=-1),
             "center_outside_weight_ideal": ideal_outside_weight(src, image_size),
             "outside_any": count > 0, "outside_pixel_count": count,
             "outside_pixel_fraction": count / (patch_size * patch_size),
             "outside_weight_mean": shaped.mean(axis=(1, 3)),
             "outside_weight_max": shaped.max(axis=(1, 3))}
        blocks.append({k: np.asarray(v).ravel() for k, v in d.items()})
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def lookup_geometry(indices, geometry: Mapping[str, np.ndarray]):
    """Vectorized lookup; scalar input gives scalar fields, arbitrary shape retained."""
    idx = np.asarray(indices)
    if not np.issubdtype(idx.dtype, np.integer):
        raise ValueError("Reference indices must be integers")
    n = len(geometry["rotation_index"])
    if np.any((idx < 0) | (idx >= n)):
        raise ValueError("Reference index outside rotation/patch table")
    return {k: v[idx] for k, v in geometry.items()}
