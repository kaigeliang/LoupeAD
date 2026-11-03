"""Fixed interventions and frozen-feature controls for defect-composition probes.

This module contains no experiment loop, sample selection from model scores,
fitting, downloading, or dataset access. Images are already-resized 448-square
RGB float32 arrays in [0, 1]. A normal-source paste is an intervention, not a
guarantee that the resulting image is benign.
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

IMAGE_SIDE = 448
PATCH_SIDE = 14
GRID_SIDE = IMAGE_SIDE // PATCH_SIDE
CENTERS = ((112, 112), (112, 336), (336, 112), (336, 336))
Box = tuple[int, int, int, int]


def _rgb(rgb: np.ndarray) -> np.ndarray:
    image = np.asarray(rgb)
    if image.shape != (IMAGE_SIDE, IMAGE_SIDE, 3) or image.dtype != np.float32:
        raise ValueError("RGB must have shape (448, 448, 3) and dtype float32")
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError("RGB must be finite and in [0, 1]")
    return image


def _box(box: Sequence[int]) -> Box:
    if len(box) != 4 or any(not isinstance(v, (int, np.integer)) for v in box):
        raise ValueError("box must contain integer (y0, x0, y1, x1)")
    y0, x0, y1, x1 = map(int, box)
    if not (0 <= y0 < y1 <= IMAGE_SIDE and 0 <= x0 < x1 <= IMAGE_SIDE):
        raise ValueError("box is empty or outside the 448-square image")
    return y0, x0, y1, x1


def candidate_boxes(side: int) -> tuple[Box, ...]:
    """Return fixed center-order boxes; both 28 and 56 are patch-aligned."""
    if side not in (28, 56):
        raise ValueError("candidate side must be 28 or 56")
    half = side // 2
    return tuple((y - half, x - half, y + half, x + half) for y, x in CENTERS)


def _rank_boxes(image: np.ndarray, boxes: Sequence[Box]) -> list[Box]:
    # RGB standard deviation pools all spatial/channel values; ties use the
    # original candidate index. This sees original pixels, never model scores.
    ranked = sorted(enumerate(boxes), key=lambda item: (
        -float(np.std(image[item[1][0]:item[1][2], item[1][1]:item[1][3]],
                      dtype=np.float64)), item[0]))
    return [box for _, box in ranked]


def choose_a_box(rgb: np.ndarray) -> Box:
    """Choose the highest-RGB-std fixed 28-square box, breaking ties by index."""
    return _rank_boxes(_rgb(rgb), candidate_boxes(28))[0]


def boxes_separated(a_box: Sequence[int], b_box: Sequence[int], gap: int = 56) -> bool:
    """Whether B is disjoint from A's axis-aligned expansion by ``gap``."""
    a = _box(a_box)
    b = _box(b_box)
    if not isinstance(gap, (int, np.integer)) or gap < 0:
        raise ValueError("gap must be a nonnegative integer")
    return bool(b[2] <= a[0] - gap or b[0] >= a[2] + gap
                or b[3] <= a[1] - gap or b[1] >= a[3] + gap)


def choose_b_box(
    rgb: np.ndarray,
    a_box: Sequence[int] | None = None,
    gt_mask: np.ndarray | None = None,
    gap: int = 56,
) -> Box | None:
    """Select the first eligible 56-square box in original RGB-std order.

    With native GT, reject any B intersecting its square dilation of radius
    ``gap``. Testing the expanded B against the original mask is exactly the
    equivalent binary intersection test, without constructing a dilated mask.
    ``a_box=None`` protects only the actual GT, without replacing dispersed
    defects by their enclosing rectangle. Supply at least one protection.
    ``None`` denotes no eligible location; it is not silently replaced.
    """
    image = _rgb(rgb)
    if a_box is not None:
        _box(a_box)
    elif gt_mask is None:
        raise ValueError("B selection requires an A box or a GT mask")
    if not isinstance(gap, (int, np.integer)) or gap < 0:
        raise ValueError("gap must be a nonnegative integer")
    if gt_mask is not None:
        mask = np.asarray(gt_mask)
        if mask.shape != (IMAGE_SIDE, IMAGE_SIDE) or not np.isfinite(mask).all():
            raise ValueError("GT mask must be a finite (448, 448) array")
        mask = mask != 0
    else:
        mask = None
    for box in _rank_boxes(image, candidate_boxes(56)):
        if a_box is not None and not boxes_separated(a_box, box, gap):
            continue
        y0, x0, y1, x1 = box
        if mask is not None and mask[max(0, y0-gap):min(IMAGE_SIDE, y1+gap),
                                    max(0, x0-gap):min(IMAGE_SIDE, x1+gap)].any():
            continue
        return box
    return None


def make_patch_edit(
    rgb: np.ndarray,
    box: Sequence[int],
    kind: str = "checker",
    amplitude: float | Sequence[float] = 0.20,
    donor: np.ndarray | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Return a new image and RMS RGB change *inside* the supplied box.

    ``checker`` uses spatial 4x4-pixel squares with shared RGB signs;
    ``noise`` uses independent Rademacher signs per pixel and channel;
    ``color`` adds the supplied three-channel offset; ``normal_source`` copies
    the same-coordinate donor box without rescaling or intensity adjustment.
    Only modified pixels are clipped. All pixels outside the box retain their
    original bytes. No input or global random state is modified.
    """
    image = _rgb(rgb)
    y0, x0, y1, x1 = _box(box)
    source = image[y0:y1, x0:x1]
    if kind == "normal_source":
        if donor is None:
            raise ValueError("normal_source requires a same-size donor image")
        replacement = _rgb(donor)[y0:y1, x0:x1].copy()
    elif kind in ("checker", "noise", "color"):
        strength = np.asarray(amplitude, dtype=np.float32)
        if not np.isfinite(strength).all():
            raise ValueError("amplitude must be finite")
        if kind == "color":
            if strength.shape != (3,):
                raise ValueError("color amplitude must be a three-channel offset")
            change = strength
        else:
            if strength.shape != () or float(strength) < 0:
                raise ValueError("checker/noise amplitude must be a nonnegative scalar")
            if kind == "checker":
                yy, xx = np.indices(source.shape[:2])
                signs = 1 - 2 * ((yy // 4 + xx // 4) % 2)
                change = signs.astype(np.float32)[..., None] * strength
            else:
                rng = np.random.default_rng(seed)
                signs = rng.integers(0, 2, size=source.shape, dtype=np.int8) * 2 - 1
                change = signs.astype(np.float32) * strength
        replacement = np.clip(source + change, 0.0, 1.0).astype(np.float32)
    else:
        raise ValueError(f"unknown edit kind: {kind}")
    edited = image.copy()
    edited[y0:y1, x0:x1] = replacement
    difference = replacement.astype(np.float64) - source.astype(np.float64)
    energy = float(np.sqrt(np.mean(difference * difference)))
    return edited, energy


def _features(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("features must be a nonempty finite matrix")
    return values


def normalize(features: np.ndarray) -> np.ndarray:
    """L2-normalize rows in float32, rejecting undefined zero-vector cosine."""
    values = _features(features)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("cosine similarity requires finite, nonzero feature norms")
    return values / norms


def cosine_1nn(
    features: np.ndarray,
    bank: np.ndarray,
    chunk_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact normalized cosine 1NN, returning 1-cosine and bank row indices.

    Query chunking does not approximate the bank. Equal similarities choose
    the lowest bank index. No per-image score normalization is applied.
    """
    query = normalize(features)
    reference = normalize(bank)
    if query.shape[1] != reference.shape[1]:
        raise ValueError("query and bank feature dimensions differ")
    if not isinstance(chunk_size, (int, np.integer)) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    scores = np.empty(len(query), dtype=np.float32)
    indices = np.empty(len(query), dtype=np.int64)
    for start in range(0, len(query), chunk_size):
        stop = min(start + chunk_size, len(query))
        similarity = query[start:stop] @ reference.T
        idx = np.argmax(similarity, axis=1)
        indices[start:stop] = idx
        scores[start:stop] = 1.0 - np.clip(similarity[np.arange(stop-start), idx], -1.0, 1.0)
    return scores, indices


def fixed_anchor_cosine(
    features: np.ndarray,
    bank: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Score each query against a caller-frozen bank index, with no rematching."""
    query = normalize(features)
    reference = normalize(bank)
    anchors = np.asarray(indices)
    if query.shape[1] != reference.shape[1]:
        raise ValueError("query and bank feature dimensions differ")
    if (anchors.shape != (len(query),) or not np.issubdtype(anchors.dtype, np.integer)
            or np.any(anchors < 0) or np.any(anchors >= len(reference))):
        raise ValueError("anchor indices must be one valid bank integer per query")
    similarities = np.sum(query * reference[anchors], axis=1, dtype=np.float32)
    return (1.0 - np.clip(similarities, -1.0, 1.0)).astype(np.float32)


def additive_null(f0: np.ndarray, fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    """Return FA+FB-F0 before explicit L2 normalization or nearest matching."""
    baseline, a, b = map(_features, (f0, fa, fb))
    if not (baseline.shape == a.shape == b.shape):
        raise ValueError("additive-null features must have identical shapes")
    result = a + b - baseline
    if not np.isfinite(result).all():
        raise ValueError("additive-null arithmetic produced nonfinite features")
    return result.astype(np.float32)


class OfflineDINOv2:
    """Offline float32 DINOv2 ViT-S/14 extractor with strict local weights.

    ``source_dir`` is the checkout root containing the ``dinov2`` package.
    The caller owns source/weight hashes and the device choice. There is no
    resizing, augmentation, download, autocast, or fallback to another model.
    Returned x_norm_patchtokens have shape (1024, 384), before readout L2.
    """

    def __init__(self, source_dir: str | Path, weights: str | Path, device: str = "cpu"):
        source = Path(source_dir).resolve(strict=True)
        weight_path = Path(weights).resolve(strict=True)
        if not (source / "dinov2" / "hub" / "backbones.py").is_file():
            raise ValueError("source_dir must contain dinov2/hub/backbones.py")
        if not weight_path.is_file():
            raise ValueError("weights must be a local file")
        os.environ["XFORMERS_DISABLED"] = "1"
        sys.path.insert(0, str(source))
        try:
            backbones = importlib.import_module("dinov2.hub.backbones")
        finally:
            sys.path.pop(0)
        if not Path(backbones.__file__).resolve().is_relative_to(source):
            raise RuntimeError("an already-imported dinov2 uses a different source checkout")
        import torch

        self.device = torch.device(device)
        self.model = backbones.dinov2_vits14(pretrained=False)
        state = torch.load(weight_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model = self.model.to(device=self.device, dtype=torch.float32).eval()
        self.model.requires_grad_(False)

    def extract(self, rgb: np.ndarray) -> np.ndarray:
        """Extract one image, using standard ImageNet RGB normalization."""
        import torch

        image = _rgb(rgb)
        pixels = np.ascontiguousarray(image.transpose(2, 0, 1))
        tensor = torch.from_numpy(pixels).unsqueeze(0).to(self.device, dtype=torch.float32)
        mean = tensor.new_tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
        std = tensor.new_tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
        with torch.inference_mode():
            features = self.model.forward_features((tensor - mean) / std)["x_norm_patchtokens"]
        result = features[0].detach().to(device="cpu", dtype=torch.float32).numpy().copy()
        if result.shape != (GRID_SIDE * GRID_SIDE, 384) or not np.isfinite(result).all():
            raise RuntimeError("unexpected or nonfinite DINOv2 ViT-S/14 patch features")
        return result
