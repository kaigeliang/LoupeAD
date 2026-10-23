"""Frozen crop6 geometry and official foreground support; no model construction.

All views share one perturbation in original image coordinates. The source pin
below is the existing AnomalyDINO backbones.py file, not an edited approximation.
"""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

BACKBONES_SHA256 = '2eabacad58f9fa2295afac29120d27a3143c25fb95e0293fcc3542e4905f6540'
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')


def shift_offsets(w, h):
    """Python round, including ties-to-even; return exact original-space pixels."""
    if not isinstance(w, (int, np.integer)) or not isinstance(h, (int, np.integer)) or w < 1 or h < 1:
        raise ValueError('Positive integer source dimensions required')
    return round(12 * int(w) / 448), round(-8 * int(h) / 448)


def boxes(w, h):
    """Exact pilot box order: top-left, top-right, bottom-left, bottom-right."""
    shift_offsets(w, h)
    cw, ch = round(4 * int(w) / 7), round(4 * int(h) / 7)
    if min(cw, ch) < 1:
        raise ValueError('Source too small for fixed crop geometry')
    return [(x, y, x + cw, y + ch) for y in (0, h - ch) for x in (0, w - cw)]


def canvas_boxes(w, h):
    return [tuple(round(v * 448 / (w if i % 2 == 0 else h)) for i, v in enumerate(b)) for b in boxes(w, h)]


def stress_rgb(rgb, condition):
    """Perturb a uint8 original RGB array without mutating the input."""
    a = np.asarray(rgb)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3 or min(a.shape[:2]) < 1:
        raise ValueError('Expected nonempty HxWx3 uint8 RGB')
    if condition == 'clean':
        return a.copy()
    if condition in ('dim_070', 'bright_130'):
        factor = .7 if condition == 'dim_070' else 1.3
        return np.clip(np.rint(a.astype(np.float64) * factor), 0, 255).astype(np.uint8)
    if condition == 'shift_12_m8':
        h, w = a.shape[:2]
        dx, dy = shift_offsets(w, h)
        transform = np.asarray([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
        return cv2.warpAffine(a, transform, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    raise ValueError('Unknown condition: ' + str(condition))


def load_views(root, image, condition='clean'):
    """Return whole448, high[4], low[4], (original width, original height)."""
    with Image.open(Path(root) / 'assets/rgb' / image) as source:
        original = np.asarray(source.convert('RGB'))
    h, w = original.shape[:2]
    stressed = Image.fromarray(stress_rgb(original, condition))
    whole_image = stressed.resize((448, 448), Image.Resampling.BILINEAR)
    low_source = whole_image.resize((w, h), Image.Resampling.BILINEAR)
    high = [np.asarray(stressed.crop(b).resize((448, 448), Image.Resampling.BILINEAR)) for b in boxes(w, h)]
    low = [np.asarray(low_source.crop(b).resize((448, 448), Image.Resampling.BILINEAR)) for b in boxes(w, h)]
    return np.asarray(whole_image), high, low, (w, h)


@lru_cache(maxsize=4)
def _official_wrapper(source_path):
    source = Path(source_path)
    if hashlib.sha256(source.read_bytes()).hexdigest() != BACKBONES_SHA256:
        raise ValueError('Pinned AnomalyDINO backbones.py SHA256 mismatch')
    spec = importlib.util.spec_from_file_location('_crop6_pinned_anomalydino_backbones', source)
    if spec is None or spec.loader is None:
        raise ValueError('Could not load pinned backbone source')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Bypass __init__/load_model: no pretrained weights, encoder, or device move.
    return module.DINOv2Wrapper.__new__(module.DINOv2Wrapper)


def foreground_mask(raw_features, backbone_path):
    """Exact official mask on raw (not L2-normalized) whole448 features."""
    features = np.asarray(raw_features)
    if features.shape != (1024, 384) or not np.issubdtype(features.dtype, np.floating) or not np.isfinite(features).all():
        raise ValueError('Expected finite raw1024x384 floating-point features')
    wrapper = _official_wrapper(str(Path(backbone_path).resolve()))
    state = np.random.get_state()
    try:
        np.random.seed(0)
        keep = wrapper.compute_background_mask(features, (32, 32), threshold=10, masking_type=True)
    finally:
        np.random.set_state(state)
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != (1024,):
        raise ValueError('Official mask returned unexpected shape')
    return keep.reshape(32, 32)
