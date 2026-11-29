"""LoupeAD: View-Compatible Four-Window Retrieval for Training-Free Few-Shot Anomaly Detection.

Also retains the multi-stage routed ablation module (`HiCropRouteDetector` alias) for Section 5.3 comparisons.
"""
from __future__ import annotations

from .backbone import DINOv3Backbone, EncoderProtocol
from .detector import HiCropRouteDetector, LoupeADDetector, OKNGPrediction, PredictionResult
from .geometry import (
    fine_boxes,
    fine_centers,
    four_corner_boxes,
    four_corner_windows,
    rotate8,
    select_peak_fine_index,
    stitch_four_windows,
)
from .guided_filter import FastColorGuide, render_rgb_guided_map
from .metrics import bootstrap_ci, compute_image_metrics, compute_pixel_ap, compute_pixel_metrics
from .routing import (
    OPERATING_MODES,
    adaptive_zoom_weight,
    concentration_index,
    fuse_scores,
    route_scale_semantic,
    should_zoom,
    top_mean,
)
from .spectral import spectral_stats

__all__ = [
    "DINOv3Backbone",
    "EncoderProtocol",
    "FastColorGuide",
    "HiCropRouteDetector",
    "LoupeADDetector",
    "OKNGPrediction",
    "OPERATING_MODES",
    "PredictionResult",
    "adaptive_zoom_weight",
    "bootstrap_ci",
    "compute_image_metrics",
    "compute_pixel_ap",
    "compute_pixel_metrics",
    "concentration_index",
    "fine_boxes",
    "fine_centers",
    "four_corner_boxes",
    "four_corner_windows",
    "fuse_scores",
    "render_rgb_guided_map",
    "rotate8",
    "route_scale_semantic",
    "select_peak_fine_index",
    "should_zoom",
    "spectral_stats",
    "stitch_four_windows",
    "top_mean",
]
