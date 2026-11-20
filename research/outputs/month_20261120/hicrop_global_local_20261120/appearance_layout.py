"""Appearance that is present in only one of two corresponding image neighborhoods."""
import cv2
import numpy as np
from PIL import Image


SIDE = 112


def describe(image):
    small = np.asarray(image.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR), np.float32) / 255
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] -= np.median(lab[:, :, 0])
    fine = cv2.GaussianBlur(lab, (0, 0), 1)
    coarse = cv2.GaussianBlur(lab, (0, 0), 4)
    return np.concatenate((fine, coarse), axis=2)


def correlation(left, right):
    left = left - left.mean((0, 1), keepdims=True)
    right = right - right.mean((0, 1), keepdims=True)
    denominator = np.sqrt(np.sum(left*left, dtype=np.float64)*np.sum(right*right, dtype=np.float64))
    return float(np.sum(left*right, dtype=np.float64) / denominator) if denominator > 0 else 0.


def match(query, normal):
    slope = lambda a: np.ascontiguousarray(a[:, :, 0] - a[:, :, 3])
    shift, response = cv2.phaseCorrelate(slope(normal), slope(query), cv2.createHanningWindow((SIDE, SIDE), cv2.CV_32F))
    score = correlation(query[:, :, 3:], normal[:, :, 3:])
    dx, dy = 0, 0
    if response >= .2 and max(abs(v) for v in shift) <= SIDE*.1:
        ix, iy = (int(round(x)) for x in shift)
        candidate = np.roll(normal, (iy, ix), axis=(0, 1))
        valid = np.s_[max(0, iy):SIDE + min(0, iy), max(0, ix):SIDE + min(0, ix), 3:]
        aligned = correlation(query[valid], candidate[valid])
        if aligned > score:
            normal, score, dx, dy = candidate, aligned, ix, iy
    wrong = np.roll(normal[:, :, 3:], (SIDE//2, SIDE//2), axis=(0, 1))
    foil = correlation(query[:, :, 3:], wrong)
    confidence = np.clip(score, 0, 1)**2 * np.clip(score-max(foil, 0), 0, 1)**2
    forward = np.full((SIDE, SIDE), np.inf, np.float32)
    reverse = forward.copy()
    for y in (-3, 0, 3):
        for x in (-3, 0, 3):
            query_view = np.s_[max(0, y):SIDE+min(0, y), max(0, x):SIDE+min(0, x)]
            normal_view = np.s_[max(0, -y):SIDE+min(0, -y), max(0, -x):SIDE+min(0, -x)]
            diff = query[query_view] - normal[normal_view]
            sq = np.einsum("ijk,ijk->ij", diff, diff) / diff.shape[-1]
            np.minimum(forward[query_view], sq, out=forward[query_view])
            np.minimum(reverse[normal_view], sq, out=reverse[normal_view])
    distance = np.sqrt(np.maximum(forward, reverse))
    valid = np.zeros_like(distance, bool)
    valid[3+max(0, dy):SIDE-3+min(0, dy), 3+max(0, dx):SIDE-3+min(0, dx)] = True
    center = np.median(distance[valid])
    scale = max(3., 1.4826*np.median(np.abs(distance[valid] - center)))
    threshold = center + 3*scale
    excess = np.maximum(distance - threshold, 0)
    weight = np.where(valid, confidence*excess/(excess+threshold), 0).astype(np.float32)
    return weight, float(confidence)


def self_check():
    rng = np.random.default_rng(20261120)
    rgb = rng.integers(0, 200, (SIDE, SIDE, 3), dtype=np.uint8)
    cv2.rectangle(rgb, (25, 35), (75, 70), (30, 50, 220), -1)
    ref = describe(Image.fromarray(rgb))
    identical, _ = match(ref, ref)
    assert np.count_nonzero(identical) == 0
    changed = rgb.copy()
    changed[38:62, 37:62] = (220, 80, 10)
    signal, confidence = match(describe(Image.fromarray(changed)), ref)
    assert confidence > 0 and signal[42:58, 42:56].mean() > signal[:18].mean() + .1
    assert np.isfinite(signal).all() and signal.min() >= 0 and signal.max() <= 1
