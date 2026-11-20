"""A normal-only spatial regression shared by the aligned and shuffled controls."""

import hashlib

import numpy as np
import torch
import torch.nn.functional as F


def aligned_features(tokens, wh, boxes):
    """Return unit neighborhood and detail descriptors in window-major order."""
    side = 32
    width, height = wh
    if tokens.shape != (5, side * side, 768):
        raise ValueError(f"Unexpected DINOv3 view shape {tuple(tokens.shape)}")
    whole = tokens[0].T.reshape(1, -1, side, side)
    neighbor_sum = F.avg_pool2d(whole, 3, 1, 1, divisor_override=1) - whole
    ones = whole.new_ones(1, 1, side, side)
    neighbor_count = F.avg_pool2d(ones, 3, 1, 1, divisor_override=1) - ones
    context = neighbor_sum / neighbor_count

    center = (torch.arange(side, device=tokens.device, dtype=tokens.dtype) + 0.5) / side
    grids = []
    for left, top, right, bottom in boxes:
        x = 2 * (left + center * (right - left)) / width - 1
        y = 2 * (top + center * (bottom - top)) / height - 1
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grids.append(torch.stack([xx, yy], dim=-1))
    sampled = F.grid_sample(context.expand(4, -1, -1, -1), torch.stack(grids),
                            mode="bilinear", padding_mode="border", align_corners=False)
    features = sampled.permute(0, 2, 3, 1).reshape(4 * side * side, -1)
    return F.normalize(features, dim=-1), tokens[1:].reshape(4 * side * side, -1)


def target_permutation(image):
    blocks = []
    for window in range(4):
        key = f"visa-cross-scale-20261120/{image}/{window}".encode()
        seed = int.from_bytes(hashlib.sha256(key).digest()[:16], "little")
        order = np.random.default_rng(seed).permutation(1024)
        cycle = np.empty_like(order)
        cycle[order] = np.roll(order, 1)
        assert np.all(cycle != np.arange(1024))
        blocks.append(window * 1024 + cycle)
    return np.concatenate(blocks)


def reference_statistics(x, y, image):
    x, y = x.double(), y.double()
    perm = torch.as_tensor(target_permutation(image), device=x.device)
    return (len(x), x.sum(0), y.sum(0), x.T @ x,
            torch.stack((x.T @ y, x.T @ y[perm])))


def fit_predictors(statistics):
    n, sx, sy, xx, xy = [sum(parts) for parts in zip(*statistics, strict=True)]
    xmean, ymean = sx / n, sy / n
    gram = xx - torch.outer(sx, xmean)
    covariance = xy - torch.outer(sx, ymean)
    ridge = gram.diag().mean()
    if not torch.isfinite(ridge) or ridge <= 0:
        raise ValueError("Degenerate reference context")
    gram.diagonal().add_(ridge)
    # Both arms use exactly the same regularized Gram matrix.
    chol = torch.linalg.cholesky(gram)
    weights = torch.stack([torch.cholesky_solve(rhs, chol) for rhs in covariance])
    bias = ymean - xmean @ weights
    return weights.float(), bias.float(), float(ridge)


def prediction_distances(x, y, weights, bias):
    pred = x @ weights + bias[:, None, :]
    unit = F.normalize(pred, dim=-1)
    distances = (1 - (unit * y).sum(-1)).clamp(0, 2)
    return distances.reshape(-1, 4, 32, 32)
