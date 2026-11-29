"""Covariance eigenspectrum statistics for the Scorer-Geometry Mechanism."""
from __future__ import annotations

import numpy as np


def spectral_stats(tokens: np.ndarray) -> dict[str, object]:
    """Compute exact covariance eigenspectrum via centered X^T X / (N - 1).

    Reports Roy-Vetterli effective rank (erank), participation ratio (PR),
    90/95/99%-variance subspace dimensions (d90, d95, d99), and top-k variance shares.
    """
    x64 = np.asarray(tokens, dtype=np.float64)
    if x64.ndim != 2 or x64.shape[0] < 2:
        raise ValueError(f"Expected 2D token matrix with >= 2 rows, got {x64.shape}")
    mu = x64.mean(axis=0, keepdims=True)
    xc = x64 - mu
    cov = (xc.T @ xc) / max(len(x64) - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)[::-1]
    eigvals = np.maximum(eigvals, 0.0)
    total = float(eigvals.sum())
    p = eigvals / max(total, 1e-12)
    nz = p[p > 1e-15]
    erank = float(np.exp(-np.sum(nz * np.log(nz))))
    pr = float((total**2) / max(float(np.sum(eigvals**2)), 1e-12))
    cum = np.cumsum(p)
    d90 = int(np.searchsorted(cum, 0.90) + 1)
    d95 = int(np.searchsorted(cum, 0.95) + 1)
    d99 = int(np.searchsorted(cum, 0.99) + 1)
    top10_idx = min(9, len(cum) - 1)
    return {
        "n_tokens": int(len(x64)),
        "total_var": total,
        "erank": erank,
        "participation_ratio": pr,
        "d90": d90,
        "d95": d95,
        "d99": d99,
        "top1_share": float(p[0]),
        "top10_share": float(cum[top10_idx]),
        "eigvals_norm": p,
    }
