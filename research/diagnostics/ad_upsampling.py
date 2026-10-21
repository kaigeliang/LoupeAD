"""D026 fixed-bank interventions. No encoder or data loading in this module."""
import types
import numpy as np
import torch
from torch.nn import functional as F


def cosine_nn(query, bank, chunk=512, bank_normalized=False):
    """Exact normalized cosine 1NN; bounded temporary pair matrix, no ANN."""
    if query.ndim != 2 or bank.ndim != 2 or query.shape[1] != bank.shape[1]:
        raise ValueError('Expected compatible N-by-D feature arrays')
    if not torch.isfinite(query).all() or not torch.isfinite(bank).all():
        raise ValueError('Nonfinite features')
    if (query.norm(dim=1) == 0).any() or (bank.norm(dim=1) == 0).any():
        raise ValueError('Zero features cannot be normalized')
    q = F.normalize(query, dim=1)
    b = bank if bank_normalized else F.normalize(bank, dim=1)
    return torch.cat([1 - (x @ b.T).max(dim=1).values for x in q.split(chunk)])


def masked_nn(query, bank, keep, chunk=512, bank_normalized=False):
    keep = keep.reshape(-1).bool()
    output = torch.zeros(len(query), dtype=torch.float32, device=query.device)
    if keep.any():
        output[keep] = cosine_nn(query[keep], bank, chunk, bank_normalized=bank_normalized)
    return output


def top1_score(grid):
    values = np.asarray(grid, dtype=np.float64).reshape(-1)
    n = int(values.size * .01)
    return float(np.sort(values)[-n:].mean() if n else values.max())


class SameAttention:
    """Use ONE official attention realization for features and native scores.

    Original source and checkpoint are untouched. Store weights only for the
    duration of one forward, then retain scores and verification statistics.
    """
    def __init__(self, model):
        self.module = model.cross_decode.cross_attn
        self.original = self.module.forward
        self.scores = None
        self.weighted_scores = None
        self.checks = None
        owner = self

        def forward(module, query, key, value, mask=None,
                    q_chunk_size=None, store_attn=None):
            features, weights = owner.original(query, key, value, mask=mask,
                q_chunk_size=q_chunk_size, store_attn=True)
            if owner.scores is None or weights.shape[-1] != owner.scores.numel():
                raise ValueError('Native scores must match the exact attention values')
            reconstructed = weights @ value
            error = float((reconstructed - features).abs().max())
            row_error = float((weights.sum(-1) - 1).abs().max())
            minimum = float(weights.min())
            if error > 2e-5 or row_error > 2e-5 or minimum < 0:
                raise ValueError('Official attention/feature reconstruction check failed')
            owner.weighted_scores = (weights @ owner.scores.reshape(1, -1, 1)).reshape(-1)
            owner.checks = dict(shape=list(weights.shape), max_feature_error=error,
                                max_row_sum_error=row_error, minimum_weight=minimum)
            return features, weights if store_attn else None

        self.module.forward = types.MethodType(forward, self.module)

    def arm(self, native_scores):
        self.scores = native_scores.detach()
        self.weighted_scores = None
        self.checks = None


def bilinear_features(features, grid):
    h, w = grid
    dense = F.interpolate(features.T.reshape(1, -1, h, w),
                          size=(2*h, 2*w), mode='bilinear', align_corners=False)
    return dense[0].permute(1, 2, 0).reshape(-1, features.shape[-1])
