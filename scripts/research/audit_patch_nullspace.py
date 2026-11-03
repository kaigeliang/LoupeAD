#!/usr/bin/env python3
"""CPU audit of a checkpoint's patch projection; no model or image inference.

Example: python audit_patch_nullspace.py --checkpoint weights.pth --expected-sha256 HEX --output /tmp/audit.json
"""
import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def select_projection(obj):
    """Find complete exact-suffix pairs within mappings; never mix wrappers."""
    candidates = []
    def visit(node, path):
        if not isinstance(node, dict):
            return
        for key, value in node.items():
            if isinstance(key, str) and (key == 'patch_embed.proj.weight' or key.endswith('.patch_embed.proj.weight')):
                bias_key = key[:-len('weight')] + 'bias'
                if bias_key in node:
                    candidates.append((path + [key], path + [bias_key], value, node[bias_key]))
                else:
                    raise ValueError('projection weight missing paired bias: ' + '.'.join(path + [key]))
            if isinstance(value, dict):
                visit(value, path + [str(key)])
    visit(obj, [])
    if len(candidates) != 1:
        raise ValueError(f'expected exactly one projection pair, found {len(candidates)}; ambiguous or missing')
    return candidates[0]


def metrics(a, b):
    delta = a - b
    absolute = float(torch.linalg.vector_norm(delta))
    denominator = float(torch.linalg.vector_norm(b))
    return {'absolute_l2': absolute, 'relative_to_baseline_l2': absolute / denominator if denominator else None,
            'reference_l2': denominator, 'finite': bool(torch.isfinite(delta).all())}


def audit(weight, bias, seed):
    if not isinstance(weight, torch.Tensor) or not isinstance(bias, torch.Tensor):
        raise ValueError('weight and bias must be tensors')
    if weight.ndim != 4 or bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
        raise ValueError('expected Conv2d 4D weight and matching 1D bias')
    if not weight.is_floating_point() or not bias.is_floating_point():
        raise ValueError('weight and bias must be floating point')
    w = weight.detach().cpu().to(torch.float64).reshape(weight.shape[0], -1)
    b = bias.detach().cpu().to(torch.float64)
    if not bool(torch.isfinite(w).all() and torch.isfinite(b).all()):
        raise ValueError('non-finite weight or bias')
    m, n = w.shape
    # Full Vh is needed when the input dimension exceeds the output dimension.
    _, s, vh = torch.linalg.svd(w, full_matrices=True)
    tol = float(max(m, n) * torch.finfo(torch.float64).eps * s[0]) if s.numel() else 0.0
    rank = int((s > tol).sum())
    tol32 = float(max(m, n) * torch.finfo(torch.float32).eps * s[0]) if s.numel() else 0.0
    rank32 = int((s > tol32).sum())
    vrow = vh[:rank]
    p = torch.eye(n, dtype=torch.float64) - vrow.T @ vrow
    eye = torch.eye(n, dtype=torch.float64)
    wnorm = float(torch.linalg.matrix_norm(w))
    pnorm = float(torch.linalg.matrix_norm(p))
    def ratio(x, den):
        return float(torch.linalg.matrix_norm(x)) / den if den else None
    g = torch.Generator(device='cpu').manual_seed(seed)
    x = torch.randn(n, generator=g, dtype=torch.float64)
    raw = torch.randn(n, generator=g, dtype=torch.float64)
    null = p @ raw
    row = vrow.T @ (vrow @ raw)
    nn, rn = float(torch.linalg.vector_norm(null)), float(torch.linalg.vector_norm(row))
    eps = 1.0
    trials = None
    if nn > 1e-12 and rn > 1e-12:
        null = null / nn
        row = row / rn
        base = w @ x + b
        trials = {'epsilon': eps, 'input_space': 'post-preprocessing patch coordinates; no clipping or resizing',
                  'null_vector_norm': float(torch.linalg.vector_norm(null)), 'row_vector_norm': float(torch.linalg.vector_norm(row)),
                  'float64_null': metrics(w @ (x + eps * null) + b, base),
                  'float64_row_control': metrics(w @ (x + eps * row) + b, base)}
        # A single patch and unit stride exercise exactly the same flattened mapping;
        # this does not establish the model's actual stride or end-to-end behavior.
        shape = (1,) + tuple(weight.shape[1:])
        wf, bf = weight.detach().cpu().float(), bias.detach().cpu().float()
        def conv(z):
            return F.conv2d(z.float().reshape(shape), wf, bf, stride=1).reshape(-1)
        cbase = conv(x)
        trials['float32_conv2d_null'] = metrics(conv(x + eps * null), cbase)
        trials['float32_conv2d_row_control'] = metrics(conv(x + eps * row), cbase)
        trials['float32_conv2d_vs_float64_linear_baseline'] = metrics(cbase.double(), base)
        wf_flat = wf.reshape(m, -1)
        linear32 = wf_flat @ x.float() + bf
        trials['float32_conv2d_vs_float32_linear_baseline'] = metrics(cbase, linear32)
        # The cast after addition changes the perturbation actually applied to conv2d.
        effective_delta32 = (x + eps * null).float() - x.float()
        norm64 = float(torch.linalg.vector_norm(null * eps))
        norm32 = float(torch.linalg.vector_norm(effective_delta32))
        wf_norm = float(torch.linalg.matrix_norm(wf_flat))
        leakage64 = float(torch.linalg.vector_norm(w @ (eps * null)))
        leakage32 = float(torch.linalg.vector_norm(wf_flat @ effective_delta32))
        trials['normalized_null_leakage_float64'] = {
            'value': leakage64 / (wnorm * norm64) if wnorm and norm64 else None,
            'numerator_w_delta_l2': leakage64, 'weight_frobenius_norm': wnorm,
            'effective_delta_l2': norm64, 'denominator': 'float64 ||W||_F * ||epsilon * null||_2'}
        trials['normalized_null_leakage_float32'] = {
            'value': leakage32 / (wf_norm * norm32) if wf_norm and norm32 else None,
            'numerator_w_delta_l2': leakage32, 'weight_frobenius_norm': wf_norm,
            'effective_delta_l2': norm32,
            'denominator': 'float32 ||W||_F * ||float32(x + epsilon * null) - float32(x)||_2'}
    checks = {'row_orthogonality_fro': ratio(vrow @ vrow.T - torch.eye(rank, dtype=torch.float64), max(rank ** 0.5, 1)),
              'projector_symmetry_relative_fro': ratio(p - p.T, pnorm),
              'projector_idempotence_relative_fro': ratio(p @ p - p, pnorm),
              'wp_relative_fro': ratio(w @ p, wnorm)}
    return {'matrix_shape': [m, n], 'flatten_order': 'PyTorch contiguous reshape: input channel, kernel row, kernel column (column varies fastest)',
            'singular_values': s.tolist(), 'rank_threshold': tol, 'rank_threshold_formula': 'max(m,n) * float64 epsilon * largest singular value',
            'rank': rank, 'row_dimension': rank, 'nullity': n - rank,
            'float32_threshold_sensitivity': {'threshold': tol32, 'formula': 'max(m,n) * float32 epsilon * largest singular value from float64 SVD',
                                              'effective_rank': rank32, 'effective_nullity': n - rank32,
                                              'interpretation': 'threshold sensitivity only; does not replace float64 numerical rank'},
            'condition_nonzero_spectrum': float(s[0] / s[rank-1]) if rank else None,
            'condition_full_map': float(s[0] / s[-1]) if rank == min(m, n) and rank else None,
            'checks': checks, 'trials': trials,
            'status': {'weights_finite': True, 'svd_finite': bool(torch.isfinite(s).all()),
                       'checks_finite': bool(all(v is None or np.isfinite(v) for v in checks.values())),
                       'trial_status': 'executed' if trials else 'unavailable: zero row or null component',
                       'scope': 'flattened linear map and isolated single-patch conv2d only; model stride is not established'}}


def self_test():
    # Known row space span(e1,e2), with analytical nullity two and independent control.
    w = torch.tensor([[[[3., 0., 0., 0.]]], [[[0., 2., 0., 0.]]]], dtype=torch.float64)
    b = torch.tensor([1., -1.], dtype=torch.float64)
    result = audit(w, b, 20261027)
    assert result['rank'] == 2 and result['nullity'] == 2
    assert result['checks']['wp_relative_fro'] < 1e-12
    assert result['trials']['float64_null']['absolute_l2'] < 1e-12
    assert result['trials']['float64_row_control']['absolute_l2'] > 1.0
    assert result['trials']['float32_conv2d_null']['absolute_l2'] < 1e-5
    assert result['trials']['float32_conv2d_row_control']['absolute_l2'] > 1.0
    print('self-test passed: known nullspace and non-null control')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--expected-sha256')
    parser.add_argument('--seed', type=int, default=20261027)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.checkpoint or not args.output or not args.expected_sha256:
        parser.error('--checkpoint, --output and --expected-sha256 are required')
    if len(args.expected_sha256) != 64 or any(c not in '0123456789abcdef' for c in args.expected_sha256.lower()):
        parser.error('--expected-sha256 must be a 64-character hexadecimal SHA256')
    digest = sha256(args.checkpoint)
    if digest != args.expected_sha256.lower():
        raise ValueError('checkpoint SHA256 mismatch')
    obj = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    weight_key, bias_key, weight, bias = select_projection(obj)
    result = {'checkpoint': {'path': str(args.checkpoint.resolve()), 'sha256': digest,
                             'weight_source_key': weight_key, 'bias_source_key': bias_key,
                             'weight_shape': list(weight.shape), 'bias_shape': list(bias.shape),
                             'weight_dtype': str(weight.dtype), 'bias_dtype': str(bias.dtype)},
              'script_sha256': sha256(Path(__file__)), 'seed': args.seed,
              'environment': {'python': sys.version, 'platform': platform.platform(), 'torch': torch.__version__,
                              'numpy': np.__version__, 'torch_threads': torch.get_num_threads(),
                              'torch_interop_threads': torch.get_num_interop_threads(),
                              'thread_environment': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}},
              'audit': audit(weight, bias, args.seed)}
    # Exclusive creation avoids accidental replacement, even under concurrent runs.
    with open(args.output, 'x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
