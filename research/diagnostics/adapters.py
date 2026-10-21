"""Instrument official score paths on ALREADY ENCODED tensors.

No image/text encoder is called here. CPU preparation uses synthetic features only.
Real feature extraction remains gated until a new explicit user GPU command.
"""
import math
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter

from .common import ROOT, load_official
from .interface import DiagnosticRecord, tail_scores


def ac_lib():
    return load_official('AnomalyCLIP_lib', ROOT / 'third_party/AnomalyCLIP/AnomalyCLIP_lib/__init__.py', True)


def remp_scoring():
    return load_official('p2_remp_scoring', ROOT / 'third_party/ReMP-AD/modules/scoring.py')


def anomalyclip_encoded(sample_id, image_features, patch_features, text_features,
                        geometry, image_size=518, sigma=4, first_layer=0):
    """Same operations/order as pinned test.py; global route stays independent."""
    lib = ac_lib()
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_probs = ((image_features @ text_features.permute(0, 2, 1)) / .07).softmax(-1)
    native, upsampled = [], []
    for index, patch in enumerate(patch_features):
        if index < first_layer:
            continue
        patch = patch / patch.norm(dim=-1, keepdim=True)
        similarity, _ = lib.compute_similarity(patch, text_features[0])
        grid = math.isqrt(similarity.shape[1] - 1)
        if grid * grid != similarity.shape[1] - 1:
            raise ValueError('Patch grid must be square with one CLS token')
        n = similarity[:, 1:, :]
        native.append(((n[..., 1] + 1 - n[..., 0]) / 2).reshape(1, grid, grid))
        sm = lib.get_similarity_map(n, image_size)
        upsampled.append((sm[..., 1] + 1 - sm[..., 0]) / 2)
    if not native:
        raise ValueError('No selected patch layer')
    native_layers = torch.stack(native)[:, 0].detach().float().cpu().numpy()
    prepost = torch.stack(upsampled).sum(0)[0].detach().float().cpu().numpy()
    post = gaussian_filter(prepost, sigma=sigma)
    summed = native_layers.sum(0)
    return DiagnosticRecord('anomalyclip', sample_id, geometry,
        dict(official=float(text_probs[0, 0, 1].detach().cpu()), **tail_scores(summed)),
        dict(native_layers=native_layers, native=summed, prepost=prepost, post=post),
        metadata=dict(interpolation='bilinear probability align_corners=False',
                      sigma=sigma, image_route='independent global; sigma cannot alter official image score',
                      target_reference_count=0)).validate()


def remp_retrieval(patch_tokens, mem_features, mem_cls_features, reference_ids, lambd, image_size):
    """Pinned ICTR arithmetic plus NN/CTB/GPR provenance; no reference re-selection."""
    shrink = load_official('p2_remp_ictr', ROOT / 'third_party/ReMP-AD/modules/ICTR.py').hard_shrink_relu
    native, upsampled, sources, weights, mass = [], [], [], [], []
    for pi, bank, bank_cls in zip(patch_tokens, mem_features, mem_cls_features):
        p, cls = pi[0, 1:, :].clone(), pi[0, 0, :].clone()
        mem = F.normalize(bank.clone(), dim=-1)
        p = F.normalize(p, dim=-1)
        cos = mem @ p.T
        hw = p.shape[0]
        h = math.isqrt(hw)
        if h * h != hw or len(mem) != len(reference_ids) * hw:
            raise ValueError('Reference order/shape mismatch')
        nn_distance, nn_idx = torch.min(1 - cos, dim=0)
        ct = F.normalize(torch.cat([cls[None], bank_cls.clone()], 0), dim=-1)
        similarity = (ct @ ct.T).to(torch.float32)
        w = (1 - (similarity[1:, 1:].min(0).values - similarity[1:, 0])) ** 2
        weighted = torch.einsum('kl,k->kl', cos.reshape(len(reference_ids), -1), w).reshape(-1, hw)
        sparse = shrink(weighted, lambd)
        prototype = sparse.T @ mem
        distance = 1 - F.cosine_similarity(prototype, p, dim=-1)
        combined = (distance + nn_distance).reshape(1, 1, h, h)
        native.append(combined[0, 0].detach().float().cpu().numpy())
        upsampled.append(F.interpolate(combined.float().cpu(), size=image_size,
                                     mode='bilinear', align_corners=True)[0, 0].numpy())
        sources.append(nn_idx.detach().cpu().numpy().reshape(h, h))
        weights.append(w.detach().cpu().numpy())
        # K x query cells: actual contribution mass after CTB weighting and shrink.
        mass.append(sparse.reshape(len(reference_ids), hw, hw).sum(1).detach().cpu().numpy().reshape(len(reference_ids), h, h))
    return dict(native_layers=np.stack(native), prepost_layers=np.stack(upsampled),
                nn_bank_index=np.stack(sources), ctb_weights=np.stack(weights),
                gpr_reference_mass=np.stack(mass))


def remp_encoded(sample_id, global_features, weighted_tokens, retrieval_tokens,
                 text_features, projection, mem_features, mem_cls_features, reference_ids,
                 geometry, image_size=518, lambd=.72, region_alpha=.2,
                 mask_topk=100, mask_th=.5):
    """Two official upstream query branches supplied by caller; projection must be trained."""
    if projection is None:
        raise ValueError('BLOCKED_MISSING_OFFICIAL_TRAINED_PROJECTION; never substitute random weights')
    scoring = remp_scoring()
    g = F.normalize(global_features, dim=-1)
    global_prob = (100 * g @ text_features[0]).softmax(-1)[0, 1]
    vpk = scoring.VPKscoring(torch.stack(weighted_tokens, 1)[:, :, 1:, :],
                             topk=mask_topk, threshold=mask_th)
    projected = [F.normalize(p, dim=-1) for p in projection([p.clone() for p in weighted_tokens])]
    lpk = scoring.LPKscoring(projected, text_features, threshold=mask_th)
    regions = scoring.genregion_feature(projected, vpk, lpk, projected[0].device)
    # Use official functions for actual score maps; preserve normalize(dim=1) in VL_seg.
    vl = scoring.VL_seg(projected, text_features, regions, image_size, region_alpha)
    vl_up = np.stack([m[0, 1].detach().float().cpu().numpy() for m in vl])
    raw_native, mixed_native = [], []
    for patch, region in zip(projected, regions):
        hw = patch.shape[1]
        h = math.isqrt(hw)
        mixed = F.normalize(region_alpha * region.reshape_as(patch) + (1 - region_alpha) * patch)
        raw_native.append((100 * patch @ text_features).softmax(-1)[0, :, 1].reshape(h, h).detach().float().cpu().numpy())
        mixed_native.append((100 * mixed @ text_features).softmax(-1)[0, :, 1].reshape(h, h).detach().float().cpu().numpy())
    retrieval = remp_retrieval(retrieval_tokens, mem_features, mem_cls_features,
                               reference_ids, lambd, image_size)
    combined = vl_up.sum(0) + retrieval['prepost_layers'].sum(0)
    native = np.stack(mixed_native).sum(0) + retrieval['native_layers'].sum(0)
    return DiagnosticRecord('remp_ad', sample_id, geometry,
        dict(official=None, global_probability=float(global_prob.detach().cpu()),
             map_max_before_cohort_scaling=float(combined.max()), **tail_scores(native)),
        dict(native=native, vl_patch_native_layers=np.stack(raw_native),
             vl_region_native_layers=np.stack(mixed_native),
             memory_native_layers=retrieval['native_layers'],
             vl_prepost_layers=vl_up, memory_prepost_layers=retrieval['prepost_layers'],
             prepost=combined, post=combined.copy()),
        provenance=dict(nn_bank_index=retrieval['nn_bank_index'],
                        ctb_weights=retrieval['ctb_weights'],
                        gpr_reference_mass=retrieval['gpr_reference_mass'],
                        vpk_mask=vpk[0].detach().cpu().numpy(),
                        lpk_mask=lpk[0].detach().cpu().numpy()),
        metadata=dict(reference_ids=list(reference_ids), bank_order='reference-major then row-major patch',
                      image_route='pending per-class/seed/K official cohort minmax; not per-image',
                      native_probability_note='diagnostic native probabilities; official VL interpolates logits before softmax',
                      vl_normalization='official F.normalize default dim=1 preserved',
                      no_gaussian_in_official_path=True)).validate()
