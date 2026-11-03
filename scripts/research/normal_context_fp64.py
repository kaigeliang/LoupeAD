"""Frozen DINOv2 with reference-only keys/values at every block.

This module does not load a model, preprocess images, select references, fit a
threshold, or read ground truth. The caller supplies an eval/frozen DINOv2 model
and already prepared image tensors. A fixed context is shared by reference-bank
and query encoding. Returned patch features have the model's final LayerNorm,
but have NOT been unit-normalized.

Context keys/values are captured from the ORIGINAL standard forward, at each
block's norm1 -> qkv projection. Its CLS token participates in that standard
forward, but the CLS row itself is excluded from the captured context. All
reference patch rows are retained, including background. Conditioned forwards
remove CLS before the first block and never read another input-image token.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


MODES = ("normal_context", "self_only", "shuffled_value")


@dataclass(frozen=True)
class ContextCache:
    """Layer tensors use [1, heads, all_reference_patches, head_dimension]."""

    keys: tuple[Tensor, ...]
    values: tuple[Tensor, ...]
    value_permutations: tuple[Tensor, ...]
    reference_ids: tuple[str, ...]
    reference_token_counts: tuple[int, ...]
    standard_reference_features: tuple[Tensor, ...]
    shuffle_seed: int

    @property
    def token_count(self) -> int:
        return sum(self.reference_token_counts)

    @property
    def standard_ref_features(self) -> tuple[Tensor, ...]:
        """Raw final-LayerNorm features, one [1,N,C] tensor/reference."""
        return self.standard_reference_features

    def to_state(self, *, cpu: bool = True) -> dict:
        return self.state_dict(cpu=cpu)

    def jointly_permuted(self, *, seed: int) -> "ContextCache":
        return jointly_permuted_context(self, seed=seed)

    def metadata(self) -> dict:
        """Compact raw-tensor SHA256s for a context manifest (no model access)."""
        def describe(tensor: Tensor) -> dict:
            raw = tensor.detach().cpu().contiguous()
            data = raw.reshape(-1).view(torch.uint8).numpy().tobytes(order="C")
            return {"shape": list(raw.shape), "dtype": str(raw.dtype),
                    "sha256": hashlib.sha256(data).hexdigest()}

        return {
            "schema": "normal-context-kv-v1",
            "reference_ids": list(self.reference_ids),
            "reference_token_counts": list(self.reference_token_counts),
            "token_count": self.token_count,
            "shuffle_seed": self.shuffle_seed,
            "permutation_algorithm": "numpy.default_rng(seed), one permutation per layer in order",
            "same_permutation_all_heads": True,
            "prefix_context_rows": 0,
            "source_forward": "original_standard",
            "context_rows": "all_reference_patch_rows_without_masking",
            "layers": [{"index": index, "key": describe(key), "value": describe(value),
                        "value_permutation": describe(permutation)}
                       for index, (key, value, permutation) in enumerate(zip(
                           self.keys, self.values, self.value_permutations))],
            "standard_reference_features": [describe(x) for x in self.standard_reference_features],
        }

    @classmethod
    def from_state(cls, state: dict, *, device=None) -> "ContextCache":
        """Restore a weights_only-loaded payload without constructing a model."""
        if state.get("schema") != "normal-context-kv-v1":
            raise ValueError("unknown context cache schema")
        if state.get("same_permutation_all_heads") is not True or state.get("prefix_context_rows") != 0:
            raise ValueError("invalid context prefix/permutation policy")
        def tensors(name):
            rows = state[name]
            if not isinstance(rows, (tuple, list)) or not all(isinstance(x, Tensor) for x in rows):
                raise ValueError(f"invalid tensor sequence: {name}")
            return tuple((x.detach().to(device) if device is not None else x.detach()).contiguous().clone()
                         for x in rows)

        cache = cls(tensors("keys"), tensors("values"), tensors("value_permutations"),
                    tuple(state["reference_ids"]), tuple(state["reference_token_counts"]),
                    tensors("standard_reference_features"), int(state["shuffle_seed"]))
        if not cache.keys or not (len(cache.keys) == len(cache.values) == len(cache.value_permutations)):
            raise ValueError("invalid cache depth")
        if not (len(cache.reference_ids) == len(cache.reference_token_counts) == len(cache.standard_reference_features)):
            raise ValueError("reference metadata length mismatch")
        if len(set(cache.reference_ids)) != len(cache.reference_ids) or not all(
                isinstance(n, int) and n > 0 for n in cache.reference_token_counts):
            raise ValueError("invalid reference identities/counts")
        for key, value, permutation in zip(cache.keys, cache.values, cache.value_permutations):
            if key.ndim != 4 or key.shape != value.shape or key.shape[0] != 1 or key.shape[2] != cache.token_count:
                raise ValueError("invalid stored K/V shape")
            if key.dtype != value.dtype or key.device != value.device:
                raise ValueError("inconsistent stored K/V dtype/device")
            if not bool(torch.isfinite(key).all()) or not bool(torch.isfinite(value).all()):
                raise ValueError("nonfinite stored K/V")
            if permutation.dtype != torch.long or permutation.shape != (cache.token_count,) or not torch.equal(
                    permutation.sort().values, torch.arange(cache.token_count, device=permutation.device)):
                raise ValueError("invalid stored value permutation")
        return cache

    def state_dict(self, *, cpu: bool = True) -> dict:
        """Export tensor-only payload suitable for torch.save / weights_only.

        Values and permutations are saved separately: the destructive control
        changes V rows only. No model object or executable callback is exported.
        Each exported tensor owns its storage, so a caller cannot mutate cache
        tensors accidentally through the export.
        """
        def copy(tensor: Tensor) -> Tensor:
            value = tensor.detach().to("cpu") if cpu else tensor.detach()
            return value.contiguous().clone()

        return {
            "schema": "normal-context-kv-v1",
            "keys": [copy(x) for x in self.keys],
            "values": [copy(x) for x in self.values],
            "value_permutations": [copy(x) for x in self.value_permutations],
            "reference_ids": list(self.reference_ids),
            "reference_token_counts": list(self.reference_token_counts),
            "standard_reference_features": [copy(x) for x in self.standard_reference_features],
            "shuffle_seed": self.shuffle_seed,
            "permutation_algorithm": "numpy.default_rng(seed), one permutation per layer in order",
            "same_permutation_all_heads": True,
            "prefix_context_rows": 0,
        }


def jointly_permuted_context(cache: ContextCache, *, seed: int) -> ContextCache:
    """Null control: apply the SAME row permutation to K and V in each layer.

    Also conjugate the value-only permutation, preserving shuffled_value's
    operator under this change of storage order. This helper does not alter the
    original cache or change any reference membership.
    """
    rng = np.random.default_rng(seed)
    keys, values, permutations = [], [], []
    for key, value, old_perm in zip(cache.keys, cache.values, cache.value_permutations):
        order = torch.as_tensor(rng.permutation(cache.token_count), device=key.device)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(len(order), device=order.device)
        keys.append(key.index_select(2, order))
        values.append(value.index_select(2, order))
        permutations.append(inverse[old_perm[order]])
    return replace(cache, keys=tuple(keys), values=tuple(values),
                   value_permutations=tuple(permutations))


class FixedNormalContextEncoder:
    """An inference-only, non-mutating wrapper around DINOv2's frozen blocks.

    ``query_chunk_size`` only bounds attention workspace; every output token
    still reads every cached reference token. Chunking is across query rows,
    never across reference keys/values, and introduces no attention truncation.
    Model architecture/weights and reference membership must be sealed by the
    experiment runner. The wrapper deliberately rejects training/unfrozen
    modules and unsupported prefix/chunked variants.
    """

    def __init__(self, model: nn.Module, *, shuffle_seed: int = 20261103,
                 query_chunk_size: int | None = 256):
        self.model = model
        self.shuffle_seed = int(shuffle_seed)
        if query_chunk_size is not None and query_chunk_size <= 0:
            raise ValueError("query_chunk_size must be positive or None")
        self.query_chunk_size = query_chunk_size
        self._validate_model()

    def _validate_model(self) -> None:
        model = self.model
        if any(module.training for module in model.modules()):
            raise ValueError("every model module must be in eval mode")
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("model parameters must already be frozen")
        if getattr(model, "chunked_blocks", False):
            raise ValueError("chunked blocks are not supported")
        if getattr(model, "num_register_tokens", 0) != 0:
            raise ValueError("this protocol permits CLS only, no registers")
        if getattr(model, "register_tokens", None) is not None:
            raise ValueError("register token tensor must be absent")
        if getattr(model, "bag_of_channels", False):
            raise ValueError("bag_of_channels is outside this protocol")
        if not callable(getattr(model, "prepare_tokens_with_masks", None)):
            raise ValueError("expected DINOv2 prepare_tokens_with_masks")
        if not isinstance(model.norm, nn.LayerNorm):
            raise ValueError("final normalization must be token-wise LayerNorm")
        if not isinstance(model.patch_embed.norm, nn.Identity):
            raise ValueError("patch embedding norm must be Identity")
        patch_projection = model.patch_embed.proj
        if not isinstance(patch_projection, nn.Conv2d):
            raise ValueError("expected a local Conv2d patch embedding")
        if patch_projection.kernel_size != patch_projection.stride or patch_projection.padding != (0, 0):
            raise ValueError("non-overlapping, unpadded patches are required")
        if patch_projection.dilation != (1, 1):
            raise ValueError("patch dilation must be one")
        if not len(model.blocks):
            raise ValueError("at least one transformer block is required")
        for block in model.blocks:
            for name in ("norm1", "norm2", "attn", "ls1", "ls2", "mlp"):
                if not hasattr(block, name):
                    raise ValueError(f"unsupported block missing {name}")
            if not isinstance(block.norm1, nn.LayerNorm) or not isinstance(block.norm2, nn.LayerNorm):
                raise ValueError("block normalization must be token-wise LayerNorm")
            attention = block.attn
            if not isinstance(attention.qkv, nn.Linear):
                raise ValueError("expected a fused linear QKV projection")
            width = attention.qkv.in_features
            if attention.qkv.out_features != 3 * width or width % attention.num_heads:
                raise ValueError("incompatible QKV/head dimensions")
            for name in ("q_norm", "k_norm"):
                extra_norm = getattr(attention, name, None)
                if extra_norm is not None and not isinstance(extra_norm, nn.Identity):
                    raise ValueError("Q/K normalization is outside the DINOv2 contract")
            expected_scale = (width // attention.num_heads) ** -0.5
            if abs(float(getattr(attention, "scale", expected_scale)) - expected_scale) > 1e-12:
                raise ValueError("nonstandard attention scale")

    def _prepare(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3 or images.shape[0] < 1:
            raise ValueError("images must have shape [batch,3,height,width]")
        parameter = next(self.model.parameters())
        if images.device != parameter.device or images.dtype != parameter.dtype:
            raise ValueError("caller must match image device/dtype to the model")
        height, width = images.shape[-2:]
        ph, pw = self.model.patch_embed.proj.kernel_size
        if height % ph or width % pw:
            raise ValueError("prepared image dimensions must be patch multiples")
        tokens = self.model.prepare_tokens_with_masks(images)
        expected_count = (height // ph) * (width // pw) + 1
        if tokens.ndim != 3 or tokens.shape[:2] != (images.shape[0], expected_count):
            raise ValueError("expected exactly one CLS prefix plus patch tokens")
        return tokens

    @staticmethod
    def _qkv(attention: nn.Module, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch, count, width = tokens.shape
        raw = attention.qkv(tokens).reshape(batch, count, 3, attention.num_heads,
                                            width // attention.num_heads)
        return tuple(x.transpose(1, 2) for x in raw.unbind(dim=2))

    @staticmethod
    def _project(attention: nn.Module, result: Tensor) -> Tensor:
        batch, heads, count, dimension = result.shape
        result = result.transpose(1, 2).contiguous().reshape(batch, count, heads * dimension)
        return attention.proj_drop(attention.proj(result))

    @torch.inference_mode()
    def manual_standard(self, images: Tensor) -> Tensor:
        """All-allowed self-attention replay, retaining CLS until the end.

        Compare this with the unmodified model's get_intermediate_layers()[0].
        This is a parity tool, not the conditioned candidate.
        """
        self._validate_model()
        tokens = self._prepare(images)
        for block in self.model.blocks:
            q, k, v = self._qkv(block.attn, block.norm1(tokens))
            result = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            tokens = tokens + block.ls1(self._project(block.attn, result))
            tokens = tokens + block.ls2(block.mlp(block.norm2(tokens)))
        return self.model.norm(tokens)[:, 1:].contiguous()

    @torch.inference_mode()
    def capture_context(self, reference_images: Sequence[Tensor], *,
                        reference_ids: Sequence[str] | None = None) -> ContextCache:
        """Run each supplied reference once through the ORIGINAL model.

        References must be supplied in frozen source order, one unaugmented
        prepared RGB image per tensor. The caller verifies the strict K/0-degree
        source identities. Different reference aspect ratios are supported.
        """
        self._validate_model()
        if not reference_images:
            raise ValueError("empty reference context")
        ids = tuple(reference_ids) if reference_ids is not None else tuple(
            str(index) for index in range(len(reference_images)))
        if len(ids) != len(reference_images) or len(set(ids)) != len(ids):
            raise ValueError("one unique reference id per image is required")
        captures: dict[int, tuple[Tensor, Tensor]] = {}
        keys = [[] for _ in self.model.blocks]
        values = [[] for _ in self.model.blocks]
        features, counts, handles = [], [], []

        def capture(layer: int, heads: int):
            def hook(_module, inputs, raw):
                if layer in captures:
                    raise RuntimeError("standard forward called a layer QKV more than once")
                batch, count, width3 = raw.shape
                if batch != 1 or count < 2 or width3 % (3 * heads):
                    raise RuntimeError("unexpected standard QKV shape")
                if inputs[0].shape != (batch, count, width3 // 3):
                    raise RuntimeError("unexpected standard QKV input")
                qkv = raw.reshape(batch, count, 3, heads, width3 // (3 * heads))
                _, key, value = qkv.unbind(dim=2)
                captures[layer] = (key[:, 1:].transpose(1, 2).contiguous().clone(),
                                   value[:, 1:].transpose(1, 2).contiguous().clone())
            return hook

        try:
            for layer, block in enumerate(self.model.blocks):
                handles.append(block.attn.qkv.register_forward_hook(capture(layer, block.attn.num_heads)))
            for prepared in reference_images:
                if prepared.ndim != 4 or prepared.shape[0] != 1:
                    raise ValueError("each context reference must have batch size one")
                captures.clear()
                # The actual standard model performs its own preparation and
                # all original block calls; do not duplicate patch embedding.
                parameter = next(self.model.parameters())
                if prepared.device != parameter.device or prepared.dtype != parameter.dtype:
                    raise ValueError("context image device/dtype must match the model")
                ph, pw = self.model.patch_embed.proj.kernel_size
                if prepared.shape[1] != 3 or prepared.shape[-2] % ph or prepared.shape[-1] % pw:
                    raise ValueError("invalid prepared context image geometry")
                expected = (prepared.shape[-2] // ph) * (prepared.shape[-1] // pw)
                feature = self.model.get_intermediate_layers(prepared, n=1, norm=True)[0]
                if len(captures) != len(self.model.blocks) or feature.shape[1] != expected:
                    raise RuntimeError("incomplete standard capture")
                if not bool(torch.isfinite(feature).all()):
                    raise ValueError("nonfinite standard reference features")
                for layer in range(len(self.model.blocks)):
                    key, value = captures[layer]
                    if key.shape[2] != expected or not bool(torch.isfinite(key).all()) or not bool(torch.isfinite(value).all()):
                        raise ValueError("invalid context rows")
                    keys[layer].append(key)
                    values[layer].append(value)
                counts.append(expected)
                features.append(feature.detach().contiguous().clone())
        finally:
            for handle in handles:
                handle.remove()
        merged_keys = tuple(torch.cat(rows, dim=2) for rows in keys)
        merged_values = tuple(torch.cat(rows, dim=2) for rows in values)
        rng = np.random.default_rng(self.shuffle_seed)
        permutations = tuple(torch.as_tensor(rng.permutation(sum(counts)), device=key.device)
                             for key in merged_keys)
        return ContextCache(merged_keys, merged_values, permutations, ids, tuple(counts),
                            tuple(features), self.shuffle_seed)

    def _validate_context(self, context: ContextCache, tokens: Tensor) -> None:
        depth = len(self.model.blocks)
        if not (len(context.keys) == len(context.values) == len(context.value_permutations) == depth):
            raise ValueError("context depth mismatch")
        if context.token_count < 1:
            raise ValueError("empty context")
        for block, key, value, permutation in zip(self.model.blocks, context.keys, context.values,
                                                  context.value_permutations):
            expected = (1, block.attn.num_heads, context.token_count,
                        tokens.shape[-1] // block.attn.num_heads)
            if tuple(key.shape) != expected or tuple(value.shape) != expected:
                raise ValueError("context shape mismatch")
            if key.device != tokens.device or value.device != tokens.device or key.dtype != tokens.dtype or value.dtype != tokens.dtype:
                raise ValueError("context device/dtype mismatch")
            if permutation.shape != (context.token_count,) or permutation.dtype != torch.long or permutation.device != tokens.device:
                raise ValueError("invalid context permutation shape/dtype/device")

    @torch.inference_mode()
    def encode(self, images: Tensor, *, mode: str = "normal_context",
               context: ContextCache | None = None) -> Tensor:
        """Encode every image patch with no input-image token interaction.

        ``self_only`` is singleton self-attention: softmax is exactly one, so its
        attention output is its own V projection. ``shuffled_value`` keeps K
        unchanged and reorders only V using the cache's one permutation/layer.
        All modes retain the pretrained positive residual addition and MLP.
        """
        self._validate_model()
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        tokens = self._prepare(images)[:, 1:].contiguous()
        if mode != "self_only":
            if context is None:
                raise ValueError("reference context is required")
            self._validate_context(context, tokens)
        for layer, block in enumerate(self.model.blocks):
            normed = block.norm1(tokens)
            q, _, own_value = self._qkv(block.attn, normed)
            if mode == "self_only":
                result = own_value
            else:
                key, value = context.keys[layer], context.values[layer]
                if mode == "shuffled_value":
                    value = value.index_select(2, context.value_permutations[layer])
                chunk = self.query_chunk_size or q.shape[2]
                # Preserve FP32 projections/residuals; only external attention
                # uses the precision intervention verified by the fixed-input trace.
                attention_q, attention_k, attention_v = q.double(), key.double(), value.double()
                result = torch.cat([
                    F.scaled_dot_product_attention(attention_q[:, :, start:start + chunk], attention_k, attention_v,
                                                   dropout_p=0.0, is_causal=False)
                    for start in range(0, q.shape[2], chunk)
                ], dim=2).to(q.dtype)
            tokens = tokens + block.ls1(self._project(block.attn, result))
            tokens = tokens + block.ls2(block.mlp(block.norm2(tokens)))
        result = self.model.norm(tokens)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("nonfinite conditioned features")
        return result.contiguous()


if __name__ == "__main__":
    raise SystemExit("Library only. Run test_normal_context_encoder.py for synthetic CPU checks.")
