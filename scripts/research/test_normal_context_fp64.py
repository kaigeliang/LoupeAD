"""Synthetic CPU checks; no pretrained models, images, downloads or GPU calls."""

from __future__ import annotations

import io
import hashlib
import unittest

import numpy as np
import torch
from torch import nn

from normal_context_fp64 import ContextCache, FixedNormalContextEncoder


class ToyAttention(nn.Module):
    def __init__(self, width=12, heads=3):
        super().__init__()
        self.num_heads = heads
        self.scale = (width // heads) ** -0.5
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.proj_drop = nn.Dropout(0.3)

    def forward(self, tokens):
        b, n, c = tokens.shape
        q, k, v = self.qkv(tokens).reshape(b, n, 3, self.num_heads, c // self.num_heads).unbind(2)
        q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
        weights = ((q @ k.transpose(-2, -1)) * self.scale).softmax(-1)
        mixed = (weights @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(mixed))


class ToyScale(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gamma = nn.Parameter(torch.linspace(0.2, 0.9, width))

    def forward(self, tokens):
        return tokens * self.gamma


class ToyBlock(nn.Module):
    def __init__(self, width=12):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = ToyAttention(width)
        self.ls1, self.ls2 = ToyScale(width), ToyScale(width)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                 nn.Dropout(0.2), nn.Linear(2 * width, width))

    def forward(self, tokens):
        tokens = tokens + self.ls1(self.attn(self.norm1(tokens)))
        return tokens + self.ls2(self.mlp(self.norm2(tokens)))


class ToyPatchEmbed(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj = nn.Conv2d(3, width, kernel_size=2, stride=2)
        self.norm = nn.Identity()

    def forward(self, images):
        return self.proj(images).flatten(2).transpose(1, 2)


class ToyDino(nn.Module):
    """Small DINO-style model with independently written explicit attention."""

    def __init__(self, width=12, depth=3):
        super().__init__()
        self.embed_dim = width
        self.num_register_tokens = 0
        self.register_tokens = None
        self.chunked_blocks = False
        self.patch_embed = ToyPatchEmbed(width)
        self.cls_token = nn.Parameter(torch.randn(1, 1, width))
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + 64, width) * 0.1)
        self.blocks = nn.ModuleList(ToyBlock(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)

    def prepare_tokens_with_masks(self, images, masks=None):
        assert masks is None
        patches = self.patch_embed(images)
        tokens = torch.cat((self.cls_token.expand(images.shape[0], -1, -1), patches), dim=1)
        return tokens + self.pos_embed[:, :tokens.shape[1]]

    def get_intermediate_layers(self, images, n=1, norm=True):
        assert n == 1
        tokens = self.prepare_tokens_with_masks(images)
        for block in self.blocks:
            tokens = block(tokens)
        return ((self.norm(tokens) if norm else tokens)[:, 1:],)


class NormalContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261103)
        self.model = ToyDino().double().eval().requires_grad_(False)
        self.encoder = FixedNormalContextEncoder(self.model, shuffle_seed=20261103, query_chunk_size=3)
        self.references = [torch.randn(1, 3, 6, 8, dtype=torch.float64),
                           torch.randn(1, 3, 8, 8, dtype=torch.float64)]
        self.query = torch.randn(2, 3, 6, 8, dtype=torch.float64)
        self.cache = self.encoder.capture_context(self.references, reference_ids=["ref-a", "ref-b"])

    def assertClose(self, actual, expected, tolerance=2e-12):
        self.assertEqual(actual.shape, expected.shape)
        self.assertLessEqual(float((actual - expected).abs().max()), tolerance)

    def test_fp32_model_uses_double_external_attention_and_casts_back(self):
        from unittest.mock import patch
        from torch.nn import functional as F
        self.model.float()
        refs = [x.float() for x in self.references]
        query = self.query.float()
        cache = self.encoder.capture_context(refs, reference_ids=['a', 'b'])
        original = F.scaled_dot_product_attention
        seen = []
        def checked(q, k, v, **kwargs):
            self.assertEqual((q.dtype, k.dtype, v.dtype), (torch.float64,) * 3)
            seen.append(q.shape)
            return original(q, k, v, **kwargs)
        def projection_dtype(_module, args):
            self.assertEqual(args[0].dtype, torch.float32)
        handles = [block.attn.proj.register_forward_pre_hook(projection_dtype) for block in self.model.blocks]
        try:
            with patch.object(F, 'scaled_dot_product_attention', checked):
                for mode in ['normal_context', 'shuffled_value']:
                    actual = self.encoder.encode(query, mode=mode, context=cache)
                    self.assertEqual(actual.dtype, torch.float32)
            self.assertTrue(seen)
        finally:
            for handle in handles:
                handle.remove()

    def test_manual_standard_and_original_capture_parity(self):
        expected = self.model.get_intermediate_layers(self.query)[0]
        self.assertClose(self.encoder.manual_standard(self.query), expected)
        for image, cached in zip(self.references, self.cache.standard_ref_features):
            self.assertClose(cached, self.model.get_intermediate_layers(image)[0], tolerance=0)
        # Final LayerNorm, not unit normalization.
        self.assertGreater(float(expected.norm(dim=-1).min()), 3)

    def test_context_is_every_original_patch_at_every_original_layer(self):
        self.assertEqual(self.cache.reference_token_counts, (12, 16))
        self.assertEqual(self.cache.token_count, 28)
        rows = [self.model.prepare_tokens_with_masks(x) for x in self.references]
        for depth, block in enumerate(self.model.blocks):
            expected_keys, expected_values = [], []
            for tokens in rows:
                n, c = tokens.shape[1:]
                qkv = block.attn.qkv(block.norm1(tokens)).reshape(1, n, 3, 3, c // 3)
                expected_keys.append(qkv[:, 1:, 1].permute(0, 2, 1, 3))
                expected_values.append(qkv[:, 1:, 2].permute(0, 2, 1, 3))
            self.assertClose(self.cache.keys[depth], torch.cat(expected_keys, 2), tolerance=0)
            self.assertClose(self.cache.values[depth], torch.cat(expected_values, 2), tolerance=0)
            rows = [block(x) for x in rows]

    def test_conditioned_forward_independent_explicit_softmax_oracle(self):
        tokens = self.model.prepare_tokens_with_masks(self.query)[:, 1:]
        for depth, block in enumerate(self.model.blocks):
            b, n, c = tokens.shape
            q = block.attn.qkv(block.norm1(tokens)).reshape(b, n, 3, 3, c // 3)[:, :, 0]
            q = q.permute(0, 2, 1, 3)
            logits = q @ self.cache.keys[depth].transpose(-2, -1) / (c // 3) ** 0.5
            context = logits.softmax(-1) @ self.cache.values[depth]
            attention = block.attn.proj(context.transpose(1, 2).reshape(b, n, c))
            tokens = tokens + block.ls1(attention)
            tokens = tokens + block.ls2(block.mlp(block.norm2(tokens)))
        self.assertClose(self.encoder.encode(self.query, context=self.cache), self.model.norm(tokens))

    def test_self_only_matches_full_diagonal_attention_oracle(self):
        tokens = self.model.prepare_tokens_with_masks(self.query)[:, 1:]
        for block in self.model.blocks:
            b, n, c = tokens.shape
            q, k, v = block.attn.qkv(block.norm1(tokens)).reshape(b, n, 3, 3, c // 3).unbind(2)
            q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
            logits = (q @ k.transpose(-2, -1)) * block.attn.scale
            logits.masked_fill_(~torch.eye(n, dtype=torch.bool), float("-inf"))
            attention = (logits.softmax(-1) @ v).transpose(1, 2).reshape(b, n, c)
            tokens = tokens + block.ls1(block.attn.proj(attention))
            tokens = tokens + block.ls2(block.mlp(block.norm2(tokens)))
        self.assertClose(self.encoder.encode(self.query, mode="self_only"), self.model.norm(tokens))

    def test_other_query_patches_do_not_change_protected_token(self):
        altered = self.query.clone() * 2 + 7
        altered[:, :, 2:4, 4:6] = self.query[:, :, 2:4, 4:6]
        protected = 1 * 4 + 2
        for mode in ("normal_context", "shuffled_value", "self_only"):
            original = self.encoder.encode(self.query, mode=mode, context=self.cache)
            edited = self.encoder.encode(altered, mode=mode, context=self.cache)
            self.assertClose(original[:, protected], edited[:, protected], tolerance=0)
            self.assertGreater(float((original[:, 0] - edited[:, 0]).abs().max()), 1e-4)
        # The original contextual model is not accidentally locally invariant.
        self.assertGreater(float((self.encoder.manual_standard(self.query)[:, protected] -
                                  self.encoder.manual_standard(altered)[:, protected]).abs().max()), 1e-4)

    def test_query_cls_is_not_read(self):
        outputs = {mode: self.encoder.encode(self.query, mode=mode, context=self.cache)
                   for mode in ("normal_context", "shuffled_value", "self_only")}
        with torch.no_grad():
            self.model.cls_token.add_(200)
        for mode, before in outputs.items():
            self.assertClose(self.encoder.encode(self.query, mode=mode, context=self.cache), before, tolerance=0)

    def test_joint_permutation_is_null_but_value_only_is_not(self):
        permuted = self.cache.jointly_permuted(seed=781)
        for mode in ("normal_context", "shuffled_value"):
            self.assertClose(self.encoder.encode(self.query, mode=mode, context=self.cache),
                             self.encoder.encode(self.query, mode=mode, context=permuted))
        normal = self.encoder.encode(self.query, context=self.cache)
        shuffled = self.encoder.encode(self.query, mode="shuffled_value", context=self.cache)
        self.assertGreater(float((normal - shuffled).abs().max()), 1e-4)
        rng = np.random.default_rng(20261103)
        for permutation in self.cache.value_permutations:
            np.testing.assert_array_equal(permutation.numpy(), rng.permutation(28))

    def test_query_chunking_batching_and_repeated_reference_are_consistent(self):
        unchunked = FixedNormalContextEncoder(self.model, query_chunk_size=None)
        for mode in ("normal_context", "shuffled_value", "self_only"):
            expected = self.encoder.encode(self.query, mode=mode, context=self.cache)
            self.assertClose(expected, unchunked.encode(self.query, mode=mode, context=self.cache))
            separate = torch.cat([self.encoder.encode(x[None], mode=mode, context=self.cache)
                                  for x in self.query], 0)
            self.assertClose(expected, separate)
            bank_features = self.encoder.encode(self.references[0], mode=mode, context=self.cache)
            as_query = self.encoder.encode(self.references[0].clone(), mode=mode, context=self.cache)
            self.assertClose(bank_features, as_query, tolerance=0)

    def test_tensor_only_serialization_roundtrip_and_export_isolation(self):
        state = self.cache.to_state()
        output = io.BytesIO()
        torch.save(state, output)
        output.seek(0)
        restored = ContextCache.from_state(torch.load(output, weights_only=True), device="cpu")
        self.assertEqual(restored.metadata(), self.cache.metadata())
        metadata = self.cache.metadata()
        self.assertEqual(metadata["token_count"], 28)
        self.assertEqual(metadata["layers"][0]["key"]["sha256"],
                         hashlib.sha256(self.cache.keys[0].numpy().tobytes()).hexdigest())
        for mode in ("normal_context", "shuffled_value"):
            self.assertClose(self.encoder.encode(self.query, mode=mode, context=self.cache),
                             self.encoder.encode(self.query, mode=mode, context=restored), tolerance=0)
        state["keys"][0].add_(1)
        self.assertFalse(torch.equal(state["keys"][0], self.cache.keys[0]))

    def test_no_state_or_torch_rng_mutation(self):
        before = {name: value.clone() for name, value in self.model.state_dict().items()}
        rng = torch.get_rng_state().clone()
        second = self.encoder.capture_context(self.references, reference_ids=["ref-a", "ref-b"])
        for mode in ("normal_context", "shuffled_value", "self_only"):
            self.encoder.encode(self.query, mode=mode, context=second)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for name, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value), name)
        self.assertFalse(any(layer.attn.qkv._forward_hooks for layer in self.model.blocks))

    def test_invalid_inputs_and_hook_cleanup(self):
        with self.assertRaises(ValueError):
            self.encoder.capture_context([])
        with self.assertRaises(ValueError):
            self.encoder.capture_context(self.references, reference_ids=["same", "same"])
        with self.assertRaises(ValueError):
            self.encoder.capture_context([self.references[0], torch.zeros(3, 4, 4)])
        self.assertFalse(any(layer.attn.qkv._forward_hooks for layer in self.model.blocks))
        with self.assertRaises(ValueError):
            self.encoder.encode(self.query)
        with self.assertRaises(ValueError):
            self.encoder.encode(self.query, mode="unknown", context=self.cache)
        with self.assertRaises(ValueError):
            self.encoder.encode(self.query[:, :, :, :-1], mode="self_only")
        state = self.cache.to_state()
        state["value_permutations"][0][0] = state["value_permutations"][0][1]
        with self.assertRaises(ValueError):
            ContextCache.from_state(state)
        self.model.train()
        with self.assertRaises(ValueError):
            self.encoder.encode(self.query, mode="self_only")
        self.model.eval().requires_grad_(True)
        with self.assertRaises(ValueError):
            FixedNormalContextEncoder(self.model)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
