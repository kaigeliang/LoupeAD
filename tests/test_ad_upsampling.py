"""Synthetic invariants for the exact scoring and same-weight intervention."""
import types
import unittest
import numpy as np
import torch
from research.diagnostics.ad_upsampling import cosine_nn, masked_nn, top1_score, SameAttention


class UpsamplingTests(unittest.TestCase):
    def test_exact_cosine_and_chunk_invariance(self):
        torch.manual_seed(17)
        q=torch.randn(11,8);b=torch.randn(7,8)
        expected=1-torch.nn.functional.cosine_similarity(q[:,None],b[None],dim=-1).max(1).values
        torch.testing.assert_close(cosine_nn(q,b,chunk=3),expected)
        torch.testing.assert_close(cosine_nn(q,b,chunk=1),cosine_nn(q,b,chunk=11))

    def test_mask_and_top_percent(self):
        q=torch.eye(2);b=q[:1];keep=torch.tensor([True,False])
        self.assertTrue(torch.equal(masked_nn(q,b,keep),torch.zeros(2)))
        self.assertEqual(top1_score(np.arange(99)),98)
        self.assertEqual(top1_score(np.arange(200)),198.5)

    def test_zero_vectors_refused(self):
        with self.assertRaises(ValueError): cosine_nn(torch.zeros(1,2),torch.ones(1,2))

    def test_same_attention_not_reestimated_from_scores(self):
        weights=torch.tensor([[[.75,.25],[.1,.9]]])
        class Attention:
            def forward(self,query,key,value,**kwargs):return weights@value,weights
        module=Attention();model=types.SimpleNamespace(cross_decode=types.SimpleNamespace(cross_attn=module))
        bridge=SameAttention(model);bridge.arm(torch.tensor([.2,.8]))
        values=torch.tensor([[[1.,2.],[5.,6.]]])
        features,_=module.forward(None,None,values)
        torch.testing.assert_close(features,weights@values)
        torch.testing.assert_close(bridge.weighted_scores,torch.tensor([.35,.74]))
        self.assertEqual(bridge.checks['max_feature_error'],0)


if __name__=='__main__':unittest.main()
