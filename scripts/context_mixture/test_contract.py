"""CPU regression checks for information exclusion and frozen scientific operators."""
import unittest
import numpy as np
from PIL import Image
import torch
from . import core


def resize(im):
    h, w = im.height, im.width
    return im.resize((int(28*w/h), 28) if h <= w else (28, int(28*h/w)), Image.Resampling.BICUBIC)


class ContractTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.rng = np.random.default_rng(23)
        self.rgb = self.rng.integers(0, 256, (57, 83, 3), dtype=np.uint8)
        self.g = core.geometry(self.rgb, resize)

    def test_all_regions_exclude_original_and_cover_stem_support(self):
        cover = np.zeros(self.g.field_hw, int)
        for box in core.regions(self.g.field_hw):
            y0, x0, y1, x1 = box
            cover[y0:y1, x0:x1] += 1
            a, metadata = core.masked_input(self.rgb, resize, self.g, box)
            original = metadata['original_premask']
            changed = self.rgb.copy()
            ay, ax, by, bx = original
            changed[ay:by, ax:bx] = 255-changed[ay:by, ax:bx]
            b, _ = core.masked_input(changed, resize, self.g, box)
            self.assertTrue(torch.equal(a, b))
            hy0, hx0, hy1, hx1 = metadata['whole_hole']
            self.assertTrue(torch.equal(a[:, hy0:hy1, hx0:hx1], torch.zeros_like(a[:, hy0:hy1, hx0:hx1])))
            fh, fw = self.g.fine_hw
            self.assertLessEqual(2*hy0, max(0, 4*y0-5))
            self.assertLessEqual(2*hx0, max(0, 4*x0-5))
            self.assertGreaterEqual(2*hy1, min(fh, 4*(y1-1)+9))
            self.assertGreaterEqual(2*hx1, min(fw, 4*(x1-1)+9))
        np.testing.assert_array_equal(cover, 1)

    def test_detail_raw_and_projection_against_independent_patch_dot(self):
        weight = torch.from_numpy(self.rng.normal(0, .01, (384, 3, 14, 14)).astype(np.float32))
        bias = torch.from_numpy(self.rng.normal(0, .01, 384).astype(np.float32))
        raw, stem = core.detail(self.rgb, self.g, weight, bias)
        image = core.fine_rgb(self.rgb, self.g)
        normalized = (image-np.array(core.MEAN, np.float32))/np.array(core.STD, np.float32)
        padded = np.pad(normalized.transpose(2, 0, 1), ((0, 0), (5, 5), (5, 5)), mode='reflect')
        for y, x in [(0, 0), (3, 5), (self.g.field_hw[0]-1, self.g.field_hw[1]-1)]:
            np.testing.assert_array_equal(raw[y, x].numpy(), image[4*y:4*y+4, 4*x:4*x+4].reshape(48))
            patch = padded[:, 4*y:4*y+14, 4*x:4*x+14]
            expected = np.einsum('cij,kcij->k', patch, weight.numpy())+bias.numpy()
            np.testing.assert_allclose(stem[y, x].numpy(), expected, rtol=1e-5, atol=2e-6)

    def test_prior_is_normalized_and_depends_only_on_context(self):
        q = self.rng.normal(size=(16, 6))
        r = self.rng.normal(size=(32, 16, 6))
        lp, _ = core.log_prior(q, r)
        np.testing.assert_allclose(np.exp(lp).sum(1), 1, atol=1e-14)
        perm = self.rng.permutation(32)
        lp2, _ = core.log_prior(q, r[perm])
        np.testing.assert_allclose(lp2, lp[:, perm], atol=1e-13)
        self.assertTrue(np.isfinite(lp).all())

    def test_gibbs_region_shared_posterior_and_identity(self):
        e = self.rng.random((4, *self.g.field_hw))*10
        lp = np.log(np.tile(np.array([.1, .2, .3, .4]), (16, 1)))
        r, c, rows = core.gibbs(e, lp, self.g.field_hw)
        for b, (y0, x0, y1, x1) in enumerate(core.regions(self.g.field_hw)):
            local = e[:, y0:y1, x0:x1]
            energies = local.mean((1, 2))
            z = np.exp(lp[b]-energies)
            w = z/z.sum()
            np.testing.assert_allclose(r[y0:y1, x0:x1], np.sum(w[:, None, None]*local, 0), atol=1e-12)
            self.assertAlmostEqual(float((r+c)[y0:y1, x0:x1].mean()), -np.log(z.sum()), places=11)
            self.assertGreaterEqual(rows[b]['KL'], 0)
        self.assertGreater(float(np.max(r-e.min(0))), .01)

    def test_gibbs_large_energy_stability_and_complete_duplication(self):
        e = self.rng.random((4, *self.g.field_hw)) + 1e9
        lp = np.full((16, 4), -np.log(4.))
        r, c, _ = core.gibbs(e, lp, self.g.field_hw)
        rr, cc, _ = core.gibbs(np.tile(e, (2, 1, 1)), np.tile(lp-np.log(2), (1, 2)), self.g.field_hw)
        np.testing.assert_allclose(r+c, rr+cc, rtol=1e-12)

    def test_scale_source_exclusion_and_variance_units(self):
        raw = torch.from_numpy(self.rng.random((32, *self.g.field_hw, 48)).astype(np.float32))
        stem = torch.from_numpy(self.rng.random((32, *self.g.field_hw, 384)).astype(np.float32))
        context = self.rng.normal(size=(32, 16, 6))
        ids = [f'source{i}' for i in range(4) for _ in range(8)]
        query = [(raw[i], stem[i]) for i in [0, 8, 16, 24]]
        keep = [np.ones(self.g.grid, bool)]*4
        v, rows = core.fit_variances(query, (raw, stem), context[[0, 8, 16, 24]], context, keep, ids, self.g)
        self.assertEqual(len(rows), 64)
        for r in rows:
            self.assertNotEqual(r['query_source'], r['selected_source'])
        self.assertAlmostEqual(v[0], np.median([r['raw_mse'] for r in rows]), places=14)
        self.assertAlmostEqual(v[1], np.median([r['stem_mse'] for r in rows]), places=14)

    def test_energy_chunk_and_r_c_linear_postprocessing(self):
        raw = torch.from_numpy(self.rng.random((4, *self.g.field_hw, 48)).astype(np.float32))
        stem = torch.from_numpy(self.rng.random((4, *self.g.field_hw, 384)).astype(np.float32))
        query = (raw[0], stem[0])
        e = core.energies(query, (raw, stem), [.2, .3], chunk=1)
        ee = core.energies(query, (raw, stem), [.2, .3], chunk=4)
        np.testing.assert_array_equal(e, ee)
        r, c, _ = core.gibbs(e, np.full((16, 4), -np.log(4)), self.g.field_hw)
        keep = np.ones(self.g.grid, bool)
        keep[0, 0] = False
        m = core.postprocess(r+c, keep, self.g.original_hw)
        sep = core.postprocess(r, keep, self.g.original_hw)+core.postprocess(c, keep, self.g.original_hw)
        np.testing.assert_allclose(m, sep, rtol=1e-12, atol=1e-12)
        values = np.arange(1001.)
        self.assertEqual(core.top1(values), values[-10:].mean())


if __name__ == '__main__':
    unittest.main()
