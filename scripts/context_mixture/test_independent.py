"""B authored CPU oracles for A core; synthetic RGB/features only."""
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image
import torch

SOURCE = Path(__file__).with_name('core.py')
spec = importlib.util.spec_from_file_location('a_context_core', SOURCE)
core = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = core
spec.loader.exec_module(core)
torch.set_num_threads(3)


def resize448(image):
    w, h = image.size
    ow, oh = (448, int(448 * h / w)) if w <= h else (int(448 * w / h), 448)
    return image.resize((ow, oh), Image.Resampling.BICUBIC)


class IndependentCoreTests(unittest.TestCase):
    def test_native_mask_covers_fine_receptive_support_not_just_self_box(self):
        rng = np.random.default_rng(193)
        for h, w in ((1168, 1284), (1070, 1404), (1000, 1000), (1024, 1024)):
            rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
            g = core.geometry(rgb, resize448)
            # Test the fine RGB dependency footprint independently of the mask
            # implementation: arbitrary changes OUTSIDE the pre-mask must not
            # affect any raw/stem support INSIDE the inspected region.
            original_fine = core.fine_rgb(rgb, g)
            for box in core.regions(g.field_hw):
                y0, x0, y1, x1 = box
                masked, metadata = core.masked_input(rgb, resize448, g, box)
                ay, ax, by, bx = metadata['original_premask']
                altered = 255 - rgb
                altered[ay:by, ax:bx] = rgb[ay:by, ax:bx]
                changed_fine = core.fine_rgb(altered, g)
                # Reflection maps any outside-edge index to an inside index.
                ys = np.pad(np.arange(g.fine_hw[0]), (5, 5), mode='reflect')[4*y0:4*(y1-1)+14]
                xs = np.pad(np.arange(g.fine_hw[1]), (5, 5), mode='reflect')[4*x0:4*(x1-1)+14]
                np.testing.assert_array_equal(original_fine[np.ix_(ys, xs)], changed_fine[np.ix_(ys, xs)])
                center_altered = rgb.copy()
                center_altered[ay:by, ax:bx] ^= np.uint8(255)
                again, _ = core.masked_input(center_altered, resize448, g, box)
                self.assertTrue(torch.equal(masked, again))

    def test_raw_order_and_stem_direct_dot_oracle(self):
        rgb = np.arange(45*61*3, dtype=np.uint8).reshape(45, 61, 3)
        g = core.Geometry((45, 61), (28, 37), (28, 28))
        weight = torch.zeros(384, 3, 14, 14)
        bias = torch.arange(384, dtype=torch.float32) / 100
        for k in range(384):
            weight[k, k % 3, (k // 3) % 14, (k // 42) % 14] = (k % 7 + 1) / 10
        raw, stem = core.detail(rgb, g, weight, bias)
        fine = np.array(Image.fromarray(rgb).resize((74, 56), Image.Resampling.BICUBIC))[:, :56].astype(np.float32)/255
        norm = (fine - np.asarray(core.MEAN, np.float32)) / np.asarray(core.STD, np.float32)
        padded = np.pad(norm, ((5, 5), (5, 5), (0, 0)), mode='reflect')
        for y, x in ((0, 0), (5, 6), (13, 13)):
            np.testing.assert_array_equal(raw[y, x], fine[4*y:4*y+4, 4*x:4*x+4].reshape(-1))
            expected = []
            for k in range(384):
                expected.append(float(padded[4*y+(k//3)%14, 4*x+(k//42)%14, k%3]) * ((k%7+1)/10) + float(bias[k]))
            np.testing.assert_allclose(stem[y, x], expected, atol=6e-7, rtol=6e-7)

    def test_all_eight_new_heads_against_scalar_region_oracle(self):
        rng = np.random.default_rng(971)
        g = core.Geometry((28, 28), (14, 14), (14, 14))
        shape = g.field_hw
        q = tuple(torch.from_numpy(rng.normal(size=(*shape, d))) for d in (3, 5))
        ref = tuple(torch.from_numpy(rng.normal(size=(4, *shape, d))) for d in (3, 5))
        lq = tuple(x + .3 for x in q)
        lr = tuple(x * .8 for x in ref)
        variances, lowv = [.3, 1.7], [.7, .9]
        prior = rng.dirichlet(np.ones(4), size=16)
        leaky = np.tile(np.array([.2, .1, .6, .1]), (16, 1))
        maps, rows = core.compare(q, ref, variances, np.log(prior), np.log(leaky), g, lq, lr, lowv)
        def energy(qq, rr, vv):
            return sum(.5 * np.mean((rr[k].numpy() - qq[k].numpy()[None])**2, axis=-1)/vv[k] for k in range(2))
        energy_hi, energy_lo = energy(q, ref, variances), energy(lq, lr, lowv)
        for b, (y0, x0, y1, x1) in enumerate(core.regions(shape)):
            block = (slice(y0, y1), slice(x0, x1))
            e = energy_hi[:, y0:y1, x0:x1]
            expected = {}
            for arm, en, pr in [('ContextMixture', e, prior[b]), ('UniformMixture', e, np.full(4, .25)),
                                ('LeakyPrior', e, leaky[b]), ('LoDetail', energy_lo[:, y0:y1, x0:x1], prior[b])]:
                mean = np.array([sum(float(v) for v in field.ravel())/field.size for field in en])
                unnorm = pr * np.exp(-mean)
                w = unnorm / unnorm.sum()
                kl = sum(float(wj)*np.log(float(wj/pj)) for wj, pj in zip(w, pr))
                residual = sum(float(wj) * field for wj, field in zip(w, en))
                expected[arm] = residual + kl
                if arm == 'ContextMixture':
                    expected['ResidualOnly'] = residual
            expected['HardContext'] = e[int(np.argmax(prior[b]))]
            expected['DetailMin'] = e[int(np.argmin(e.mean((1, 2))))]
            proto = sum(.5 * np.mean((q[k].numpy()[block] - sum(float(pj)*r[y0:y1, x0:x1] for pj, r in zip(prior[b], ref[k].numpy())))**2, axis=-1)/variances[k] for k in range(2))
            expected['PrototypeMean'] = proto
            for arm in core.NEW_ARMS:
                np.testing.assert_allclose(maps[arm][block], expected[arm], rtol=2e-13, atol=2e-13)
        self.assertGreater(np.max(abs(maps['ContextMixture']-maps['DetailMin'])), .01)

    def test_source_loo_keep_median_not_pixel_pool_and_floors(self):
        rng = np.random.default_rng(777)
        g = core.Geometry((28, 56), (14, 28), (14, 28))
        shape = g.field_hw
        source_ids = [f'source-{i}' for i in range(4) for _ in range(8)]
        ref = tuple(torch.from_numpy(rng.normal(size=(32, *shape, d))) for d in (2, 4))
        q = [(ref[0][8*i], ref[1][8*i]) for i in range(4)]
        contexts = np.zeros((32, 16, 4))
        for j in range(32):
            contexts[j, :, j//8] = 1
        qc = contexts[[0, 8, 16, 24]]
        keeps = [np.array([[True, False]]), np.array([[False, True]]), np.ones((1, 2), bool), np.array([[True, False]])]
        actual, records = core.fit_variances(q, ref, qc, contexts, keeps, source_ids, g)
        vals = [[], []]
        for i in range(4):
            # All other-source contexts tie: lexicographic path then angle0.
            j = 8 if i == 0 else 0
            keep = np.repeat(np.repeat(keeps[i], 7, axis=0), 7, axis=1)
            for box in core.regions(shape):
                y0, x0, y1, x1 = box
                mask = keep[y0:y1, x0:x1]
                if not mask.any():
                    continue
                for group in (0, 1):
                    residual = (q[i][group].numpy()[y0:y1, x0:x1] - ref[group][j].numpy()[y0:y1, x0:x1])**2
                    vals[group].append(float(residual.mean(-1)[mask].mean()))
        np.testing.assert_allclose(actual, [np.median(v) for v in vals], atol=2e-15, rtol=2e-15)
        self.assertTrue(all(r['query_source'] != r['selected_source'] for r in records))
        zeros = tuple(torch.zeros_like(r) for r in ref)
        zq = [(zeros[0][8*i], zeros[1][8*i]) for i in range(4)]
        floors, _ = core.fit_variances(zq, zeros, qc, contexts, keeps, source_ids, g)
        self.assertEqual(floors, [(1/255)**2, 1e-12])

    def test_prior_and_gibbs_permutation_duplication_and_large_energy(self):
        rng = np.random.default_rng(17)
        q, ref = rng.normal(size=(16, 9)), rng.normal(size=(4, 16, 9))
        lp, _ = core.log_prior(q, ref)
        ids = [3, 1, 0, 2]
        perm, _ = core.log_prior(q, ref[ids])
        np.testing.assert_allclose(lp[:, ids], perm, atol=1e-13)
        energy = rng.uniform(size=(4, 7, 7)) + 1e12
        r, c, rows = core.gibbs(energy, lp, (7, 7))
        rr, cc, _ = core.gibbs(np.concatenate([energy, energy]), np.concatenate([lp-np.log(2), lp-np.log(2)], axis=1), (7, 7))
        np.testing.assert_allclose(r+c, rr+cc, rtol=1e-13, atol=1e-13)
        self.assertTrue(all(row['KL'] >= 0 for row in rows))
        with self.assertRaises(ValueError):
            core.normalize_cls(np.zeros((16, 9)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
