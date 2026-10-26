"""CUDA backend behavioral parity; skipped when CUDA is unavailable."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import unittest
import numpy as np
import context_normal_core as core
import context_normal_gpu as gpu
try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:
    CUDA = False


def batch(seed, n=35, tied=False):
    rng = np.random.default_rng(seed)
    def unit(dim):
        x = rng.standard_normal((n, dim)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        if tied:
            x[:] = x[0]
        return x
    return core.TokenBatch(np.array([(0, i//7+2, i%7+2) for i in range(n)], np.int32),
                          unit(1536), unit(384), np.ones(n, bool), ['valid']*n, np.ones(n, bool))


@unittest.skipUnless(CUDA, 'CUDA unavailable')
class CudaTests(unittest.TestCase):
    def check(self, q, donors, exclude=None):
        bank = gpu.CudaBank(donors)
        result = bank.search(q, exclude)
        for arm, mode in [('CenterNormal', 'center'), ('ContextNormal', 'context'), ('ShuffledPair', 'shuffled')]:
            gpu.compare(core.search_two(q, donors, mode, exclude), result[arm])
        return bank, result

    def donors(self, tied=False):
        return [core.DonorImage(f'd{i}', f'g{i}', batch(i, tied=tied), np.arange(34, -1, -1)) for i in range(4)]

    def test_random_chunks_and_nonempty_tail(self):
        self.check(batch(55), self.donors())

    def test_exact_ties_and_lexicographic_cells(self):
        donors = self.donors(True)
        for d in donors:
            d.tokens = batch(1, tied=True)
            d.tokens.cells = d.tokens.cells[::-1].copy()
        bank, _ = self.check(batch(1, tied=True), donors[::-1])
        self.assertGreater(bank.stats['cpu_donor_chunk_replays'], 0)

    def test_group_exclusion_and_same_group_competition(self):
        donors = self.donors()
        donors[1].group_id = donors[0].group_id
        self.check(batch(6), donors)
        self.check(batch(6), donors, 'g0')
        self.check(batch(6), donors[:2], 'g0')

    def test_invalid_query_empty_bank_and_paired_center(self):
        q = batch(11); q.valid[[0, 32]] = False
        q.reasons[0] = q.reasons[32] = 'zero_sector_norm'
        donors = self.donors()
        donors[0].tokens.valid[:] = False
        donors[1].tokens.center_valid[::2] = False
        self.check(q, donors)

    def test_near_ties_at_donor_and_group_boundaries(self):
        q = batch(1, tied=True); donors = self.donors(True)
        for i, d in enumerate(donors):
            d.tokens = batch(1, tied=True)
            d.tokens.context[:, i] += np.float32(1e-6)
            d.tokens.context /= np.linalg.norm(d.tokens.context, axis=1, keepdims=True)
            d.tokens.center[:, i] += np.float32(1e-6)
            d.tokens.center /= np.linalg.norm(d.tokens.center, axis=1, keepdims=True)
        self.check(q, donors)


if __name__ == '__main__':
    unittest.main()
