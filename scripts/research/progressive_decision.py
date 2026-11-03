"""Bounded feasibility prototype, not a formally verified CUDA certificate.

Squared Euclidean distance / 2 on inherited float32 unit descriptors. Full
memory is retained. Only binary decisions may stop early; no approximate score
is presented as an exact anomaly score or heatmap.
"""
import numpy as np
import torch


def topmean(values, grid_count):
    k = max(1, int(grid_count * .01))
    # Background entries are exactly zero; also support fewer kept entries than k.
    return torch.topk(torch.cat((values, values.new_zeros(k))), k).values.mean()


def exhaustive(query, bank, qchunk=1024, bchunk=4096):
    bn = (bank * bank).sum(1)
    out = []
    for start in range(0, len(query), qchunk):
        q = query[start:start + qchunk]
        qn = (q * q).sum(1, keepdim=True)
        best = q.new_full((len(q),), float('inf'))
        for offset in range(0, len(bank), bchunk):
            b = bank[offset:offset + bchunk]
            d = ((qn + bn[None, offset:offset + bchunk] - 2 * q @ b.T) * .5).clamp_min(0)
            best = torch.minimum(best, d.min(1).values)
        out.append(best)
    return torch.cat(out)


class GroupBank:
    def __init__(self, bank, centers, assignment, guard=2e-4):
        assert bank.dtype == torch.float32 and centers.dtype == torch.float64
        assert bank.ndim == 2 and bank.shape[1] <= 384 and len(bank) > 0
        assert torch.isfinite(bank).all() and torch.isfinite(centers).all()
        assert torch.linalg.vector_norm(bank.double(), dim=1).max() <= 1.001
        assert len(assignment) == len(bank)
        assert assignment.dtype in (torch.int32, torch.int64)
        assert int(assignment.min()) >= 0 and int(assignment.max()) < len(centers)
        self.bank, self.centers, self.guard = bank, centers, guard
        self.members = [bank[assignment == j].contiguous() for j in range(len(centers))]
        assert all(len(m) for m in self.members), 'empty group'
        # Direct differences, with outward padding. All bank members are covered.
        self.radii = torch.stack([
            torch.linalg.vector_norm(m.double() - c, dim=1).max() + 1e-10
            for m, c in zip(self.members, centers)])

    def decide(self, query, grid_count, threshold, mode='guided', rounds=4,
               patch_batch=128, fallback=None, capture=False):
        assert mode in ('guided', 'uniform', 'upper_only', 'approx_one_group')
        assert len(query) > 0 and grid_count >= len(query)
        # Unit-range validation happens before timed calls in the runner.
        q64 = query.double()
        center_dist = torch.cdist(q64, self.centers, compute_mode='donot_use_mm_for_euclid_dist')
        group_lower = (torch.zeros_like(center_dist) if mode in ('upper_only', 'approx_one_group') else
                       (.5 * (center_dist - self.radii[None, :] - 1e-10).clamp_min(0).square()
                        - self.guard).clamp_min(0))
        searched = torch.zeros_like(group_lower, dtype=torch.bool)
        best = query.new_full((len(query),), float('inf'))
        pairs, history, bounds = 0, [], []

        def search(qids, gids):
            nonlocal pairs
            # Group queries into GEMMs; no one-patch kernel launches.
            for group in torch.unique(gids).tolist():
                indices = qids[gids == group]
                members = self.members[group]
                best[indices] = torch.minimum(best[indices], exhaustive(query[indices], members))
                searched[indices, group] = True
                pairs += len(indices) * len(members)

        def interval():
            unseen = group_lower.masked_fill(searched, float('inf')).min(1).values
            # Candidate subset GEMM and official full-image FAISS can round
            # differently: include BOTH error budgets when transferring bounds.
            lower = torch.minimum((best.double() - 2 * self.guard).clamp_min(0), unseen)
            upper = best.double() + 2 * self.guard
            lo = max(0., float(topmean(lower, grid_count)) - 1e-10)
            hi = float(topmean(upper, grid_count)) + 1e-10
            history.append(dict(lower=lo, upper=hi, pairs=pairs))
            if capture:
                bounds.append(torch.stack((lower, upper)).cpu().numpy())
            return lower, upper, lo, hi

        all_ids = torch.arange(len(query), device=query.device)
        search(all_ids, center_dist.argmin(1))
        for step in range(rounds + 1):
            lower, upper, lo, hi = interval()
            if mode == 'approx_one_group':
                return dict(alarm=float(topmean(best.double(), grid_count)) > threshold,
                            early=True, fallback=False, pairs=pairs, history=history, bounds=bounds)
            if hi <= threshold or (mode != 'upper_only' and lo > threshold):
                return dict(alarm=lo > threshold, early=True, fallback=False,
                            pairs=pairs, history=history, bounds=bounds)
            if step == rounds or mode == 'upper_only':
                break
            remaining = (~searched).any(1)
            if mode == 'guided':
                k = max(1, int(grid_count * .01))
                cutoff = torch.topk(torch.cat((lower, lower.new_zeros(k))), k).values[-1]
                priority = (upper - lower).masked_fill(~remaining | (upper < cutoff), -1)
                qids = torch.topk(priority, min(patch_batch, len(query))).indices
                qids = qids[priority[qids] >= 0]
            else:
                # Equal query-patch budget, deterministic cyclic scheduling.
                order = torch.roll(all_ids, -step * patch_batch)
                qids = order[remaining[order]][:patch_batch]
            if not len(qids):
                break
            gids = group_lower[qids].masked_fill(searched[qids], float('inf')).argmin(1)
            search(qids, gids)
        # Whole-image fallback uses the same baseline function and batching.
        alarm = fallback(query, grid_count, threshold)
        return dict(alarm=bool(alarm), early=False, fallback=True,
                    pairs=pairs + len(query) * len(self.bank), history=history, bounds=bounds)


def selftest():
    torch.set_num_threads(2)
    torch.manual_seed(14)
    bank = torch.nn.functional.normalize(torch.randn(97, 12), dim=1)
    assignment = torch.arange(len(bank)) % 7
    centers = torch.stack([bank[assignment == j].double().mean(0) for j in range(7)])
    index = GroupBank(bank, centers, assignment)
    query = torch.nn.functional.normalize(torch.randn(23, 12), dim=1)
    truth = ((query.double()[:, None] - bank.double()[None]) ** 2).sum(2).min(1).values / 2
    checks = 0
    for grid_count in (23, 10000):
        score = float(topmean(truth, grid_count))
        for threshold in (0., score - .01, score, score + .01, 2.):
            for mode in ('guided', 'uniform', 'upper_only'):
                def fallback(q, n, t):
                    return float(topmean(truth, n)) > t
                result = index.decide(query, grid_count, threshold, mode, fallback=fallback, capture=True)
                assert result['alarm'] == (score > threshold)
                for b in result['bounds']:
                    assert np.all(b[0] <= truth.numpy()) and np.all(truth.numpy() <= b[1])
                    checks += 1
    # Strict threshold tie must return normal; zero-distance duplicate members.
    dup = torch.tensor([[1., 0.], [1., 0.]])
    idx = GroupBank(dup, dup[:1].double(), torch.zeros(2, dtype=torch.long))
    got = idx.decide(dup[:1], 1, 0., fallback=lambda q, n, t: False, capture=True)
    assert not got['alarm'] and got['fallback']
    assert abs(float(topmean(torch.tensor([.8]), 1000)) - .08) < 1e-7
    for malformed in (torch.tensor([0, 1]), torch.tensor([-1, 0]), torch.tensor([0., 0.])):
        try:
            GroupBank(dup, dup[:1].double(), malformed)
        except AssertionError:
            pass
        else:
            raise AssertionError('invalid member assignment accepted')
    return dict(status='PASS', interval_checks=checks, cases=['direct_fp64_oracle', 'strict_ties',
                'masked_grid_topk', 'fewer_kept_than_k', 'fallback', 'duplicate_members', 'invalid_assignment'])


if __name__ == '__main__':
    import json
    print(json.dumps(selftest()))
