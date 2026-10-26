"""Exhaustive CUDA search for ContextNormal; no CUDA initialization on import.

Selection is FP32, with TF32 disabled. Numerically close donor/cell choices are
replayed with the original CPU chunk GEMM. This is a tested numerical-compatible
backend, not a claim of bitwise equivalence on every possible input.
"""
import numpy as np
import context_normal_core as core

ATOL = 2e-5


class CudaBank:
    def __init__(self, donors, device='cuda:0'):
        import torch
        self.torch = torch
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        self.device = device
        self.donors = sorted(donors, key=lambda d: d.image_id)
        core.require(len({d.image_id for d in donors}) == len(donors), 'duplicate donor image')
        self.indices = []
        for d in self.donors:
            t = d.tokens
            core.require(len({tuple(c) for c in t.cells}) == len(t.cells), 'duplicate donor cell')
            ix = np.flatnonzero(t.valid)
            ix = ix[np.lexsort((t.cells[ix, 2], t.cells[ix, 1], t.cells[ix, 0]))]
            self.indices.append(ix)
            p = np.asarray(d.permutation)
            core.require(p.shape == (len(t.cells),) and np.issubdtype(p.dtype, np.integer)
                         and np.array_equal(np.sort(p), np.arange(len(t.cells))), 'invalid frozen permutation')
        self.width = max(2, max(map(len, self.indices), default=0))
        self.banks = {}
        self.mask = torch.zeros((len(donors), self.width), dtype=torch.bool, device=device)
        for mode, attr, dim in [('center', 'center', 384), ('context', 'context', 1536)]:
            bank = torch.zeros((len(donors), self.width, dim), dtype=torch.float32, device=device)
            for i, (d, ix) in enumerate(zip(self.donors, self.indices)):
                if len(ix):
                    bank[i, :len(ix)] = torch.as_tensor(getattr(d.tokens, attr)[ix], device=device)
                    self.mask[i, :len(ix)] = True
            self.banks[mode] = bank.flatten(0, 1).T.contiguous()
            del bank
        self.stats = dict(gpu_chunks=0, cpu_donor_chunk_replays=0, queries=0)

    def _selection(self, query, mode, exclude_group):
        torch = self.torch
        n, nd = len(query.cells), len(self.donors)
        selected = np.full((n, nd), np.inf, np.float32)
        cells = np.zeros((n, nd), np.int64)
        values = query.center if mode == 'center' else query.context
        eligible = np.array([d.group_id != exclude_group and len(ix) > 0
                             for d, ix in zip(self.donors, self.indices)])
        group_members = {}
        for i, d in enumerate(self.donors):
            if eligible[i]:
                group_members.setdefault(d.group_id, []).append(i)
        for start in range(0, n, 32):
            qi = np.arange(start, min(n, start + 32))
            qi = qi[query.valid[qi]]
            if not len(qi):
                continue
            with torch.inference_mode():
                q = torch.as_tensor(values[qi], device=self.device)
                distance = (1 - q @ self.banks[mode]).clamp_min_(0).reshape(len(qi), nd, self.width)
                distance.masked_fill_(~self.mask[None], float('inf'))
                near = torch.topk(distance, 2, dim=-1, largest=False, sorted=True)
                ds = near.values.cpu().numpy()
                ki = near.indices[..., 0].cpu().numpy()
                del distance, near, q
            core.require(np.isfinite(ds[:, eligible, 0]).all(), 'nonfinite_computation')
            chosen = ds[..., 0].copy()
            chosen[:, ~eligible] = np.inf
            replayed = set()

            def replay(di):
                if di in replayed or not eligible[di]:
                    return
                d, ix = self.donors[di], self.indices[di]
                bank = (d.tokens.center if mode == 'center' else d.tokens.context)[ix]
                cpu = np.maximum(np.float32(0), np.float32(1) - values[qi] @ bank.T)
                core.require(np.isfinite(cpu).all(), 'nonfinite_computation')
                ki[:, di] = cpu.argmin(axis=1)
                chosen[:, di] = cpu[np.arange(len(qi)), ki[:, di]]
                replayed.add(di)

            # Replay a complete original-sized chunk, preserving CPU tie order.
            for di in np.flatnonzero(eligible):
                if np.any(ds[:, di, 1] - ds[:, di, 0] <= 2 * ATOL):
                    replay(int(di))
            # Cover same-group winner and first/second/third-group boundaries.
            for row in range(len(qi)):
                winners = []
                for members in group_members.values():
                    order = sorted(members, key=lambda i: (chosen[row, i], self.donors[i].image_id))
                    if len(order) > 1 and chosen[row, order[1]] - chosen[row, order[0]] <= 2 * ATOL:
                        for di in order:
                            if chosen[row, di] - chosen[row, order[0]] <= 2 * ATOL:
                                replay(di)
                        order = sorted(members, key=lambda i: (chosen[row, i], self.donors[i].image_id))
                    winners.append(order[0])
                winners.sort(key=lambda i: (chosen[row, i], self.donors[i].image_id))
                if len(winners) >= 2:
                    # All contenders close to either of the two selected slots.
                    anchor = [chosen[row, i] for i in winners[:2]]
                    for a in anchor:
                        close = [i for i in winners if abs(float(chosen[row, i]) - float(a)) <= 2 * ATOL]
                        if len(close) > 1:
                            for di in close:
                                replay(di)
            selected[qi] = chosen
            for di in np.flatnonzero(eligible):
                cells[qi, di] = self.indices[di][ki[:, di]]
            self.stats['gpu_chunks'] += 1
            self.stats['cpu_donor_chunk_replays'] += len(replayed)
        self.stats['queries'] += int(query.valid.sum())
        return selected, cells

    def search(self, query, exclude_group=None):
        selections = {mode: self._selection(query, mode, exclude_group) for mode in ('center', 'context')}
        output = {}
        for arm, mode in [('CenterNormal', 'center'), ('ContextNormal', 'context'), ('ShuffledPair', 'shuffled')]:
            distances, cells = selections['center' if mode == 'center' else 'context']
            n = len(query.cells)
            C, R = np.full(n, np.nan), np.full(n, np.nan)
            valid, reasons, records = np.zeros(n, bool), list(query.reasons), [[] for _ in range(n)]
            for j in np.flatnonzero(query.valid):
                groups, chosen = set(), []
                for di in np.argsort(distances[j], kind='stable'):
                    if not np.isfinite(distances[j, di]):
                        break
                    d = self.donors[di]
                    if d.group_id in groups:
                        continue
                    groups.add(d.group_id)
                    k = int(cells[j, di]); ck = int(d.permutation[k]) if mode == 'shuffled' else k
                    cell, center_cell = d.tokens.cells[k], d.tokens.cells[ck]
                    selected = float(distances[j, di])
                    chosen.append(dict(image_id=d.image_id, group_id=d.group_id,
                        tile=int(cell[0]), row=int(cell[1]), col=int(cell[2]),
                        center_tile=int(center_cell[0]), center_row=int(center_cell[1]), center_col=int(center_cell[2]),
                        d_ctx=selected if mode != 'center' else core._distance(query.context[j], d.tokens.context[k]),
                        d_ctr=selected if mode == 'center' else core._distance(query.center[j], d.tokens.center[ck]),
                        selection_distance=selected, paired_center_valid=bool(d.tokens.center_valid[ck])))
                    if len(chosen) == 2:
                        break
                records[j] = chosen
                if len(chosen) < 2:
                    reasons[j] = 'fewer_than_two_donor_groups'
                elif not all(x['paired_center_valid'] for x in chosen):
                    reasons[j] = 'invalid_paired_center'
                else:
                    C[j], R[j] = max(x['d_ctx'] for x in chosen), max(x['d_ctr'] for x in chosen)
                    if not np.isfinite(C[j]) or not np.isfinite(R[j]):
                        reasons[j] = 'nonfinite_computation'
                    else:
                        valid[j], reasons[j] = True, 'valid'
            output[arm] = core.MatchResult(C, R, valid, reasons, records)
        return output


def compare(cpu, gpu):
    """Identity is exact, floating distances are tolerance checked, never rounded."""
    core.require(np.array_equal(cpu.valid, gpu.valid) and cpu.reasons == gpu.reasons, 'parity valid/reasons')
    keys = ('image_id', 'group_id', 'tile', 'row', 'col', 'center_tile', 'center_row', 'center_col', 'paired_center_valid')
    core.require([[tuple(r[k] for k in keys) for r in rows] for rows in cpu.donors] ==
                 [[tuple(r[k] for k in keys) for r in rows] for rows in gpu.donors], 'parity donor identity')
    errors = []
    for a, b in ((cpu.C, gpu.C), (cpu.R, gpu.R)):
        core.require(np.allclose(a, b, atol=ATOL, rtol=0, equal_nan=True), 'parity distances')
        finite = np.isfinite(a) & np.isfinite(b)
        errors.append(float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.)
    return dict(donor_identity_equal=True, valid_reasons_equal=True, max_abs_error=max(errors), atol=ATOL)
