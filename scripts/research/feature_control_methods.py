"""Pure numerical controls on one immutable, normalized FP32 parent feature bank.

No files, models, device selection, or CUDA initialization are performed here.
``FeatureSearch.from_matcher`` reuses a caller-configured Matcher and its guard.
Search is exhaustive, not approximate. Equal *computed distances* choose the
smallest original parent row index, including across chunks/nested subsets.

``unit_sphere_euclidean`` means sqrt(2 * max(0, 1 - FP32 dot)). It is the
unit-sphere metric adaptation of normalized features, NOT exact Euclidean
distance between the stored, slightly non-unit float vectors. It is a monotone
transform of the computed cosine distance, so nearest IDs are shared. FP32 GEMM
rounding can differ across backends/chunk shapes; no bitwise parity is promised.

LDKNN density is mean(distance), not sqrt(mean(squared distance)). Its scope is
explicit (selected subset or full parent), excludes only the same token ID, and
retains other tokens with identical vectors. Scores remain signed. PatchCore
Eq. 7 is a token-max image readout; b (including the matched token itself) is an
explicit controlled parameter, not a claimed official default.
"""
from dataclasses import dataclass

import numpy as np


_SENTINEL = np.iinfo(np.int64).max


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _positive_int(value, name):
    _require(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
             and value > 0, name + " must be a positive integer")
    return int(value)


def _metric(metric):
    if metric == "euclidean":
        metric = "unit_sphere_euclidean"
    _require(metric in ("cosine", "unit_sphere_euclidean"), "unknown distance metric")
    return metric


def _ids(values, n, name, unique=True):
    a = np.asarray(values)
    _require(a.shape == (n,) and np.issubdtype(a.dtype, np.integer), name + " must be integer IDs")
    _require(np.all(a >= 0) and np.all(a < _SENTINEL), name + " out of int64 ID range")
    a = a.astype(np.int64, copy=True)
    if unique:
        _require(len(np.unique(a)) == n, name + " must be unique")
    a.flags.writeable = False
    return a


def _indices(values, n):
    if values is None:
        return np.arange(n, dtype=np.int64)
    a = np.asarray(values)
    _require(a.ndim == 1 and len(a) > 0, "bank_indices must be nonempty and one-dimensional")
    a = _ids(a, len(a), "bank_indices")
    _require(np.all(a < n), "bank index out of range")
    return np.sort(a)


@dataclass(frozen=True)
class Neighbors:
    """Distances/indices have shape [queries, k]; indices are parent row IDs.

    Conversion preserves the original cosine tie order and exact selected IDs.
    Constructing this dataclass is supported for already-validated results; the
    caller is responsible for retaining the query/bank association.
    """
    distances: np.ndarray
    indices: np.ndarray
    metric: str = "cosine"

    def to_metric(self, metric):
        target, source = _metric(metric), _metric(self.metric)
        if target == source:
            return Neighbors(self.distances.copy(), self.indices.copy(), target)
        _require(source == "cosine", "convert from the original cosine result, not a rounded inverse")
        values = np.sqrt(np.float32(2) * self.distances).astype(np.float32)
        return Neighbors(values, self.indices.copy(), target)


@dataclass(frozen=True)
class FeatureBank:
    """Owned parent storage. Do not mutate GPU storage after binding it."""
    values: object
    token_ids: np.ndarray
    search: object

    def __len__(self):
        return len(self.token_ids)


class FeatureSearch:
    """Chunked FP32 search. Torch is obtained only from an existing Matcher.

    max_similarity_bytes bounds the FP32 dot/distance block (qc * bc * 4),
    not the total live allocation. Stable top-k also uses integer tie workspace,
    float selection buffers, and O(qc*k) candidates. The existing Matcher guard
    enforces the total GPU allocated limit. A resident parent bank is reused.
    """
    def __init__(self, query_chunk=128, bank_chunk=4096,
                 max_similarity_bytes=64 * 1024 * 1024, matcher=None,
                 normalization_atol=2e-5):
        self.qc = _positive_int(query_chunk, "query_chunk")
        self.bc = _positive_int(bank_chunk, "bank_chunk")
        self.max_similarity_bytes = _positive_int(max_similarity_bytes, "max_similarity_bytes")
        _require(self.qc * self.bc * 4 <= self.max_similarity_bytes, "similarity block exceeds cap")
        self.atol = float(normalization_atol)
        _require(np.isfinite(self.atol) and 0 < self.atol <= 1e-3, "invalid normalization tolerance")
        self.matcher = matcher
        self.torch = None if matcher is None else matcher.torch
        self.guard = None if matcher is None else matcher.guard
        if self.torch is not None:
            _require(not self.torch.backends.cuda.matmul.allow_tf32, "TF32 must already be disabled")
            _require(not self.torch.is_autocast_enabled(), "AMP must already be disabled")
        self.stats = {"dot_blocks": 0, "dot_products": 0, "peak_similarity_bytes": 0}

    @classmethod
    def from_matcher(cls, matcher, max_similarity_bytes=64 * 1024 * 1024,
                     normalization_atol=2e-5):
        return cls(matcher.qc, matcher.bc, max_similarity_bytes, matcher, normalization_atol)

    def _check(self):
        if self.guard is not None:
            self.guard.check()
        if self.torch is not None:
            _require(not self.torch.backends.cuda.matmul.allow_tf32
                     and not self.torch.is_autocast_enabled(), "FP32 configuration changed")

    def _validate(self, a, dimension=None):
        _require(a.ndim == 2 and len(a) > 0 and a.shape[1] > 0, "features must be a nonempty matrix")
        if dimension is not None:
            _require(a.shape[1] == dimension, "feature dimension mismatch")
        if isinstance(a, np.ndarray):
            _require(a.dtype == np.float32, "features must be FP32")
            for start in range(0, len(a), self.qc):
                block = a[start:start + self.qc]
                _require(np.isfinite(block).all(), "nonfinite features")
                norm2 = np.einsum("ij,ij->i", block, block, dtype=np.float64)
                _require(np.all(np.abs(norm2 - 1) <= self.atol), "features must be L2 normalized")
                self._check()
        else:
            t = self.torch
            _require(t is not None and isinstance(a, t.Tensor) and a.dtype == t.float32
                     and a.is_cuda and not a.requires_grad, "expected resident FP32 CUDA tensor without gradients")
            for start in range(0, len(a), self.qc):
                block = a[start:start + self.qc]
                _require(bool(t.isfinite(block).all()), "nonfinite features")
                norm2 = (block.double() * block.double()).sum(dim=1)
                _require(bool(((norm2 - 1).abs() <= self.atol).all()), "features must be L2 normalized")
                self._check()

    def bind(self, parent, token_ids=None):
        """Copy/upload normalized FP32 parent once; IDs must be unique integers."""
        _require(isinstance(parent, np.ndarray), "bind expects a NumPy FP32 parent")
        self._validate(parent)
        ids = _ids(np.arange(len(parent)) if token_ids is None else token_ids, len(parent), "token_ids")
        if self.torch is None:
            value = np.array(parent, dtype=np.float32, order="C", copy=True)
            value.flags.writeable = False
        else:
            with self.torch.no_grad():
                value = self.torch.from_numpy(np.array(parent, dtype=np.float32, order="C", copy=True)).to("cuda")
        self._check()
        return FeatureBank(value, ids, self)

    def _take(self, values, ids):
        if self.torch is None:
            return values[ids]
        index = self.torch.as_tensor(np.array(ids, copy=True), dtype=self.torch.int64, device="cuda")
        return values.index_select(0, index)

    def _small_select(self, distances, indices, k):
        """Lexicographic selection from O(k) candidates, without epsilon jitter."""
        if self.torch is None:
            order = np.lexsort((indices, distances), axis=1)[:, :k]
            return np.take_along_axis(distances, order, 1), np.take_along_axis(indices, order, 1)
        t = self.torch
        order = t.argsort(indices, dim=1, stable=True)
        d, ix = distances.gather(1, order), indices.gather(1, order)
        order = t.argsort(d, dim=1, stable=True)[:, :k]
        return d.gather(1, order), ix.gather(1, order)

    def _block_select(self, distances, parent_indices, k):
        """Fast top-k, repairing the cutoff tie explicitly by parent index."""
        k = min(k, distances.shape[1])
        # All callers supply ascending parent indices, so first argmin is the
        # canonical tie winner. Avoid integer matrix workspace for main 1-NN.
        if k == 1:
            if self.torch is None:
                at = distances.argmin(axis=1)[:, None]
                return np.take_along_axis(distances, at, 1), parent_indices[at]
            vals, at = distances.min(dim=1, keepdim=True)
            ids = self.torch.as_tensor(np.array(parent_indices, copy=True), dtype=self.torch.int64, device="cuda")
            return vals, ids[at]
        if self.torch is None:
            at = np.argpartition(distances, k - 1, axis=1)[:, :k]
            vals = np.take_along_axis(distances, at, 1)
            cutoff = vals.max(axis=1, keepdims=True)
            strict = vals < cutoff
            strict_d = np.where(strict, vals, np.float32(np.inf))
            strict_i = np.where(strict, parent_indices[at], _SENTINEL)
            tie_ids = np.where(distances == cutoff, parent_indices[None, :], _SENTINEL)
            at_tie = np.argpartition(tie_ids, k - 1, axis=1)[:, :k]
            tie_i = np.take_along_axis(tie_ids, at_tie, 1)
            tie_d = np.where(tie_i != _SENTINEL, cutoff, np.float32(np.inf))
            d = np.concatenate((strict_d, tie_d), axis=1)
            ix = np.concatenate((strict_i, tie_i), axis=1)
        else:
            t = self.torch
            ids = t.as_tensor(np.array(parent_indices, copy=True), dtype=t.int64, device="cuda")
            vals, at = t.topk(distances, k, dim=1, largest=False, sorted=False)
            cutoff = vals.max(dim=1, keepdim=True).values
            strict = vals < cutoff
            strict_d = t.where(strict, vals, float("inf"))
            strict_i = t.where(strict, ids[at], _SENTINEL)
            tie_ids = t.where(distances == cutoff, ids[None, :], _SENTINEL)
            tie_i = t.topk(tie_ids, k, dim=1, largest=False, sorted=False).values
            tie_d = t.where(tie_i != _SENTINEL, cutoff.expand_as(tie_i), float("inf"))
            d, ix = t.cat((strict_d, tie_d), dim=1), t.cat((strict_i, tie_i), dim=1)
        return self._small_select(d, ix, k)

    def _one_block(self, q, bank, indices, k, exclude):
        self._check()
        values = self._take(bank.values, indices)
        dot = q @ values.T
        self.stats["dot_blocks"] += 1
        self.stats["dot_products"] += len(q) * len(indices)
        self.stats["peak_similarity_bytes"] = max(self.stats["peak_similarity_bytes"], len(q) * len(indices) * 4)
        if self.torch is None:
            d = np.maximum(np.float32(0), np.float32(1) - dot)
            if exclude is not None:
                d[exclude[:, None] == bank.token_ids[indices][None, :]] = np.inf
        else:
            d = (1 - dot).clamp_min(0)
            if exclude is not None:
                blocked = exclude[:, None] == bank.token_ids[indices][None, :]
                d.masked_fill_(self.torch.as_tensor(blocked, device="cuda"), float("inf"))
        result = self._block_select(d, indices, k)
        self._check()
        return result

    def knn(self, query, bank, k=1, metric="cosine", bank_indices=None, exclude_token_ids=None):
        return self.nested_knn(query, bank, [bank_indices], k, metric, exclude_token_ids)[0]

    def nested_knn(self, query, bank, index_sets, k=1, metric="cosine", exclude_token_ids=None):
        """Incremental exact search over nested sets; returned indices use parent rows.

        Each new bank row participates in dot products exactly once per query.
        Set order may be arbitrary internally; budgets must grow strictly.
        ``None`` denotes the complete parent. Queries may be resident CUDA slices
        (for density) or NumPy arrays. Self exclusion matches unique token IDs.
        """
        _require(isinstance(bank, FeatureBank) and bank.search is self, "bank belongs to a different search backend")
        self._validate(query, bank.values.shape[1])
        k, metric = _positive_int(k, "k"), _metric(metric)
        _require(len(index_sets) > 0, "empty nested set list")
        scopes = [_indices(x, len(bank)) for x in index_sets]
        seen = np.empty(0, dtype=np.int64)
        increments = []
        for scope in scopes:
            _require(len(scope) > len(seen) and np.isin(seen, scope).all(), "sets must be strictly nested")
            increments.append(np.setdiff1d(scope, seen, assume_unique=True))
            seen = scope
        excluded = None if exclude_token_ids is None else _ids(exclude_token_ids, len(query), "exclude_token_ids", unique=False)
        for scope in scopes:
            available = len(scope) if excluded is None else len(scope) - np.isin(excluded, bank.token_ids[scope]).astype(np.int64)
            _require(np.all(available >= k), "not enough non-self candidates")
        outputs = [Neighbors(np.empty((len(query), k), np.float32), np.empty((len(query), k), np.int64), "cosine") for _ in scopes]
        for q0 in range(0, len(query), self.qc):
            self._check()
            q = query[q0:q0 + self.qc]
            if self.torch is not None and isinstance(q, np.ndarray):
                q = self.torch.from_numpy(np.array(q, dtype=np.float32, order="C", copy=True)).to("cuda")
            ex = None if excluded is None else excluded[q0:q0 + len(q)]
            best_d = best_i = None
            for stage, increment in enumerate(increments):
                for b0 in range(0, len(increment), self.bc):
                    d, ix = self._one_block(q, bank, increment[b0:b0 + self.bc], k, ex)
                    if best_d is None:
                        best_d, best_i = d, ix
                    else:
                        if self.torch is None:
                            ds, ids = np.concatenate((best_d, d), 1), np.concatenate((best_i, ix), 1)
                        else:
                            ds, ids = self.torch.cat((best_d, d), 1), self.torch.cat((best_i, ix), 1)
                        best_d, best_i = self._small_select(ds, ids, min(k, ds.shape[1]))
                if self.torch is None:
                    ds, ids = best_d, best_i
                else:
                    ds, ids = best_d.detach().cpu().numpy(), best_i.detach().cpu().numpy()
                _require(np.isfinite(ds).all() and np.all(ids < len(bank)), "incomplete neighbor result")
                outputs[stage].distances[q0:q0 + len(q)] = ds
                outputs[stage].indices[q0:q0 + len(q)] = ids
        self._check()
        return outputs if metric == "cosine" else [x.to_metric(metric) for x in outputs]


class DensityCache:
    """Exact lazy k-neighbor density within an immutable explicit parent scope.

    Reuse this same object for both full-N and parent-density methods to make
    their equality structural. Full-parent density gives smaller-N methods
    additional offline reference information; record ``scope_size`` explicitly.
    """
    def __init__(self, search, bank, k, metric="unit_sphere_euclidean", bank_indices=None):
        _require(bank.search is search, "bank/search mismatch")
        self.search, self.bank = search, bank
        self.k, self.metric = _positive_int(k, "k"), _metric(metric)
        self.scope = _indices(bank_indices, len(bank))
        self.scope.flags.writeable = False
        _require(len(self.scope) > self.k, "density requires k other tokens")
        self.values = np.full(len(bank), np.nan, dtype=np.float64)
        self.search_calls = 0

    @property
    def count(self):
        return int(np.isfinite(self.values).sum())

    @property
    def stats(self):
        return {"computed_references": self.count, "search_calls": self.search_calls,
                "search_query_rows": self.count, "scope_size": len(self.scope),
                "parent_size": len(self.bank), "k": self.k, "metric": self.metric,
                "self_exclusion": "same_unique_token_id_only"}

    def get(self, indices):
        indices = np.asarray(indices)
        _require(np.issubdtype(indices.dtype, np.integer), "density indices must be integers")
        _require(np.all((indices >= 0) & (indices < len(self.bank))), "density index out of range")
        ids = np.unique(indices)
        _require(np.isin(ids, self.scope).all(), "requested density token is outside scope")
        missing = ids[np.isnan(self.values[ids])]
        # Bound materialized query rows even for a full precompute.
        for start in range(0, len(missing), self.search.qc):
            todo = missing[start:start + self.search.qc]
            query = self.search._take(self.bank.values, todo)
            result = self.search.knn(query, self.bank, self.k, self.metric, self.scope,
                                     self.bank.token_ids[todo])
            self.values[todo] = result.distances.astype(np.float64).mean(axis=1)
            self.search_calls += 1
        return self.values[indices].copy()

    def precompute(self):
        """Compute every reference in this cache's scope; never changes the scope."""
        return self.get(self.scope)


def ldknn_scores(nearest, densities, alpha):
    """Return signed [N] scores d(q,m*) - alpha * density(m*), without clipping."""
    _require(isinstance(nearest, Neighbors) and nearest.distances.ndim == 2
             and nearest.distances.shape[1] == 1, "LDKNN requires one nearest neighbor")
    density = np.asarray(densities, dtype=np.float64)
    if density.shape == nearest.distances.shape:
        density = density[:, 0]
    _require(density.shape == (len(nearest.distances),) and np.isfinite(density).all()
             and np.all(density >= 0), "invalid densities")
    _require(np.isfinite(alpha) and alpha >= 0, "invalid alpha")
    _require(np.isfinite(nearest.distances).all() and np.all(nearest.distances >= 0), "invalid NN distances")
    return nearest.distances[:, 0].astype(np.float64) - float(alpha) * density


def stable_patchcore_weight(matched_distance, neighbor_distances):
    """1 - exp(d*) / sum(exp(d_j)), evaluated without overflow/cancellation.

    The caller must include the matched reference, with distance d*, in d_j.
    Large finite synthetic distances are supported for the numerical oracle.
    """
    d = np.asarray(neighbor_distances, dtype=np.float64)
    d0 = float(matched_distance)
    _require(d.ndim == 1 and len(d) > 0 and np.isfinite(d).all()
             and np.all(d >= 0) and np.isfinite(d0) and d0 >= 0, "invalid softmax distances")
    _require(np.any(d == d0), "matched distance must be included in denominator")
    largest = float(d.max())
    # Shift *before* forming the ratio; adding largest back could lose log(b).
    log_ratio = (d0 - largest) - np.log(np.exp(d - largest).sum(dtype=np.float64))
    return float(-np.expm1(log_ratio))


def patchcore_image_score(query, bank, search, b, metric="unit_sphere_euclidean",
                         valid=None, bank_indices=None, query_ids=None, nearest=None):
    """Eq. 7 from the raw token maximum; no stitch/smoothing/top-percent readout.

    ``nearest`` reuses the main query match, so only b-neighbor bank lookup is
    added. The matched token is forced into the b-neighborhood even if b other
    duplicate vectors precede it. q* ties choose the smallest query_id.
    """
    metric, b = _metric(metric), _positive_int(b, "b")
    _require(isinstance(query, np.ndarray), "image query must be NumPy FP32")
    search._validate(query, bank.values.shape[1])
    scope = _indices(bank_indices, len(bank))
    _require(b <= len(scope), "b exceeds bank scope")
    mask = np.ones(len(query), bool) if valid is None else np.asarray(valid)
    _require(mask.shape == (len(query),) and mask.dtype == np.bool_ and mask.any(), "invalid/empty query validity mask")
    ids = _ids(np.arange(len(query)) if query_ids is None else query_ids, len(query), "query_ids")
    if nearest is None:
        nearest = search.knn(query, bank, 1, metric, scope)
    _require(_metric(nearest.metric) == metric and nearest.distances.shape == (len(query), 1)
             and nearest.indices.shape == nearest.distances.shape, "incompatible nearest result")
    _require(np.isfinite(nearest.distances).all() and np.all(nearest.distances >= 0)
             and np.issubdtype(nearest.indices.dtype, np.integer)
             and np.isin(nearest.indices, scope).all(), "invalid nearest values/indices")
    d0 = float(nearest.distances[mask, 0].max())
    tied = np.flatnonzero(mask & (nearest.distances[:, 0] == d0))
    qstar = int(tied[np.argmin(ids[tied])])
    mstar = int(nearest.indices[qstar, 0])
    if b == 1:
        neighbor_ids = np.array([mstar], dtype=np.int64)
    else:
        mquery = search._take(bank.values, np.array([mstar], np.int64))
        others = search.knn(mquery, bank, b - 1, metric, scope, bank.token_ids[[mstar]])
        neighbor_ids = np.concatenate((np.array([mstar], np.int64), others.indices[0]))
    # All b query-to-neighborhood distances; no full-bank query rematching.
    nb = search.knn(query[qstar:qstar + 1], bank, b, metric, neighbor_ids)
    nd, ni = nb.distances[0].astype(np.float64), nb.indices[0]
    # Reuse d* exactly in the denominator (the GEMM shape may differ).
    nd[ni == mstar] = d0
    weight = stable_patchcore_weight(d0, nd)
    return {"score": weight * d0, "raw_score": d0, "weight": weight,
            "query_index": qstar, "query_id": int(ids[qstar]), "matched_index": mstar,
            "neighbor_indices": ni, "neighbor_distances": nd, "b": b,
            "metric": metric, "readout": "raw_valid_token_max_patchcore_eq7"}
