"""ContextNormal-v1 CPU primitives. No files, models, labels, fitting or devices on import.

The complete-ring domain is tile,row,col with rows/columns 2..29. Surrounding
DINO tokens are not center-blind: their encoder attention already saw the center.
"""
from dataclasses import dataclass
import hashlib
import numpy as np

SECTORS = (
    tuple((-2, x) for x in range(-2, 2)),
    tuple((y, 2) for y in range(-2, 2)),
    tuple((2, x) for x in range(-1, 3)),
    tuple((y, -2) for y in range(-1, 3)),
)
ARMS = ("CenterNormal", "ContextNormal", "ShuffledPair")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def complete_cells():
    return np.asarray([(t, r, c) for t in range(4) for r in range(2, 30)
                       for c in range(2, 30)], dtype=np.int32)


def _unit_valid(a):
    finite = np.isfinite(a).all(axis=1)
    norm = np.sqrt(np.einsum("ij,ij->i", a, a, dtype=np.float64))
    return finite & (np.abs(norm - 1) <= 2e-5)


@dataclass
class TokenBatch:
    cells: np.ndarray
    context: np.ndarray
    center: np.ndarray
    valid: np.ndarray
    reasons: list
    center_valid: np.ndarray


def describe_tokens(grid, cells=None):
    """Return descriptors for requested cells, retaining invalid cells and reasons."""
    a = np.asarray(grid)
    require(a.shape == (4, 32, 32, 384) and a.dtype == np.float32,
            "H grid must be float32 [4,32,32,384]")
    cells = complete_cells() if cells is None else np.asarray(cells)
    require(cells.ndim == 2 and cells.shape[1] == 3 and
            np.issubdtype(cells.dtype, np.integer), "integer [N,3] cells required")
    cells = cells.astype(np.int32, copy=True)
    n = len(cells)
    centers = np.full((n, 384), np.nan, np.float32)
    context = np.full((n, 1536), np.nan, np.float32)
    reasons = ["out_of_grid"] * n
    cv = np.zeros(n, bool)
    valid = np.zeros(n, bool)
    for i, (tile, row, col) in enumerate(cells):
        if not (0 <= tile < 4 and 0 <= row < 32 and 0 <= col < 32):
            continue
        centers[i] = a[tile, row, col]
        cv[i] = bool(_unit_valid(centers[i:i + 1])[0])
        if not np.isfinite(centers[i]).all():
            reasons[i] = "nonfinite_input"
            continue
        if not cv[i]:
            reasons[i] = "nonunit_center"
            continue
        if not (2 <= row <= 29 and 2 <= col <= 29):
            reasons[i] = "incomplete_ring"
            continue
        blocks = []
        for sector in SECTORS:
            values = a[tile, [row + y for y, x in sector],
                       [col + x for y, x in sector]]
            if not np.isfinite(values).all():
                reasons[i] = "nonfinite_input"
                break
            if not _unit_valid(values).all():
                reasons[i] = "nonunit_ring_token"
                break
            mean = values.mean(axis=0, dtype=np.float32)
            norm = float(np.linalg.norm(mean.astype(np.float64)))
            if not np.isfinite(norm):
                reasons[i] = "nonfinite_computation"
                break
            if norm == 0:
                reasons[i] = "zero_sector_norm"
                break
            blocks.append((mean.astype(np.float64) / norm).astype(np.float32))
        if len(blocks) == 4:
            context[i] = np.concatenate(blocks) / np.float32(2)
            valid[i] = True
            reasons[i] = "valid"
    return TokenBatch(cells, context, centers, valid, reasons, cv)


@dataclass
class DonorImage:
    image_id: str
    group_id: str
    tokens: TokenBatch
    permutation: object = None


@dataclass
class MatchResult:
    C: np.ndarray
    R: np.ndarray
    valid: np.ndarray
    reasons: list
    donors: list

    def to_dict(self):
        def finite(values):
            return [float(x) if np.isfinite(x) else None for x in values]
        safe_donors = [[{k: (None if isinstance(v, (float, np.floating)) and
                                      not np.isfinite(v) else v) for k, v in row.items()}
                        for row in rows] for rows in self.donors]
        return dict(C=finite(self.C), R=finite(self.R), valid=self.valid.tolist(),
                    reasons=self.reasons, donors=safe_donors)


def build_permutations(items, seed=20261025):
    """items: iterable (class_name,image_id,length); one PCG64 stream in sorted order.

    Pass the full frozen support identity list even when a later query excludes
    an image. A leave-out must never regenerate or change another permutation.
    """
    require(seed == 20261025, "frozen shuffle seed changed")
    items = sorted(items)
    require(len({(c, i) for c, i, n in items}) == len(items), "duplicate shuffle identity")
    rng = np.random.Generator(np.random.PCG64(seed))
    return {(c, i): rng.permutation(int(n)).astype(np.int64) for c, i, n in items}


def permutation_sha256(permutation):
    return hashlib.sha256(np.asarray(permutation, dtype="<i8").tobytes()).hexdigest()


def exclusion_group_ids(records, known_groups=None):
    """Union known provenance groups and identical source-file hashes transitively.

    Unknown provenance stays image-ID based. This cannot certify independent
    capture groups or discover unlisted near-duplicates.
    """
    known_groups = {} if known_groups is None else known_groups
    ids = sorted(x["image_id"] for x in records)
    require(len(set(ids)) == len(ids), "duplicate source image")
    parent = {i: i for i in ids}
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    groups = {}
    for row in records:
        i = row["image_id"]
        keys = []
        if row.get("source_image_file_sha256"):
            keys.append(("hash", row["source_image_file_sha256"]))
        if known_groups.get(i) not in (None, ""):
            keys.append(("known", known_groups[i]))
        for k in keys:
            if k in groups:
                x, y = find(i), find(groups[k])
                parent[max(x, y)] = min(x, y)
            else:
                groups[k] = i
    return {i: find(i) for i in ids}


def _distance(a, b):
    return float(np.maximum(np.float32(0), np.float32(1) - np.dot(a, b)))


def search_two(query, donors, mode="context", exclude_group=None, q_chunk=32):
    """Stream DonorImage iterable/factory; center selection never reroutes context.

    mode=context: context selects and the same center is checked.
    mode=center: center selects; context still uses the complete-ring domain.
    mode=shuffled: context selects; only paired center index is permuted.
    Factory form permits callers to reopen memmaps without retaining all images.
    """
    require(mode in ("context", "center", "shuffled"), "unknown mode")
    require(isinstance(q_chunk, int) and q_chunk > 0, "invalid query chunk")
    n = len(query.cells)
    best_groups = [dict() for _ in range(n)]
    seen = set()
    source = donors() if callable(donors) else iter(donors)
    for donor in source:
        require(donor.image_id not in seen, "duplicate donor image")
        seen.add(donor.image_id)
        if donor.group_id == exclude_group:
            continue
        t = donor.tokens
        require(len({tuple(c) for c in t.cells}) == len(t.cells), "duplicate donor cell")
        ix = np.flatnonzero(t.valid)
        if not len(ix):
            continue
        ix = ix[np.lexsort((t.cells[ix, 2], t.cells[ix, 1], t.cells[ix, 0]))]
        permutation = donor.permutation
        if mode == "shuffled":
            require(permutation is not None, "missing frozen permutation")
            permutation = np.asarray(permutation)
            require(permutation.shape == (len(t.cells),) and
                    np.issubdtype(permutation.dtype, np.integer) and
                    np.array_equal(np.sort(permutation), np.arange(len(t.cells))),
                    "invalid frozen permutation")
        bank = t.center[ix] if mode == "center" else t.context[ix]
        for start in range(0, n, q_chunk):
            qi = np.arange(start, min(n, start + q_chunk))
            qi = qi[query.valid[qi]]
            if not len(qi):
                continue
            values = query.center[qi] if mode == "center" else query.context[qi]
            distance = np.maximum(np.float32(0), np.float32(1) - values @ bank.T)
            require(np.isfinite(distance).all(), "nonfinite_computation")
            nearest = distance.argmin(axis=1)
            for a, j in enumerate(qi):
                k = int(ix[nearest[a]])
                ck = int(permutation[k]) if mode == "shuffled" else k
                cell, center_cell = t.cells[k], t.cells[ck]
                selected = float(distance[a, nearest[a]])
                ctx = selected if mode != "center" else _distance(query.context[j], t.context[k])
                ctr = selected if mode == "center" else _distance(query.center[j], t.center[ck])
                tie = (selected, donor.image_id, *map(int, cell))
                record = dict(image_id=donor.image_id, group_id=donor.group_id,
                    tile=int(cell[0]), row=int(cell[1]), col=int(cell[2]),
                    center_tile=int(center_cell[0]), center_row=int(center_cell[1]),
                    center_col=int(center_cell[2]), d_ctx=ctx, d_ctr=ctr,
                    selection_distance=selected, paired_center_valid=bool(t.center_valid[ck]))
                prior = best_groups[j].get(donor.group_id)
                if prior is None or tie < prior[0]:
                    best_groups[j][donor.group_id] = (tie, record)
    C, R = np.full(n, np.nan), np.full(n, np.nan)
    valid = np.zeros(n, bool)
    reasons, selected_rows = list(query.reasons), [[] for _ in range(n)]
    for j in range(n):
        if not query.valid[j]:
            continue
        selected = sorted(best_groups[j].values(), key=lambda x: x[0])[:2]
        selected_rows[j] = [x[1] for x in selected]
        if len(selected) < 2:
            reasons[j] = "fewer_than_two_donor_groups"
            continue
        rows = selected_rows[j]
        if not all(x["paired_center_valid"] for x in rows):
            reasons[j] = "invalid_paired_center"
            continue
        C[j], R[j] = max(x["d_ctx"] for x in rows), max(x["d_ctr"] for x in rows)
        if not np.isfinite(C[j]) or not np.isfinite(R[j]):
            reasons[j] = "nonfinite_computation"
            continue
        valid[j], reasons[j] = True, "valid"
    return MatchResult(C, R, valid, reasons, selected_rows)


def q95(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.ndim == 1 and len(a) and np.isfinite(a).all(), "q95 requires finite nonempty vector")
    rank = (95 * len(a) + 99) // 100 - 1
    return float(np.partition(a, rank)[rank])


def fit_thresholds(by_image, expected_images=None, require_context=True):
    """Equal-image nested q95; joint valid domain. NEVER used by CPU interface run."""
    if expected_images is not None:
        require(set(by_image) == set(expected_images), "fit image population changed")
    require(len(by_image) > 0, "empty fit population")
    rows = []
    for image_id in sorted(by_image):
        m = by_image[image_id]
        require(not any(r in ("nonfinite_input", "nonfinite_computation",
                              "fewer_than_two_donor_groups") for r in m.reasons),
                "fit qualification failed: " + image_id)
        require(np.shape(m.C) == np.shape(m.R) == np.shape(m.valid), "joint fit shape mismatch")
        joint = m.valid & np.isfinite(m.C) & np.isfinite(m.R)
        require(np.all(~m.valid | joint), "nonfinite valid fit result")
        require(joint.any(), "fit image has no jointly qualified center: " + image_id)
        rows.append(dict(image_id=image_id, valid_count=int(joint.sum()), invalid_count=int((~joint).sum()),
                         C_q95=q95(m.C[joint]), R_q95=q95(m.R[joint])))
    return dict(t_ctx=q95([r["C_q95"] for r in rows]) if require_context else None,
                t_ctr=q95([r["R_q95"] for r in rows]), per_image=rows)


def witness_cells(hf, pixel_threshold, canvas_boxes, top_count=2007):
    """Union strict pixel positives and top-count with all cutoff ties; all tiles.

    Invalid/unmapped/full-ring failures are retained as image-level veto blockers.
    HF and its threshold are untouched. Nominal cells are not causal footprints.
    """
    a = np.asarray(hf)
    require(a.shape == (448, 448) and np.issubdtype(a.dtype, np.floating) and
            np.isfinite(a).all() and np.isfinite(pixel_threshold), "invalid HF input")
    require(top_count == 2007, "frozen top-count changed")
    boxes = np.asarray(canvas_boxes)
    require(boxes.shape == (4, 4) and np.issubdtype(boxes.dtype, np.integer), "integer four canvas boxes required")
    require(np.all(boxes[:, :2] >= 0) and np.all(boxes[:, 2:] <= 448) and
            np.all(boxes[:, 2:] > boxes[:, :2]), "invalid canvas boxes")
    positive = a > pixel_threshold
    if not positive.any():
        return dict(eligible=False, reason="pixel_positive_empty", cells=[], invalid_cells=[],
                    witness_pixels=0, positive_pixels=0, unmapped_pixels=0, top_cutoff=None)
    flat = a.ravel()
    cutoff = float(np.partition(flat, len(flat) - top_count)[-top_count])
    witness = positive | (a >= cutoff)
    yy, xx = np.nonzero(witness)
    covered = np.zeros(len(xx), bool)
    found = set()
    # Integer pixel-center arithmetic: floor((2*x+1-2*x0)*32/(2*width)).
    for tile, (x0, y0, x1, y1) in enumerate(boxes):
        hit = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
        covered |= hit
        cols = ((2 * xx[hit] + 1 - 2 * x0) * 32) // (2 * (x1 - x0))
        rows = ((2 * yy[hit] + 1 - 2 * y0) * 32) // (2 * (y1 - y0))
        found.update((tile, int(r), int(c)) for r, c in zip(rows, cols))
    cells = sorted(found)
    invalid = [list(c) for c in cells if not (2 <= c[1] <= 29 and 2 <= c[2] <= 29)]
    reason = "unmapped_witness" if not covered.all() else ("incomplete_ring" if invalid else "valid")
    return dict(eligible=reason == "valid", reason=reason, cells=[list(c) for c in cells],
        invalid_cells=invalid, witness_pixels=int(witness.sum()), positive_pixels=int(positive.sum()),
        unmapped_pixels=int((~covered).sum()), top_cutoff=cutoff)


def supported(match, thresholds, require_context=True):
    ok = match.valid & np.isfinite(match.R) & (match.R <= thresholds["t_ctr"])
    if require_context:
        ok &= np.isfinite(match.C) & (match.C <= thresholds["t_ctx"])
    return ok


def veto_decision(original_alert, witness, cell_supported):
    """Missing/empty/invalid always retain HF; requires support for every cell."""
    if not original_alert or not witness.get("eligible") or not witness.get("cells"):
        return dict(V=False, G_new=bool(original_alert), reason=witness.get("reason", "invalid_witness"))
    required = [tuple(x) for x in witness["cells"]]
    success = all(bool(cell_supported.get(x, False)) for x in required)
    return dict(V=success, G_new=bool(original_alert and not success),
                reason="all_witnesses_supported" if success else "unsupported_or_missing_cell")
