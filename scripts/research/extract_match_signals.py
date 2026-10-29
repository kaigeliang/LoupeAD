#!/usr/bin/env python3
"""Conditional Stage B: three prespecified GT-free matching diagnostics.

d1 is the saved K8 pre-keep 1NN distance. Every query token is included; keep
does not select tokens for these signals. Larger S1/S2/S3 is predeclared more
suspicious, without fitting, threshold selection, or a calibrated probability.

S1: for token r, compare query occupancy over eight K7 leave-reference-out
libraries to occupancy from eight canonical normal reference images, each
matched to K7 after removing all eight rotations of its own original image.
Both counts have 7*1024 opportunities: log((n_query+.5)/7169) minus
log((n_normal+.5)/7169). Read the result at each actual K8 winner r. This is
constant within one image and winner identity, not local defect evidence.
S2: in the winner's cosine-similarity column, use its own query entry as self:
(#greater + .5*(#equal-1))/1023. This is a zero-based reverse midrank.
S3: mean clamped cosine distance of the eight matching grid offsets excluding
center, minus saved center d1. Only complete 3x3 support in BOTH grids is valid;
otherwise mean/contradiction are NaN. Transformer features are contextual;
this does not establish independent RGB evidence or physical correspondence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import traceback

import numpy as np

OFFSETS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def require(ok, message):
    if not ok: raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""): h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as f: json.dump(value, f, indent=2, allow_nan=False); f.write("\n")


def isolate(out, protected):
    out = Path(out).resolve()
    for parent in protected:
        parent = Path(parent).resolve()
        require(out != parent and out not in parent.parents and parent not in out.parents, "Output overlaps protected input/source directory")


def winners(distances, indices, members=None):
    """Global minimum of per-reference distances; original lowest ref index ties."""
    members = np.arange(len(distances)) if members is None else np.asarray(sorted(members))
    refs = members[np.argmin(distances[members], axis=0)]
    q = np.arange(distances.shape[1])
    return distances[refs, q], refs.astype(np.int64), indices[refs, q]


def count_identities(refs, tokens, nrefs, bank_tokens):
    return np.bincount((refs * bank_tokens + tokens).ravel(), minlength=nrefs * bank_tokens).reshape(nrefs, bank_tokens).astype(np.int64)


def query_loo_counts(distances, indices, bank_tokens=8192):
    """Each query is matched eight times; r is eligible in seven K7 libraries."""
    nrefs = len(distances)
    counts = np.zeros((nrefs, bank_tokens), np.int64)
    for removed in range(nrefs):
        _, refs, tokens = winners(distances, indices, [r for r in range(nrefs) if r != removed])
        require(not np.any(refs == removed), "LOO matched the excluded original image")
        counts += count_identities(refs, tokens, nrefs, bank_tokens)
    require(counts.sum() == nrefs * distances.shape[1], "Query LOO count total differs")
    return counts


def excess_occupancy(query_counts, normal_counts, refs, tokens):
    require(query_counts.shape == normal_counts.shape and len(refs) == len(tokens), "Occupancy shape mismatch")
    denominator = (len(query_counts) - 1) * len(refs) + 1
    q, n = query_counts[refs, tokens], normal_counts[refs, tokens]
    return np.log((q.astype(np.float64) + .5) / denominator) - np.log((n.astype(np.float64) + .5) / denominator)


def reverse_midrank(similarity, query_positions, reference_tokens):
    """Rank uses SAME matrix column for self and all comparisons, never 1-d1."""
    import torch
    q = torch.as_tensor(query_positions, dtype=torch.long, device=similarity.device)
    r = torch.as_tensor(reference_tokens, dtype=torch.long, device=similarity.device)
    columns = similarity.index_select(1, r)
    own = columns[q, torch.arange(len(q), device=similarity.device)]
    greater = (columns > own[None, :]).sum(dim=0)
    equal = (columns == own[None, :]).sum(dim=0)
    require(bool(torch.all(equal >= 1)), "Reverse-rank self is missing")
    return ((greater.double() + .5 * (equal.double() - 1)) / (len(similarity) - 1)).cpu().numpy()


def ring_values(similarity, query_positions, reference_tokens, d1, grid=32):
    """Fixed same-offset neighbors in the winner's rotated grid; no center."""
    import torch
    q, t = np.asarray(query_positions), np.asarray(reference_tokens)
    qr, qc, rr, rc = q // grid, q % grid, (t % (grid * grid)) // grid, t % grid
    support = np.zeros(len(q), np.uint8)
    for dy, dx in OFFSETS:
        support += ((qr + dy >= 0) & (qr + dy < grid) & (qc + dx >= 0) & (qc + dx < grid)
                    & (rr + dy >= 0) & (rr + dy < grid) & (rc + dx >= 0) & (rc + dx < grid)).astype(np.uint8)
    valid = support == 8
    mean = np.full(len(q), np.nan, np.float32)
    if valid.any():
        delta = np.array([dy * grid + dx for dy, dx in OFFSETS])
        qn = torch.as_tensor(q[valid, None] + delta, dtype=torch.long, device=similarity.device)
        rn = torch.as_tensor(t[valid, None] + delta, dtype=torch.long, device=similarity.device)
        mean[valid] = (1 - similarity[qn, rn]).clamp_min(0).mean(dim=1).cpu().numpy()
    contradiction = mean - np.asarray(d1, dtype=np.float32)
    return valid, support, mean, contradiction


def similarity_matrix(normalized_query, normalized_bank, budget=lambda: None):
    """Keep original 512-query by 8192-bank GEMM shape and FP32 arithmetic."""
    import torch
    chunks = []
    for chunk in normalized_query.split(512):
        chunks.append(chunk @ normalized_bank.T)
        budget()
    return torch.cat(chunks, dim=0)


def normal_loo(banks, canonical_queries, budget=lambda: None):
    """Canonical normal image s cannot retrieve any rotation of image s."""
    nrefs, nquery, bank_tokens = len(banks), len(canonical_queries[0]), len(banks[0])
    wr, wt, ds = [], [], []
    counts = np.zeros((nrefs, bank_tokens), np.int64)
    for source, query in enumerate(canonical_queries):
        distances = np.full((nrefs, nquery), np.inf, np.float32)
        indices = np.full((nrefs, nquery), -1, np.int64)
        for r, bank in enumerate(banks):
            if r == source: continue
            sim = similarity_matrix(query, bank, budget)
            value, index = sim.max(dim=1)
            distances[r], indices[r] = (1 - value).clamp_min(0).cpu().numpy(), index.cpu().numpy()
            del sim
            budget()
        distance, refs, tokens = winners(distances, indices, [r for r in range(nrefs) if r != source])
        require(not np.any(refs == source), "Normal LOO selected its own original image")
        counts += count_identities(refs, tokens, nrefs, bank_tokens)
        wr.append(refs); wt.append(tokens); ds.append(distance)
    require(counts.sum() == nrefs * nquery and counts.max() <= (nrefs - 1) * nquery, "Normal occupancy opportunity count differs")
    return dict(normal_counts=counts, loo_reference_indices=np.stack(wr), loo_token_indices=np.stack(wt), loo_distances=np.stack(ds))


def query_signals(query, banks, old_distances, old_indices, normal_counts, budget=lambda: None):
    d1, refs, tokens = winners(old_distances, old_indices)
    counts = query_loo_counts(old_distances, old_indices, len(banks[0]))
    result = dict(d1=d1.copy(), winner_reference_indices=refs, winner_token_indices=tokens, query_loo_counts=counts,
                  excess_loo_occupancy=excess_occupancy(counts, normal_counts, refs, tokens),
                  reverse_midrank=np.full(len(query), np.nan, np.float64), ring_valid=np.zeros(len(query), bool),
                  ring_support=np.zeros(len(query), np.uint8), ring_mean=np.full(len(query), np.nan, np.float32),
                  ring_contradiction=np.full(len(query), np.nan, np.float32))
    fresh_d, fresh_i = np.empty_like(old_distances), np.empty_like(old_indices)
    for r, bank in enumerate(banks):
        sim = similarity_matrix(query, bank, budget)
        value, index = sim.max(dim=1)
        fresh_d[r], fresh_i[r] = (1 - value).clamp_min(0).cpu().numpy(), index.cpu().numpy()
        pos = np.flatnonzero(refs == r)
        if len(pos):
            result["reverse_midrank"][pos] = reverse_midrank(sim, pos, tokens[pos])
            values = ring_values(sim, pos, tokens[pos], d1[pos])
            for name, array in zip(("ring_valid", "ring_support", "ring_mean", "ring_contradiction"), values): result[name][pos] = array
        del sim
        budget()
    fresh, fresh_refs, fresh_tokens = winners(fresh_d, fresh_i)
    parity = dict(distance_maxabs=float(np.max(np.abs(fresh.astype(float) - d1))),
                  winner_reference_indices_exact=bool(np.array_equal(fresh_refs, refs)),
                  winner_token_indices_exact=bool(np.array_equal(fresh_tokens, tokens)))
    require(np.isfinite(result["reverse_midrank"]).all() and np.all((result["reverse_midrank"] >= 0) & (result["reverse_midrank"] <= 1)), "Invalid reverse ranks")
    require(np.array_equal(result["ring_valid"], result["ring_support"] == 8), "Ring support flag differs")
    for name in ("ring_mean", "ring_contradiction"):
        require(np.isfinite(result[name][result["ring_valid"]]).all() and np.isnan(result[name][~result["ring_valid"]]).all(), "Invalid ring NA support")
    return result, parity


def run(args):
    start = time.monotonic()
    p, b, fm, gate = read(args.protocol), read(args.bundle), read(args.feature_manifest), read(args.phase_a_audit)
    require(p["status"] == "FROZEN_BEFORE_EXECUTION" and p["gate"]["verified_before_execution"] is True, "Stage B execution protocol/gate is not frozen")
    require(sha(__file__) == p["source_sha256"], "Stage B source not frozen")
    require(sha(args.bundle) == p["bundle_sha256"] and b["status"] == "PASS", "Parent bundle hash/status mismatch")
    require(sha(args.feature_manifest) == p["feature_manifest_sha256"], "Feature manifest hash mismatch")
    require(sha(args.phase_a_audit) == p["phase_a_audit_sha256"] and gate["status"] == "PASS", "Independent Phase A audit gate not PASS")
    require(gate["parent_bundle_sha256"] == p["bundle_sha256"] and gate["feature_manifest_sha256"] == p["feature_manifest_sha256"], "Phase A audit belongs to other inputs")
    require(gate["protocol_sha256"] == p["phase_a_protocol_sha256"], "Phase A audit belongs to another protocol")
    require(gate["recomputed_summary"]["stage_B_gate"] == "QUALIFIED_PENDING_INDEPENDENT_AUDIT", "Phase A did not qualify Stage B")
    require(p["budget"]["max_model_forwards"] == p["budget"]["training_updates"] == 0, "This stage allows no encoder or training")
    require(not args.out.exists(), "Refusing existing output")
    index = {c["key"]: c for c in b["cases"]}
    require(len(index) == len(b["cases"]) and len(set(p["case_keys"])) == len(p["case_keys"]), "Duplicate cases")
    cases = [index[k] for k in p["case_keys"]]
    require(type(p["evaluation"]["cases"]) is int and len(cases) == p["evaluation"]["cases"] > 0, "Case count differs from protocol evaluation.cases")
    refs, angles = cases[0]["references"], list(range(0, 360, 45))
    require(p["angles"] == angles, "Protocol rotation angles differ")
    require(len(refs) == len(set(refs)) == 8 and all(c["references"] == refs and c["angles"] == angles for c in cases), "Reference bank/rotation identity mismatch")
    require(len({c["image"] for c in cases}) == len(cases), "Repeated query image")
    features = {(r["image"], r["angle"]): r for r in fm["features"]}
    required = {(c["image"], 0) for c in cases} | {(r, a) for r in refs for a in angles}
    require(len(features) == len(fm["features"]) and set(features) == required, "Feature view set mismatch")
    isolate(args.out, [args.bundle.parent, args.protocol.parent, args.feature_manifest.parent, args.phase_a_audit.parent,
                      Path(__file__).parent, *[Path(r["path"]).parent for r in features.values()]])
    args.out.mkdir(parents=True, exist_ok=False)
    completed, input_features, input_cases, parity = [], [], [], []
    torch, device = None, None

    def budget():
        require(time.monotonic() - start <= p["budget"]["max_wall_seconds"], "Wall-time cap exceeded")
        require(sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file()) <= p["budget"]["max_output_bytes"], "Output cap exceeded")
        if torch is not None and device.type == "cuda": require(torch.cuda.max_memory_allocated(device) <= p["budget"]["max_gpu_bytes"], "GPU allocation cap exceeded")

    try:
        for identity, record in sorted(features.items()):
            path = Path(record["path"])
            require(path.is_absolute() and sha(path) == record["sha256"], "Feature path/hash mismatch")
            input_features.append(dict(image=identity[0], angle=identity[1], path=str(path), sha256=record["sha256"]))
            budget()
        for c in cases:
            path = (args.bundle.resolve().parent / c["npz"]).resolve()
            require(args.bundle.resolve().parent in path.parents and sha(path) == c["npz_sha256"], "Case path/hash mismatch")
            require(Path(c["key"]).name == c["key"], "Unsafe output key")
            input_cases.append(dict(key=c["key"], path=str(path), npz_sha256=c["npz_sha256"],
                                    metadata_sha256=hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode()).hexdigest()))
            budget()
        save(args.out / "input_hashes.json", dict(features=input_features, cases=input_cases))
        import torch as tm
        import torch.nn.functional as F
        torch, device = tm, tm.device(args.device)
        require(device.type in ("cpu", "cuda"), "Only CPU/CUDA is supported")
        torch.set_float32_matmul_precision("highest"); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        if device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(min(1.0, p["budget"]["max_gpu_bytes"] / torch.cuda.get_device_properties(device).total_memory), device)
            torch.cuda.reset_peak_memory_stats(device)

        def feature(identity):
            with np.load(features[identity]["path"], allow_pickle=False) as z: f, g = z["features"], z["grid"]
            require(f.dtype == np.float32 and f.shape == (1024, 384) and np.isfinite(f).all() and g.tolist() == [32, 32], "Feature format differs")
            return f

        banks, canonical = [], []
        with torch.inference_mode():
            for r in refs:
                raw = [feature((r, angle)) for angle in angles]
                banks.append(F.normalize(torch.from_numpy(np.concatenate(raw)).to(device), dim=1))
                canonical.append(F.normalize(torch.from_numpy(raw[0]).to(device), dim=1))
                budget()
            normal = normal_loo(banks, canonical, budget)
            with (args.out / "normal_counts.npz").open("xb") as f: np.savez(f, **normal)
            (args.out / "cases").mkdir()
            for c, src in zip(cases, input_cases):
                with np.load(src["path"], allow_pickle=False) as z: keep, distances, indices = z["keep"], z["distances_by_ref"], z["indices_by_ref"]
                require(keep.shape == (32, 32) and keep.dtype == np.bool_, "Invalid keep")
                require(distances.shape == (8, 1024) and distances.dtype == np.float32 and np.isfinite(distances).all(), "Invalid per-reference distances")
                require(indices.shape == (8, 1024) and indices.dtype == np.int64 and np.all((indices >= 0) & (indices < 8192)), "Invalid per-reference indices")
                query = F.normalize(torch.from_numpy(feature((c["image"], 0))).to(device), dim=1)
                arrays, check = query_signals(query, banks, distances, indices, normal["normal_counts"], budget)
                require(check["distance_maxabs"] <= p["numerical"]["distance_atol"] and check["winner_reference_indices_exact"] and check["winner_token_indices_exact"], "Fresh K8 parity failed: " + c["key"])
                path = args.out / "cases" / (c["key"] + ".npz")
                with path.open("xb") as f: np.savez(f, **arrays, keep=keep)
                completed.append(dict(key=c["key"], image=c["image"], npz=str(path.relative_to(args.out)), npz_sha256=sha(path)))
                parity.append(dict(key=c["key"], **check)); budget()
        if device.type == "cuda": torch.cuda.synchronize(device)
        result = dict(status="PASS", source_sha256=sha(__file__), protocol_sha256=sha(args.protocol), parent_bundle_sha256=sha(args.bundle),
                      feature_manifest_sha256=sha(args.feature_manifest), phase_a_audit_sha256=sha(args.phase_a_audit),
                      input_hashes_sha256=sha(args.out / "input_hashes.json"), cases=completed, parity=parity,
                      normal_counts=dict(npz="normal_counts.npz", npz_sha256=sha(args.out / "normal_counts.npz")),
                      feature_files_hashed=len(required), feature_files_loaded=len(required), model_forwards=0, training_updates=0,
                      elapsed_seconds=time.monotonic() - start, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                      versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda), device=str(device),
                      formulas=dict(d1="Saved K8 pre-keep distance; no signal changes it", S1="log((query_K7_LOO_count+.5)/7169)-log((normal_K7_LOO_count+.5)/7169)",
                                    S2="(#similarities greater than same-column self + .5*(#equal-1))/1023", S3="mean of fixed eight paired-neighbor distances minus saved center d1"),
                      limitations=["All query tokens included; keep is metadata, never a signal selection mask.",
                          "S1 is constant within image/winner identity, not local evidence or a calibrated probability.",
                          "Normal LOO excludes the whole original image and every rotation; no additional normal image is used.",
                          "S2 uses exact FP32 ties from one matrix. S3 requires complete support in both grids; invalid outputs are NaN.",
                          "Neighbor features share transformer context; no RGB independence or causal spatial correspondence is claimed.",
                          "ring_mean is the algebraic component of S3 for a declared control, not an extra selectable candidate.",
                          "No GT arrays, decisions, thresholds, fitted parameters, selected candidates or performance statistics are computed."])
        save(args.out / "signal_bundle.json", result); budget()
        print(json.dumps({k: result[k] for k in ("status", "feature_files_loaded", "model_forwards", "elapsed_seconds", "gpu_peak_allocated_bytes")}))
    except Exception as error:
        save(args.out / "failure.json", dict(status="FAILED", source_sha256=sha(__file__), exception=repr(error), traceback=traceback.format_exc(), completed_cases=len(completed)))
        raise


def self_test():
    import torch
    ds = np.array([[.1, .4], [.2, .1], [.3, .2]], np.float32)
    ids = np.array([[0, 1], [1, 0], [0, 1]], np.int64)
    counts = query_loo_counts(ds, ids, 2)
    require(counts.tolist() == [[2, 0], [2, 1], [0, 1]] and counts.sum() == 6, "Matched K7-style LOO occupancy fixture")
    _, wr, wt = winners(ds, ids)
    require(np.all(excess_occupancy(counts, counts, wr, wt) == 0), "Matched counts must give S1 zero")
    test = excess_occupancy(counts, np.zeros_like(counts), wr, wt)
    require(np.allclose(test, np.log(5)), "Smoothed equal-opportunity log ratio fixture")
    sim = torch.tensor([[.8, .2], [.8, .1], [.1, .3]], dtype=torch.float32)
    rank = reverse_midrank(sim, np.array([0, 1, 2]), np.array([0, 0, 1]))
    require(np.allclose(rank, [.25, .25, 0]), "Reverse exact ties/self-column rank")
    require(reverse_midrank(torch.ones((3, 2)), np.array([1]), np.array([0]))[0] == .5, "All-tied reverse rank")
    sim = torch.full((9, 9), .2, dtype=torch.float32); sim[4, 4] = .7
    valid, support, mean, contradiction = ring_values(sim, np.array([4, 0, 0]), np.array([4, 4, 8]), np.full(3, .3, np.float32), grid=3)
    require(valid.tolist() == [True, False, False] and support.tolist() == [8, 3, 0], "Full two-grid ring support")
    require(np.isclose(mean[0], .8) and np.isclose(contradiction[0], .5) and np.isnan(mean[1:]).all(), "Ring excludes center and returns NA")
    banks = [torch.eye(2), torch.tensor([[0., 1.], [1., 0.]]), torch.eye(2)]
    normal = normal_loo(banks, [torch.eye(2)] * 3)
    require(normal["normal_counts"].sum() == 6 and not np.any(normal["loo_reference_indices"] == np.arange(3)[:, None]), "Canonical leave-own-image-out")
    print("PASS: matched-LOO opportunities and smoothing, S1 constant winner/zero matched counts, exact reverse ties, full paired ring/NaN, whole-reference LOO; synthetic only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "bundle", "feature-manifest", "phase-a-audit", "out"): parser.add_argument("--" + name, type=Path)
    parser.add_argument("--device", default="cpu"); parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test: self_test()
    elif all(getattr(args, n) is not None for n in ("protocol", "bundle", "feature_manifest", "phase_a_audit", "out")): run(args)
    else: parser.error("Use --self-test or all input/output paths with --device")
