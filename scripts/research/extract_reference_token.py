#!/usr/bin/env python3
"""Sealed cached-feature token interventions, with no encoder or GT computation.

Only keep/distances_by_ref/indices_by_ref are opened from historical case NPZs.
Feature files contain raw final-layer float32 features, before row L2 normalize.
All input feature files are hashed; only queries and target-reference views load.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import traceback

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metadata_sha(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def reduce_similarities(similarity, token_ids):
    """Exact first/second maxima with lowest-index ties; no unstable topk.

    The second maximum excludes the first winning column, not the second
    distinct value. Equal-valued alternative tokens therefore remain available.
    """
    import torch
    require(similarity.ndim == 2 and similarity.shape[1] >= 2 and similarity.dtype == torch.float32,
            "Expected float32 query-by-bank similarities with at least two bank tokens")
    require(len(token_ids) == len(set(token_ids)) and all(0 <= i < similarity.shape[1] for i in token_ids), "Invalid token IDs")
    first, first_index = similarity.max(dim=1)
    without_first = similarity.clone()
    without_first[torch.arange(similarity.shape[0], device=similarity.device), first_index] = -torch.inf
    second, second_index = without_first.max(dim=1)
    columns = torch.tensor(token_ids, dtype=torch.long, device=similarity.device)
    return {"target_original_distances": (1 - first).clamp_min(0), "target_original_indices": first_index,
            "target_second_distances": (1 - second).clamp_min(0), "target_second_indices": second_index,
            "token_distances": (1 - similarity.index_select(1, columns)).clamp_min(0).T}


def extract_query(query_features, normalized_bank, token_ids, device, check_budget=lambda: None):
    import torch
    import torch.nn.functional as F
    require(query_features.dtype == np.float32 and query_features.ndim == 2 and np.isfinite(query_features).all(), "Invalid query features")
    query = F.normalize(torch.from_numpy(query_features).to(device), dim=1)
    collected = {k: [] for k in ("target_original_distances", "target_original_indices", "target_second_distances", "target_second_indices", "token_distances")}
    with torch.inference_mode():
        for chunk in query.split(512):
            reduced = reduce_similarities(chunk @ normalized_bank.T, token_ids)
            for name, value in reduced.items():
                collected[name].append(value.cpu().numpy())
            check_budget()
    return {k: np.concatenate(v, axis=1 if k == "token_distances" else 0) for k, v in collected.items()}


def compose_arms(old_distances, old_indices, fresh, target_index, token_ids, arms):
    """Return pre-keep distances and NN identities; no images, masks or decisions."""
    require(old_distances.shape == old_indices.shape and old_distances.shape[0] == 8, "Expected eight reference rows")
    rows, winner_refs, winner_tokens = [], [], []
    target_rows = {t: i for i, t in enumerate(token_ids)}
    for arm in arms:
        name = arm["name"]
        distances, indices = old_distances.copy(), old_indices.copy()
        distances[target_index] = fresh["target_original_distances"]
        indices[target_index] = fresh["target_original_indices"]
        if name == "K4":
            members = np.arange(4)
        elif name == "K7":
            members = np.array([i for i in range(8) if i != target_index])
        else:
            members = np.arange(8)
            if name != "K8":
                token = arm["token_id"]
                if arm["operation"] == "drop":
                    affected = fresh["target_original_indices"] == token
                    distances[target_index] = np.where(affected, fresh["target_second_distances"], fresh["target_original_distances"])
                    indices[target_index] = np.where(affected, fresh["target_second_indices"], fresh["target_original_indices"])
                elif arm["operation"] == "add":
                    distances[target_index] = fresh["token_distances"][target_rows[token]]
                    indices[target_index] = token
                else:
                    raise ValueError("Unknown arm operation")
        winner = members[distances[members].argmin(axis=0)]
        q = np.arange(distances.shape[1])
        rows.append(distances[winner, q]); winner_refs.append(winner); winner_tokens.append(indices[winner, q])
    return {"arm_distances": np.stack(rows).astype(np.float32),
            "arm_winner_reference_indices": np.stack(winner_refs).astype(np.int64),
            "arm_winner_token_indices": np.stack(winner_tokens).astype(np.int64)}


def validate_arms(arms, tokens):
    names = [a["name"] for a in arms]
    expected = {"K4", "K8", "K7"} | {f"{operation.upper()}_{t}" for t in tokens for operation in ("drop", "add")}
    require(len(names) == len(expected) and set(names) == expected, "Expected endpoints plus every declared add/drop arm exactly once")
    for a in arms:
        if a["name"] not in ("K4", "K8", "K7"):
            require(a["token_id"] in tokens and a["operation"] in ("drop", "add") and
                    a["name"] == f"{a['operation'].upper()}_{a['token_id']}", "Arm name/operation/token mismatch")


def disjoint_output(output, protected):
    output = Path(output).resolve()
    for source in protected:
        source = Path(source).resolve()
        require(output != source and output not in source.parents and source not in output.parents,
                "Output overlaps a protected input/source directory: " + str(source))


def run(args):
    start = time.monotonic()
    p, b, fm = read(args.protocol), read(args.bundle), read(args.feature_manifest)
    require(sha(__file__) == p["source_sha256"], "Extractor source not sealed")
    require(sha(args.bundle) == p["bundle_sha256"] and b["status"] == "PASS", "Unexpected source bundle")
    require(sha(args.feature_manifest) == p["feature_manifest_sha256"], "Feature manifest hash mismatch")
    require(p["budget"]["max_model_forwards"] == 0, "This extractor permits zero encoder forwards only")
    require(not args.out.exists(), "Refusing existing run root")
    target, tokens = p["target_reference_index"], p["token_ids"]
    require(target in range(4, 8), "Target must be an added reference outside K4")
    require(len(tokens) == len(set(tokens)) and all(isinstance(t, int) and 0 <= t < 1024 for t in tokens), "This phase requires distinct zero-degree token IDs")
    validate_arms(p["arms"], tokens)
    lookup = {c["key"]: c for c in b["cases"]}
    require(len(lookup) == len(b["cases"]) and len(set(p["case_keys"])) == len(p["case_keys"]), "Duplicate case keys")
    cases = [lookup[k] for k in p["case_keys"]]
    require(cases and len({c["image"] for c in cases}) == len(cases), "Cases must contain distinct query images")
    references, angles = cases[0]["references"], list(range(0, 360, 45))
    require(p["angles"] == angles, "Protocol reference rotation order differs")
    require(len(references) == len(set(references)) == 8 and references[target] == p["target_reference"], "Target reference mismatch")
    require(all(c["references"] == references and c["angles"] == angles for c in cases), "Reference order / angles differ")
    feature_records = {(r["image"], r["angle"]): r for r in fm["features"]}
    required = {(c["image"], 0) for c in cases} | {(r, a) for r in references for a in angles}
    loaded = {(c["image"], 0) for c in cases} | {(references[target], a) for a in angles}
    require(len(feature_records) == len(fm["features"]) and set(feature_records) == required, "Feature manifest must exactly cover queries plus 64 reference views")
    disjoint_output(args.out, [args.bundle.resolve().parent, args.protocol.resolve().parent,
                    args.feature_manifest.resolve().parent, Path(__file__).resolve().parent,
                    *[Path(r["path"]).resolve().parent for r in feature_records.values()]])
    args.out.mkdir(parents=True, exist_ok=False)
    output_cases, parity, case_hashes, feature_hashes = [], [], [], []
    torch, device = None, None

    def budget():
        require(time.monotonic() - start <= p["budget"]["max_wall_seconds"], "Wall-time cap exceeded")
        require(sum(x.stat().st_size for x in args.out.rglob("*") if x.is_file()) <= p["budget"]["max_output_bytes"], "Output byte cap exceeded")
        if torch is not None and device.type == "cuda":
            require(torch.cuda.max_memory_allocated(device) <= p["budget"]["max_gpu_bytes"], "GPU allocation cap exceeded")

    try:
        paths = {}
        for identity, record in sorted(feature_records.items()):
            path = Path(record["path"])
            require(path.is_absolute(), "Feature paths must be absolute")
            require(sha(path) == record["sha256"], "Feature SHA256 mismatch: " + str(identity))
            paths[identity] = path
            feature_hashes.append(dict(image=identity[0], angle=identity[1], path=str(path), sha256=record["sha256"], loaded=identity in loaded))
            budget()
        case_paths = {}
        for c in cases:
            path = (args.bundle.resolve().parent / c["npz"]).resolve()
            require(args.bundle.resolve().parent in path.parents, "Case NPZ escapes the source bundle directory")
            require(sha(path) == c["npz_sha256"], "Case NPZ SHA256 mismatch: " + c["key"])
            require(Path(c["key"]).name == c["key"], "Unsafe output case key")
            case_paths[c["key"]] = path
            case_hashes.append(dict(key=c["key"], path=str(path), npz_sha256=c["npz_sha256"], metadata_sha256=metadata_sha(c)))
            budget()
        save(args.out / "input_hashes.json", dict(protocol_sha256=sha(args.protocol), bundle_sha256=sha(args.bundle),
             feature_manifest_sha256=sha(args.feature_manifest), cases=case_hashes, features=feature_hashes))
        import torch as torch_module
        import torch.nn.functional as F
        torch = torch_module
        device = torch.device(args.device)
        require(device.type in ("cpu", "cuda"), "Only CPU or CUDA is allowed")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if device.type == "cuda":
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, p["budget"]["max_gpu_bytes"] / total), device)
            torch.cuda.reset_peak_memory_stats(device)

        def feature(identity):
            with np.load(paths[identity], allow_pickle=False) as z:
                values, grid = z["features"], z["grid"]
            require(values.shape == (1024, 384) and values.dtype == np.float32 and np.isfinite(values).all() and grid.tolist() == [32, 32], "Invalid cached feature shape/dtype/grid")
            return values

        bank = F.normalize(torch.from_numpy(np.concatenate([feature((references[target], angle)) for angle in angles])).to(device), dim=1)
        (args.out / "cases").mkdir()
        for c in cases:
            with np.load(case_paths[c["key"]], allow_pickle=False) as z:
                # Deliberately never iterate z.files or open any other case array.
                keep, distances, indices = z["keep"], z["distances_by_ref"], z["indices_by_ref"]
            require(keep.dtype == np.bool_ and keep.shape == (32, 32), "Invalid keep")
            require(distances.shape == (8, 1024) and distances.dtype == np.float32 and np.isfinite(distances).all(), "Invalid distances")
            require(indices.shape == (8, 1024) and indices.dtype == np.int64 and np.all((indices >= 0) & (indices < 8192)), "Invalid indices")
            fresh = extract_query(feature((c["image"], 0)), bank, tokens, device, budget)
            error = float(np.max(np.abs(fresh["target_original_distances"].astype(float) - distances[target])))
            require(error <= p["numerical"]["distance_atol"], "Target distance parity failed: " + c["key"])
            require(np.array_equal(fresh["target_original_indices"], indices[target]), "Target NN index parity failed: " + c["key"])
            arms = compose_arms(distances, indices, fresh, target, tokens, p["arms"])
            names = [a["name"] for a in p["arms"]]
            old_k8 = distances.min(axis=0)
            k8_error = float(np.max(np.abs(arms["arm_distances"][names.index("K8")].astype(float) - old_k8)))
            require(k8_error <= p["numerical"]["distance_atol"], "K8 distance parity failed: " + c["key"])
            require(np.array_equal(arms["arm_distances"][names.index("K4")], distances[:4].min(axis=0)), "K4 endpoint mismatch")
            other = distances[[i for i in range(8) if i != target]].min(axis=0)
            require(np.array_equal(arms["arm_distances"][names.index("K7")], other), "K7 endpoint mismatch")
            output = args.out / "cases" / (c["key"] + ".npz")
            with output.open("xb") as stream:
                np.savez(stream, **arms, **fresh, keep=keep, old_target_distances=distances[target], old_K8_from_perref=old_k8)
            output_cases.append(dict(key=c["key"], image=c["image"], npz=str(output.relative_to(args.out)), npz_sha256=sha(output)))
            parity.append(dict(key=c["key"], target_distance_maxabs=error, target_indices_exact=True, K8_vs_old_perref_min_maxabs=k8_error, K4_exact=True, K7_exact=True))
            budget()
        if device.type == "cuda": torch.cuda.synchronize(device)
        result = dict(status="PASS", cases=output_cases, arm_names=[a["name"] for a in p["arms"]], token_ids=tokens,
                      source_sha256=sha(__file__), protocol_sha256=sha(args.protocol), input_bundle_sha256=sha(args.bundle),
                      feature_manifest_sha256=sha(args.feature_manifest), input_hashes_sha256=sha(args.out / "input_hashes.json"),
                      target_reference_index=target, target_reference=references[target], parity=parity,
                      feature_files_hashed=len(required), feature_files_loaded=len(loaded), unused_feature_files_hashed=len(required - loaded),
                      case_npz_fields_read=["keep", "distances_by_ref", "indices_by_ref"], model_forwards=0, training_updates=0,
                      elapsed_seconds=time.monotonic() - start, gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                      versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__, cuda=torch.version.cuda),
                      device=str(device), gpu_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                      scope="Pre-keep distance interventions only; no GT arrays, image/local decisions, threshold fitting, or signal selection. Old K8 parity uses the previously audited minimum of saved per-reference distances, not an extra NPZ field read.")
        save(args.out / "case_bundle.json", result)
        budget()
        print(json.dumps({k: result[k] for k in ("status", "model_forwards", "elapsed_seconds", "feature_files_hashed", "feature_files_loaded", "gpu_peak_allocated_bytes")}))
    except Exception as error:
        save(args.out / "failure.json", dict(status="FAILED", source_sha256=sha(__file__), exception=repr(error), traceback=traceback.format_exc(),
             completed_cases=len(output_cases), elapsed_seconds=time.monotonic() - start, model_forwards=0))
        raise


def self_test():
    import torch
    import torch.nn.functional as F
    similarity = torch.tensor([[.8, .8, .7, .2], [.1, .9, .9, .4], [1.0000001, .3, .2, .1]], dtype=torch.float32)
    tokens = [0, 1, 3]
    got = {k: v.numpy() for k, v in reduce_similarities(similarity, tokens).items()}
    require(got["target_original_indices"].tolist() == [0, 1, 0] and got["target_second_indices"].tolist() == [1, 2, 1], "Lowest-index first/second tie regression")
    for t in tokens:
        brute = similarity.clone(); brute[:, t] = -torch.inf
        val, idx = brute.max(1)
        candidate = np.where(got["target_original_indices"] == t, got["target_second_distances"], got["target_original_distances"])
        candidate_index = np.where(got["target_original_indices"] == t, got["target_second_indices"], got["target_original_indices"])
        require(np.array_equal(candidate, (1 - val).clamp_min(0).numpy()) and np.array_equal(candidate_index, idx.numpy()), "Top-two exclusion differs from full masking")
    require(got["target_original_distances"][2] == 0, "Clamp behavior changed")
    old = np.full((8, 3), .6, np.float32); old_idx = np.zeros((8, 3), np.int64)
    arms = [{"name": n} for n in ("K4", "K8", "K7")]
    for t in tokens: arms.extend([dict(name=f"DROP_{t}", operation="drop", token_id=t), dict(name=f"ADD_{t}", operation="add", token_id=t)])
    validate_arms(arms, tokens); composed = compose_arms(old, old_idx, got, 5, tokens, arms)
    names = [a["name"] for a in arms]; d = composed["arm_distances"]
    for t in tokens:
        require(np.all(d[names.index(f"DROP_{t}")] >= d[names.index("K8")]), "Drop monotonicity")
        require(np.all(d[names.index(f"ADD_{t}")] <= d[names.index("K7")]), "Add monotonicity")
    q = np.array([[1, 0, 0], [0, 1, 0]], np.float32)
    bank = F.normalize(torch.tensor([[1., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=torch.float32), dim=1)
    x = extract_query(q, bank, [0, 2], torch.device("cpu"))
    require(x["target_original_indices"].tolist() == [0, 2] and x["token_distances"].tolist() == [[0., 1.], [1., 0.]], "Cached feature normalization/cosine orientation")
    require(np.array_equal(composed["arm_distances"][0], old[:4].min(0)), "Unchanged K4")
    disjoint_output("/tmp/token-geometry-test/run/extracted", ["/tmp/token-geometry-test/run/source"])
    for bad in ("/tmp/token-geometry-test/run/source", "/tmp/token-geometry-test/run/source/child", "/tmp/token-geometry-test/run"):
        try: disjoint_output(bad, ["/tmp/token-geometry-test/run/source"])
        except ValueError: pass
        else: raise AssertionError("Overlapping output accepted")
    print("PASS: lowest-index ties, exact exclusion vs brute masking, clamp, add/drop monotonicity, normalization, token orientation, unchanged K4, protected-directory isolation; no scientific data opened")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "bundle", "feature-manifest", "out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test: self_test()
    elif all(getattr(args, name) is not None for name in ("protocol", "bundle", "feature_manifest", "out")): run(args)
    else: parser.error("Use --self-test or --protocol PATH --bundle PATH --feature-manifest PATH --out NEW_DIR --device DEVICE")
