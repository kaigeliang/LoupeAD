"""Frozen normal-only H/L factorial runner, with a separate historical-map gate.

CLI: parity|run --plan FILE --bundle FILE --execution FILE --output NEW_DIR
     --device cpu|GPU-UUID
No encoder, image decoder, test cohort, anomaly label, or approximate search.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import prepare_crop_feature_controls as prep

READOUT_ID = "crop6-unfused-stitch448-keep-before-sigma4-top2007-max-v1"
VERSION = "crop-feature-runner-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def payload_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def descriptor_path(parent, descriptor):
    p = Path(descriptor["path"])
    return p if p.is_absolute() else Path(parent) / p


def read_bound(parent, descriptor):
    path = descriptor_path(parent, descriptor)
    require(prep.sha(path) == descriptor["sha256"], "descriptor hash mismatch: " + str(path))
    return path, prep.read(path)


class Guard:
    def __init__(self, config):
        self.started = time.monotonic()
        self.seconds = float(config["max_wall_seconds"])
        require(np.isfinite(self.seconds) and self.seconds > 0, "invalid wall-time limit")
        self.gpu_limit = int(config.get("max_gpu_allocated_bytes", 0))
        self.torch = None

    def check(self):
        if time.monotonic() - self.started > self.seconds:
            raise TimeoutError("WALL_TIME_LIMIT_NO_AUTO_RESUME")
        if self.torch is not None and self.torch.cuda.max_memory_allocated() > self.gpu_limit:
            raise MemoryError("GPU_ALLOCATED_MEMORY_LIMIT")


class Matcher:
    """Exhaustive chunked FP32 matching; uploaded bank is reused across queries."""
    def __init__(self, config, device, guard):
        self.qc, self.bc = int(config["query_chunk"]), int(config["bank_chunk"])
        require(self.qc > 0 and self.bc > 0, "chunks must be positive")
        require(self.qc * self.bc * 4 <= int(config["max_similarity_bytes"]), "similarity workspace exceeds cap")
        self.guard, self.torch, self.device = guard, None, device
        self.identity = {"device": device, "numpy": np.__version__, "float": "float32", "tf32": False, "amp": False,
                         "query_chunk": self.qc, "bank_chunk": self.bc}
        if device != "cpu":
            require(device.startswith("GPU-"), "GPU device must be its UUID")
            require(config["allow_shared_gpu"] is True, "shared GPU requires explicit execution flag")
            require(guard.gpu_limit > 0, "GPU allocation cap required")
            require("torch" not in __import__("sys").modules, "select UUID before importing torch")
            os.environ["CUDA_VISIBLE_DEVICES"] = device
            inventory = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
            require(device in inventory.splitlines(), "requested GPU UUID not present")
            import torch
            require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "UUID selection did not yield one CUDA device")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.use_deterministic_algorithms(True)
            torch.set_num_threads(2)
            fraction = float(config["gpu_memory_fraction"])
            require(0 < fraction <= 1, "invalid GPU memory fraction")
            fraction = min(fraction, guard.gpu_limit / torch.cuda.get_device_properties(0).total_memory)
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            self.torch = guard.torch = torch
            self.identity.update(torch=torch.__version__, cuda=torch.version.cuda,
                                 gpu_name=torch.cuda.get_device_name(0), shared_gpu=True,
                                 effective_allocator_fraction=fraction, cpu_threads=2)

    def upload(self, bank):
        self.guard.check()
        prep.normalized_rows(np.asarray(bank))
        if self.torch is None:
            return np.ascontiguousarray(bank, dtype=np.float32)
        value = self.torch.from_numpy(np.ascontiguousarray(bank, dtype=np.float32)).to("cuda")
        self.guard.check()
        return value

    def nested(self, query, ordered_bank, cumulative_sizes):
        """Bank order is budget increments, NOT ordinary stratum concatenation."""
        require(query.ndim == 2 and query.dtype == np.float32 and len(query) > 0, "invalid query")
        prep.normalized_rows(query)
        sizes = [int(x) for x in cumulative_sizes]
        require(sizes == sorted(set(sizes)) and sizes[0] > 0 and sizes[-1] == len(ordered_bank), "invalid cumulative sizes")
        require(query.shape[1] == ordered_bank.shape[1], "dimension mismatch")
        outputs = {n: np.empty(len(query), np.float32) for n in sizes}
        for q0 in range(0, len(query), self.qc):
            self.guard.check()
            q = np.ascontiguousarray(query[q0:q0 + self.qc])
            if self.torch is None:
                best = np.full(len(q), -np.inf, np.float32)
            else:
                q = self.torch.from_numpy(q).to("cuda")
                best = self.torch.full((len(q),), -float("inf"), dtype=self.torch.float32, device="cuda")
            start = 0
            for n in sizes:
                for b0 in range(start, n, self.bc):
                    self.guard.check()
                    block = ordered_bank[b0:min(n, b0 + self.bc)]
                    if self.torch is None:
                        best = np.maximum(best, (q @ block.T).max(axis=1))
                    else:
                        best = self.torch.maximum(best, (q @ block.T).max(dim=1).values)
                if self.torch is None:
                    distance = np.maximum(np.float32(0), np.float32(1) - best)
                else:
                    distance = (1 - best).clamp_min(0).cpu().numpy()
                require(np.isfinite(distance).all(), "nonfinite matched distance")
                outputs[n][q0:q0 + len(q)] = distance
                start = n
        self.guard.check()
        return outputs


def nested_order(index_arrays, parent_size):
    """Return disjoint incremental rows while preserving each selector's order."""
    seen = np.zeros(parent_size, dtype=bool)
    increments, sizes = [], []
    for index in index_arrays:
        index = np.asarray(index)
        require(index.ndim == 1 and np.issubdtype(index.dtype, np.integer), "invalid index array")
        require(len(index) == len(np.unique(index)) and np.all((index >= 0) & (index < parent_size)), "duplicate/out-of-range indices")
        require(np.all(np.isin(np.flatnonzero(seen), index)), "non-nested index arrays")
        increments.append(index[~seen[index]])
        seen[index] = True
        sizes.append(len(index))
    require(sizes == sorted(set(sizes)), "budgets must strictly increase")
    return np.concatenate(increments), sizes


def map_readout(grids, native_wh, keep, stitch):
    require(grids.shape == (4, 32, 32) and np.isfinite(grids).all(), "invalid token grids")
    require(keep.shape == (32, 32) and np.isin(keep, [0, 1]).all(), "invalid keep")
    rendered = np.asarray(stitch(grids, native_wh, keep.astype(bool)))
    require(rendered.shape == (448, 448) and np.isfinite(rendered).all(), "invalid rendered map")
    a = rendered.astype(np.float64).ravel()
    k = len(a) // 100
    return rendered, {"top": float(np.partition(a, len(a) - k)[-k:].mean()), "max": float(a.max())}


def fit50(values):
    a = np.asarray(values, dtype=np.float64)
    require(a.shape == (50,) and np.isfinite(a).all(), "fit requires50 finite values")
    q1, med, q3 = np.quantile(a, [.25, .5, .75], method="linear")
    iqr = float(q3 - q1)
    require(iqr > 1e-6 * max(1., float(np.abs(a).max())), "DEGENERATE_IQR")
    return {"median": float(med), "iqr": iqr}


def calibrate(rows, plan):
    """Independent class/seed/arm fitting; inputs may arrive in any order."""
    by_key = defaultdict(dict)
    for row in rows:
        key = (row["class_name"], row["reference_seed"], row["arm_id"])
        require(row["image_id"] not in by_key[key], "duplicate scalar row")
        by_key[key][row["image_id"]] = row
    expected_keys = {(c, s, a["id"]) for c in plan["groups"] for s in plan["scope"]["reference_seeds"] for a in plan["arms"]}
    require(set(by_key) == expected_keys, "incomplete or extra class/seed/arm groups")
    parameters, output = [], []
    for (cls, seed, arm), items in sorted(by_key.items()):
        group = plan["groups"][cls]
        fi, ti = group["normal_fit"], group["normal_threshold"]
        require(len(fi) == len(ti) == 50 and not set(fi) & set(ti), "invalid calibration roles")
        require(set(items) == set(fi + ti), "incomplete or extra normal scalar cohort")
        require(all(items[i]["role"] == "normal_fit" for i in fi) and all(items[i]["role"] == "normal_threshold" for i in ti), "calibration role mismatch")
        fitted = {name: fit50([items[i][name] for i in fi]) for name in ("top", "max")}
        scores = {}
        for image_id, row in items.items():
            require(all(np.isfinite(row[x]) for x in ("top", "max")), "nonfinite scalar")
            scores[image_id] = max((row[x] - fitted[x]["median"]) / fitted[x]["iqr"] for x in ("top", "max"))
        threshold = float(np.sort([scores[i] for i in ti])[48])
        parameters.append({"class_name": cls, "reference_seed": seed, "arm_id": arm, **fitted,
                           "threshold": threshold, "strict_greater": True, "threshold_rank_1based": 49,
                           "fit_ids_sha256": payload_hash(np.asarray(fi, dtype="U")),
                           "threshold_ids_sha256": payload_hash(np.asarray(ti, dtype="U")),
                           "in_sample_threshold_reject_count": sum(scores[i] > threshold for i in ti),
                           "not_generalization_FPR": True})
        for image_id in sorted(items):
            output.append({**items[image_id], "score": float(scores[image_id]), "threshold": threshold,
                           "alarm": bool(scores[image_id] > threshold)})
    return parameters, output


def normal_contrasts(rows, budgets):
    paired = defaultdict(dict)
    for row in rows:
        key = (row["class_name"], row["reference_seed"], row["role"], row["image_id"])
        require(row["arm_id"] not in paired[key], "duplicate contrast row")
        paired[key][row["arm_id"]] = row
    specs = []
    for n in budgets:
        hh, hl, lh, ll = [f"Q{q}_B{b}_N{n}" for q, b in (("H", "H"), ("H", "L"), ("L", "H"), ("L", "L"))]
        specs.extend([(f"Q_given_BH_N{n}", {hh: 1, lh: -1}), (f"Q_given_BL_N{n}", {hl: 1, ll: -1}),
                      (f"B_given_QH_N{n}", {hh: 1, hl: -1}), (f"B_given_QL_N{n}", {lh: 1, ll: -1}),
                      (f"QxB_N{n}", {hh: 1, hl: -1, lh: -1, ll: 1})])
    for q in ("H", "L"):
        for b in ("H", "L"):
            for n in budgets[1:]:
                specs.append((f"capacity_Q{q}_B{b}_{n}_minus_{budgets[0]}", {f"Q{q}_B{b}_N{n}": 1, f"Q{q}_B{b}_N{budgets[0]}": -1}))
    result, summary = [], defaultdict(list)
    for (cls, seed, role, image), arms in sorted(paired.items()):
        for contrast, coefficients in specs:
            require(set(coefficients) <= set(arms), "incomplete contrast arms")
            values = {field: float(sum(v * arms[a][field] for a, v in coefficients.items())) for field in ("top", "max", "score")}
            result.append({"class_name": cls, "reference_seed": seed, "role": role, "image_id": image, "contrast": contrast, **values})
            for field, value in values.items():
                summary[(cls, seed, role, contrast, field)].append(value)
    aggregates = [{"class_name": k[0], "reference_seed": k[1], "role": k[2], "contrast": k[3], "readout": k[4],
                   "n_images": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)),
                   "min": float(min(v)), "max": float(max(v)), "not_independent_test_effect": True}
                  for k, v in sorted(summary.items())]
    return result, aggregates


class Bundle:
    def __init__(self, path, plan, guard):
        self.path, self.root, self.plan, self.guard = Path(path), Path(path).parent, plan, guard
        self.data = prep.read(path)
        require(self.data["schema"] == "crop-feature-bundle-v1", "bundle schema mismatch")
        require(self.data["source_binding_sha256"] == plan["source_binding_sha256"] and self.data["weight_sha256"] == plan["weight_sha256"], "bundle producer/weight mismatch")
        self.entries, self.verified = {}, set()
        for entry in self.data["images"]:
            image = entry["image_id"]
            require(image in plan["expected_images"] and image not in self.entries, "unexpected/duplicate bundle image")
            require(all(entry.get(k) == v for k, v in plan["expected_images"][image].items()), "bundle role/input identity mismatch")
            require(len(entry["native_wh"]) == 2 and all(type(v) is int and v > 0 for v in entry["native_wh"]), "invalid native_wh")
            self.entries[image] = entry
        require(set(self.entries) == set(plan["expected_images"]), "incomplete bundle image cohort")

    def array(self, image, branch):
        self.guard.check()
        entry = self.entries[image]
        descriptor = entry[branch]
        path = prep.safe_file(self.root, descriptor["path"])
        expected = (32, 32) if branch == "keep" else ((8, 4, 32, 32, 384) if entry["role"] == "reference" else (4, 32, 32, 384))
        array = np.load(path, mmap_mode="r", allow_pickle=False, max_header_size=16384)
        require(array.shape == expected and array.flags.c_contiguous, "feature shape/layout mismatch")
        key = (str(path), descriptor["sha256"], branch)
        if key not in self.verified:
            require(prep.sha(path) == descriptor["sha256"], "feature/keep file hash mismatch")
            if branch == "keep":
                require(array.dtype in (np.dtype(bool), np.dtype("uint8")) and np.isin(array, [0, 1]).all(), "invalid binary keep")
            else:
                prep.normalized_rows(array.reshape(-1, 384))
            if "payload_sha256" in descriptor:
                require(payload_hash(array) == descriptor["payload_sha256"], "feature payload hash mismatch")
            self.verified.add(key)
        self.guard.check()
        return array


def load_stitch(plan):
    for name, digest in plan["source_binding_sha256"].items():
        require(prep.sha(prep.SOURCE / name) == digest, "frozen producer binding changed: " + name)
    path = prep.SOURCE / "pilot_core.py"
    spec = importlib.util.spec_from_file_location("_frozen_crop6_readout", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.stitch


def bank_for(bundle, ids, branch, budgets, subset_seed, config):
    estimated = 3 * 131072 * 384 * 4 + 2 * 4096 * 384 * 4 + int(config["max_similarity_bytes"])
    require(estimated <= int(config["max_host_working_bytes"]), "estimated bank/query workspace exceeds host cap")
    arrays = [np.asarray(bundle.array(image, branch)).reshape(-1, 384) for image in ids]
    parent = np.concatenate(arrays)
    indices = [prep.nested_indices(ids, n // 128, subset_seed=subset_seed) for n in budgets]
    order, sizes = nested_order(indices, len(parent))
    return np.ascontiguousarray(parent[order]), sizes


def resource_snapshot(device):
    if device == "cpu":
        return {"device": "cpu"}
    result = {"device": device, "concurrency_disclosed": True, "isolated_efficiency_benchmark": False}
    for name, argv in [("gpus", ["nvidia-smi", "--query-gpu=uuid,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"]),
                       ("processes", ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader"])]:
        try:
            result[name] = subprocess.check_output(argv, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError) as exc:
            result[name] = {"read_error": str(exc)}
    return result


def binding_signature(plan_path, bundle_path, execution, matcher):
    return {"runner_sha256": prep.sha(__file__), "plan_sha256": prep.sha(plan_path), "bundle_sha256": prep.sha(bundle_path),
            "preparation_helper_sha256": prep.sha(prep.__file__),
            "export_receipt_sha256": execution["export_receipt"]["sha256"],
            "exporter_source_sha256": execution["exporter_source_sha256"],
            "readout_id": READOUT_ID, "backend": matcher.identity,
            "parity_tolerance": execution["parity_tolerance"],
            "null_probe_tokens_per_crop": execution["null_probe_tokens_per_crop"],
            "null_probe_abs_tolerance": execution["null_probe_abs_tolerance"],
            "historical_normal_descriptor": execution["historical_normal_descriptor"]["sha256"]}


def verify_export_lineage(export, bundle, plan, execution):
    lineage = export["lineage"]
    require(lineage == bundle.data.get("lineage"), "export/bundle lineage mismatch")
    exporter = Path(__file__).with_name("export_crop_features.py")
    require(prep.sha(exporter) == execution["exporter_source_sha256"] == export["exporter_sha256"], "exporter source seal mismatch")
    for field in plan["lineage_gate"]["required_fields"]:
        if field != "export_or_recovery_receipt_sha256":
            require(field in lineage and lineage[field] not in (None, "", {}), "missing export provenance: " + field)
    require(lineage["origin_kind"] == export["origin_kind"] == "separately_authorized_new_encoding", "export origin mismatch")
    inventory = prep.read(prep.SOURCE / "resources/source_inventory.json")
    require(lineage["encoder_source_sha256"] == inventory["dinov2_source_sha256"], "encoder source differs from frozen inventory")
    require(lineage["runtime_versions"] == export["runtime_versions"], "export runtime metadata mismatch")
    files = {"token_geometry.json": lineage["token_geometry_manifest_sha256"],
             "keep_provenance.json": lineage["keep_provenance_receipt_sha256"],
             "file_payload_hashes.json": lineage["file_and_payload_hash_manifest_sha256"]}
    for branch in ("H", "L"):
        files[f"recipe_{branch}.json"] = lineage["preprocessing_recipe_sha256_by_branch"][branch]
        files[f"view_hashes_{branch}.json"] = lineage["view_hash_manifest_sha256_by_branch"][branch]
    for filename, digest in files.items():
        require(prep.sha(bundle.root / filename) == digest, "lineage manifest file hash mismatch: " + filename)
    manifests = prep.read(bundle.root / "file_payload_hashes.json")
    expected = {(image, branch): entry[branch] for image, entry in bundle.entries.items()
                for branch in (("H", "L") if entry["role"] == "reference" else ("H", "L", "keep"))}
    seen = set()
    for record in manifests:
        key = record["image_id"], record["branch"]
        require(key in expected and key not in seen, "payload manifest identity mismatch")
        require(all(record.get(k) == v for k, v in expected[key].items()), "payload manifest descriptor mismatch")
        seen.add(key)
    require(seen == set(expected), "incomplete payload manifest")
    geometry = prep.read(bundle.root / "token_geometry.json")
    coordinates = {x["image_id"]: x for x in geometry["images"]}
    require(len(coordinates) == len(geometry["images"]) and set(coordinates) == set(bundle.entries), "geometry manifest identities differ")
    require(all(coordinates[i]["native_wh"] == e["native_wh"] for i, e in bundle.entries.items()), "native dimension provenance mismatch")
    keeps = prep.read(bundle.root / "keep_provenance.json")
    expected_keeps = {i for i, e in bundle.entries.items() if e["role"] != "reference"}
    require(len(keeps) == len(expected_keeps) and {x["image_id"] for x in keeps} == expected_keeps, "keep provenance cohort mismatch")
    require(all(x["payload_sha256"] == bundle.entries[x["image_id"]]["keep"]["payload_sha256"] for x in keeps), "keep payload provenance mismatch")
    for branch in ("H", "L"):
        views = prep.read(bundle.root / f"view_hashes_{branch}.json")
        require(len(views) == len(bundle.entries) and {x["image_id"] for x in views} == set(bundle.entries), "view manifest cohort mismatch")
        require(all(len(x["view_payload_sha256"]) == (32 if bundle.entries[x["image_id"]]["role"] == "reference" else 4) for x in views), "view count/layout mismatch")
    return {"verified_manifest_sha256": files, "source_authenticated_by_sealed_exporter_receipt": True}


def real_null_probe(query, base_bank, matcher, tokens_per_crop, tolerance):
    require(tokens_per_crop == 16 and tolerance == 2e-6, "real null probe contract changed")
    require(query.shape[0] == 4096, "null probe requires four complete crop grids")
    indices = np.concatenate([np.arange(crop * 1024, crop * 1024 + tokens_per_crop) for crop in range(4)])
    probe = query[indices]
    outputs = {}
    for name in ("original", "reverse", "duplicate4"):
        host = base_bank if name == "original" else (base_bank[::-1] if name == "reverse" else np.tile(base_bank, (4, 1)))
        uploaded = matcher.upload(host)
        outputs[name] = matcher.nested(probe, uploaded, [len(host)])[len(host)]
        del uploaded, host
    errors = {name: float(np.abs(outputs[name] - outputs["original"]).max()) for name in ("reverse", "duplicate4")}
    require(all(x <= tolerance for x in errors.values()), "REAL_NORMAL_NULL_PROBE_FAILED: " + json.dumps(errors))
    return {"query_token_indices": indices.tolist(), "query_tokens": len(indices), "distinct_bank_tokens": len(base_bank),
            "storage_rows": {"original": len(base_bank), "reverse": len(base_bank), "duplicate4": len(base_bank) * 4},
            "max_abs_error": errors, "tolerance": tolerance,
            "distance_sha256": {name: payload_hash(value) for name, value in outputs.items()}}


def historical_map(parent, descriptor, checked):
    path = descriptor_path(parent, descriptor)
    key = (str(path), descriptor["sha256"])
    if key not in checked:
        require(prep.sha(path) == descriptor["sha256"], "historical normal map hash mismatch")
        checked.add(key)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            array = np.array(z[descriptor["array_key"]])
    else:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    require(array.shape == (448, 448) and np.isfinite(array).all(), "invalid historical normal map")
    return array


def parity(bundle, plan, execution, matcher, stitch, output, execution_parent):
    descriptor_path_, historical = read_bound(execution_parent, execution["historical_normal_descriptor"])
    require(historical["readout_id"] == READOUT_ID and historical["source_binding_sha256"] == plan["source_binding_sha256"], "historical readout/source mismatch")
    require(historical["normal_only"] is True, "historical descriptor must be normal-only")
    records = historical["records"]
    require(0 < len(records) <= int(execution["max_parity_records"]), "parity record cap")
    seen, coverage, grouped = set(), set(), defaultdict(list)
    for record in records:
        cls, seed, image, branch = record["class_name"], record["reference_seed"], record["image_id"], record["branch"]
        require(cls in plan["groups"] and seed in plan["scope"]["reference_seeds"] and branch in ("H", "L"), "invalid parity group")
        require(image in bundle.entries and bundle.entries[image]["class_name"] == cls and bundle.entries[image]["role"] in ("normal_fit", "normal_threshold"), "non-normal parity row")
        key = cls, seed, image, branch
        require(key not in seen, "duplicate parity record")
        seen.add(key)
        coverage.add((cls, seed, branch, bundle.entries[image]["role"]))
        grouped[(cls, seed, branch)].append(record)
    required = {(c, s, b, r) for c in plan["groups"] for s in plan["scope"]["reference_seeds"] for b in ("H", "L") for r in ("normal_fit", "normal_threshold")}
    require(coverage == required, "parity must cover each class/seed/H-L/normal-role")
    tol = execution["parity_tolerance"]
    require(tol == {"map_abs": 2e-5, "top_abs": 2e-5, "max_abs": 2e-5, "rtol": 0}, "historical tolerance must equal frozen2e-5 absolute")
    checks, null_checks, checked_files = [], [], set()
    for (cls, seed, branch), subset in sorted(grouped.items()):
        ids = plan["groups"][cls]["references"][str(seed)]
        host, sizes = bank_for(bundle, ids, branch, [32768, 131072], plan["subset"]["seed"], execution)
        require(sizes == [32768, 131072], "parity bank budgets changed")
        anchor = plan["groups"][cls]["normal_fit"][0]
        require(anchor in {r["image_id"] for r in subset}, "parity must include first fit normal for null probe")
        query = bundle.array(anchor, branch).reshape(-1, 384)
        null = real_null_probe(query, host[:32768], matcher, execution["null_probe_tokens_per_crop"], execution["null_probe_abs_tolerance"])
        null_checks.append({"class_name": cls, "reference_seed": seed, "branch": branch, "image_id": anchor, **null})
        bank = matcher.upload(host)
        del host
        for record in subset:
            image = record["image_id"]
            query = bundle.array(image, branch).reshape(-1, 384)
            distance = matcher.nested(query, bank, [131072])[131072]
            rendered, values = map_readout(distance.reshape(4, 32, 32), bundle.entries[image]["native_wh"], bundle.array(image, "keep"), stitch)
            old = historical_map(descriptor_path_.parent, record["map"], checked_files)
            a = old.astype(np.float64).ravel()
            old_values = {"top": float(np.partition(a, len(a) - 2007)[-2007:].mean()), "max": float(a.max())}
            errors = {"map_abs": float(np.abs(rendered.astype(np.float64) - old).max()),
                      "top_abs": abs(values["top"] - old_values["top"]), "max_abs": abs(values["max"] - old_values["max"])}
            check = {"class_name": cls, "reference_seed": seed, "image_id": image, "branch": branch,
                     "role": bundle.entries[image]["role"], "errors": errors, "map_sha256": payload_hash(rendered)}
            checks.append(check)
            require(all(errors[k] <= tol[k] for k in errors), "HISTORICAL_NORMAL_MAP_PARITY_FAILED: " + json.dumps(check))
        del bank
    write_json(output / "parity_checks.json", checks)
    write_json(output / "real_null_checks.json", null_checks)
    return {"status": "PARITY_PASS", "normal_only": True, "records": len(checks),
            "real_null_groups": len(null_checks), "real_null_pass": True,
            "real_null_max_errors": {k: max(x["max_abs_error"][k] for x in null_checks) for k in ("reverse", "duplicate4")},
            "max_errors": {k: max(x["errors"][k] for x in checks) for k in ("map_abs", "top_abs", "max_abs")}}


def run_matrix(bundle, plan, execution, matcher, stitch, output):
    budgets = sorted({a["bank_distinct_token_count"] for a in plan["arms"]})
    expected_arms = {f"Q{q}_B{b}_N{n}" for n in (32768, 65536, 131072) for q in ("H", "L") for b in ("H", "L")}
    require({a["id"] for a in plan["arms"]} == expected_arms and len(plan["arms"]) == 12, "factorial matrix changed")
    rows = []
    with (output / "scalar_rows.jsonl").open("x") as stream:
        for cls, group in plan["groups"].items():
            images = group["normal_fit"] + group["normal_threshold"]
            for seed in plan["scope"]["reference_seeds"]:
                ids = group["references"][str(seed)]
                for bank_branch in ("H", "L"):
                    host, sizes = bank_for(bundle, ids, bank_branch, budgets, plan["subset"]["seed"], execution)
                    bank = matcher.upload(host)
                    del host
                    for image in images:
                        keep = bundle.array(image, "keep")
                        for query_branch in ("H", "L"):
                            query = bundle.array(image, query_branch).reshape(-1, 384)
                            distances = matcher.nested(query, bank, sizes)
                            for n, distance in distances.items():
                                rendered, values = map_readout(distance.reshape(4, 32, 32), bundle.entries[image]["native_wh"], keep, stitch)
                                row = {"class_name": cls, "reference_seed": seed, "image_id": image,
                                       "role": bundle.entries[image]["role"], "condition": "clean",
                                       "arm_id": f"Q{query_branch}_B{bank_branch}_N{n}", **values,
                                       "token_distance_sha256": payload_hash(distance), "map_sha256": payload_hash(rendered)}
                                stream.write(json.dumps(row, allow_nan=False) + "\n")
                                rows.append(row)
                        stream.flush()
                    del bank
    parameters, calibrated = calibrate(rows, plan)
    write_json(output / "calibration.json", parameters)
    write_json(output / "normal_scores.json", calibrated)
    effects, summaries = normal_contrasts(calibrated, budgets)
    with (output / "paired_normal_effects.jsonl").open("x") as stream:
        for row in effects:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(output / "normal_contrast_summary.json", {"scope": "Descriptive paired normal fit/threshold diagnostics; no independent FPR, recall, AUROC, equivalence or novelty claim.", "summaries": summaries})
    return {"status": "NORMAL_MATRIX_COMPLETE", "normal_only": True, "scalar_rows": len(rows), "calibration_groups": len(parameters),
            "test_images_read": 0, "gt_masks_read": 0, "generalization_metrics_computed": False,
            "null_controls": "Real normal first-fit 64-token reverse/duplicate probes required in bound parity receipt; no new anomaly outcomes."}


def execute(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    guard, matcher = None, None
    base = {"version": VERSION, "stage": args.stage, "runner_sha256": prep.sha(__file__), "device": args.device}
    try:
        execution = prep.read(args.execution)
        require(execution["version"] == "crop-feature-run-execution-v1", "execution schema mismatch")
        require(execution["authorized"] is True and execution["stage"] == args.stage, "execution stage not authorized")
        require(execution["device"] == args.device, "CLI device does not match sealed execution")
        require(execution["runner_source_sha256"] == base["runner_sha256"], "runner source seal mismatch")
        require(execution["plan_sha256"] == prep.sha(args.plan) and execution["bundle_sha256"] == prep.sha(args.bundle), "plan/bundle seal mismatch")
        base.update(execution_sha256=prep.sha(args.execution), plan_sha256=execution["plan_sha256"], bundle_sha256=execution["bundle_sha256"])
        guard = Guard(execution)
        plan = prep.read(args.plan)
        require(prep.sha(prep.__file__) == plan["preparation_script_sha256"], "preparation helper source seal mismatch")
        base["preparation_helper_sha256"] = plan["preparation_script_sha256"]
        source_binding, source_groups, expected_images, source_weight = prep.source_contract()
        require(plan["source_binding_sha256"] == source_binding and plan["groups"] == source_groups
                and plan["expected_images"] == expected_images and plan["weight_sha256"] == source_weight,
                "plan no longer matches frozen source contract")
        require(plan["scope"]["conditions"] == ["clean"] and plan["scope"]["query_roles"] == ["normal_fit", "normal_threshold"], "normal-only scope changed")
        _, export = read_bound(Path(args.execution).parent, execution["export_receipt"])
        require(export["status"] == "EXPORT_COMPLETE" and export["normal_only"] is True, "export not complete normal-only")
        require(export["bundle_sha256"] == execution["bundle_sha256"] and export["plan_sha256"] == execution["plan_sha256"], "export binding mismatch")
        require(export["source_binding_sha256"] == plan["source_binding_sha256"] and export["weight_sha256"] == plan["weight_sha256"], "export source/weight mismatch")
        require(export["origin_kind"] == "separately_authorized_new_encoding", "runner requires authenticated new export receipt")
        bundle = Bundle(args.bundle, plan, guard)
        base["export_lineage_verification"] = verify_export_lineage(export, bundle, plan, execution)
        stitch = load_stitch(plan)
        base["resources_before"] = resource_snapshot(args.device)
        matcher = Matcher(execution, args.device, guard)
        signature = binding_signature(args.plan, args.bundle, execution, matcher)
        if args.stage == "run":
            _, receipt = read_bound(Path(args.execution).parent, execution["parity_receipt"])
            require(receipt["status"] == "PARITY_PASS" and receipt["binding_signature"] == signature, "normal parity gate missing/stale/backend mismatch")
            require(receipt["normal_only"] is True and receipt["real_null_pass"] is True
                    and receipt["real_null_groups"] == len(plan["groups"]) * len(plan["scope"]["reference_seeds"]) * 2,
                    "real normal null gate missing/incomplete")
        details = parity(bundle, plan, execution, matcher, stitch, output, Path(args.execution).parent) if args.stage == "parity" else run_matrix(bundle, plan, execution, matcher, stitch, output)
        guard.check()
        artifacts = {p.name: prep.sha(p) for p in output.iterdir() if p.is_file()}
        receipt = {**base, **details, "binding_signature": signature, "artifacts": artifacts,
                   "wall_seconds": time.monotonic() - started, "verified_feature_file_keys": len(bundle.verified),
                   "resources_after": resource_snapshot(args.device), "isolated_efficiency_benchmark": False}
        if matcher.torch is not None:
            receipt["peak_gpu_allocated_bytes"] = matcher.torch.cuda.max_memory_allocated()
            receipt["peak_gpu_reserved_bytes"] = matcher.torch.cuda.max_memory_reserved()
        write_json(output / "receipt.json", receipt)
        return receipt
    except BaseException as exc:
        failure = {**base, "status": "FAILED", "error_type": type(exc).__name__, "error": str(exc),
                   "wall_seconds": time.monotonic() - started, "auto_resume": False, "partial_artifacts_not_results": True}
        write_json(output / "failure.json", failure)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["parity", "run"])
    for name in ("plan", "bundle", "execution", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", required=True)
    args = p.parse_args()
    result = execute(args)
    print(json.dumps({"status": result["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
