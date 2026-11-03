#!/usr/bin/env python3
"""Profile the unchanged official representation on eight fixed query images.

Usage: python profile_progressive_baseline.py --protocol FROZEN.json --run RUN
Only this profiler reserves encoder calls: 2 classes * (1 warmup + 4 * 3) = 26.
Stage synchronization intentionally instruments the latency; it is not an
uninterrupted or isolated-throughput benchmark. No ground-truth masks are read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"
os.environ["XFORMERS_DISABLED"] = "1"
sys.dont_write_bytecode = True

import numpy as np

CLASSES = ("capsules", "cashew")
CLASSIFICATION_COMPONENTS = (
    "rgb_decode", "prepare", "image_upload", "encoder", "feature_download",
    "pca_mask", "normalization", "foreground_selection", "query_upload",
    "torch_matching", "distance_download", "image_score",
)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def append(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def top1(values):
    values = np.asarray(values).ravel()
    if not values.size or not np.isfinite(values).all():
        raise ValueError("top1 requires finite nonempty values")
    return float(np.sort(values)[-max(1, int(values.size * .01)):].mean())


def select_queries(cohort):
    selected = {}
    for cls in CLASSES:
        selected[cls] = []
        for label in (0, 1):
            rows = sorted((r for r in cohort["samples"] if r["class_name"] == cls
                           and r["role"] == "query" and r["label"] == label),
                          key=lambda row: row["image"])
            if len(rows) < 2:
                raise ValueError(f"need two fixed query images for {cls}/{label}")
            selected[cls].extend(rows[:2])
    if len({r["image"] for rows in selected.values() for r in rows}) != 8:
        raise ValueError("profile images must be eight distinct sources")
    return selected


def exhaustive_torch(query, bank, torch, query_chunk=1024, bank_chunk=4096):
    """Exact exhaustive unit-descriptor squared-L2/2, same FP32 arithmetic.

    This is the controlled CUDA implementation, not an official FAISS timing.
    All bank rows are searched; bank-norm work belongs to matching each time.
    """
    bn = (bank * bank).sum(1)
    result = []
    for start in range(0, len(query), query_chunk):
        q = query[start:start + query_chunk]
        qn = (q * q).sum(1, keepdim=True)
        best = torch.full((len(q),), float("inf"), dtype=q.dtype, device=q.device)
        for off in range(0, len(bank), bank_chunk):
            distance = ((qn + bn[None, off:off + bank_chunk]
                         - 2 * q @ bank[off:off + bank_chunk].T) * .5).clamp_min(0)
            best = torch.minimum(best, distance.min(1).values)
        result.append(best)
    return torch.cat(result)


def snapshot():
    """Read-only resource evidence; never infer exclusivity from a snapshot."""
    commands = {
        "gpus": ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
        "processes": ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                      "--format=csv,noheader,nounits"],
    }
    result = {"unix_time": time.time(), "pid": os.getpid()}
    for name, command in commands.items():
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=10)
            result[name] = dict(exit_code=done.returncode, stdout=done.stdout.strip(),
                                stderr=done.stderr.strip())
        except (OSError, subprocess.TimeoutExpired) as error:
            result[name] = dict(error=repr(error))
    return result


def summarize(records):
    measured = [r for r in records if not r["warmup"]]
    groups = {"all": measured, **{c: [r for r in measured if r["class_name"] == c] for c in CLASSES}}
    result = {}
    keys = (*CLASSIFICATION_COMPONENTS, "native_heatmap", "classification_component_sum",
            "full_heatmap_component_sum", "classification_observed", "full_heatmap_observed")
    for name, rows in groups.items():
        if not rows:
            raise ValueError("empty measured profile group")
        moments = {}
        for key in keys:
            values = [r["seconds"][key] * 1000 for r in rows]
            moments[key] = dict(mean_ms=statistics.mean(values), median_ms=statistics.median(values),
                                sample_std_ms=statistics.stdev(values) if len(values) > 1 else 0.)
        faiss_times = [r["faiss_cached_matching_seconds"] * 1000 for r in rows
                       if r["faiss_cached_matching_seconds"] is not None]
        result[name] = dict(measured_records=len(rows), distinct_images=len({r["image"] for r in rows}),
            timing=moments, maximum_peak_gpu_bytes=max(r["peak_gpu_bytes"] for r in rows),
            faiss_cached_matching=None if not faiss_times else dict(mean_ms=statistics.mean(faiss_times),
                median_ms=statistics.median(faiss_times), records=len(faiss_times)))
    return result


def profile(protocol_path, run):
    p = read(protocol_path)
    if p["status"] != "FROZEN":
        raise ValueError("profiling requires a frozen protocol")
    if p["code_sha256"][Path(__file__).name] != sha(__file__):
        raise ValueError("profile source hash mismatch")
    config = p.get("profile", {})
    cap, seconds = int(config.get("forward_cap", 32)), float(config.get("seconds", 300))
    if not (26 <= cap <= 32 and 0 < seconds <= 300):
        raise ValueError("profile budget outside authorized bounds")
    if config.get("repeats", 3) != 3 or config.get("seed", 0) != 0:
        raise ValueError("only fixed seed0 / three repeats authorized")
    if tuple(config.get("classes", CLASSES)) != CLASSES:
        raise ValueError("profile classes changed")
    run = Path(run)
    if "run_root" in p and run.resolve() != Path(p["run_root"]).resolve():
        raise ValueError("run directory differs from protocol")
    run.mkdir(parents=True, exist_ok=True)
    outputs = [run / name for name in ("profile.json", "profile_forward_ledger.jsonl",
                                       "profile_records.jsonl", "profile_failure.json")]
    arrays = run / "profile_arrays"
    if any(path.exists() for path in outputs) or arrays.exists():
        raise FileExistsError("profile output or partial attempt already exists")
    # Exclusive claim prevents duplicate profiler processes in the shared run.
    with outputs[1].open("x"):
        pass
    arrays.mkdir()
    sources = {str(Path(protocol_path).resolve()): sha(protocol_path),
               str(Path(__file__).resolve()): sha(__file__)}
    records, count, start, resources = [], 0, None, []
    try:
        source, data, asset = map(Path, (p["source_run"], p["data_root"], p["asset_root"]))

        def bind(path, expected):
            path = Path(path)
            if sha(path) != expected:
                raise ValueError(f"input hash mismatch: {path}")
            sources[str(path.resolve())] = expected

        required = {"protocol.json", "cohort.json", "prediction_seal.json", "feature_manifest.json",
                    "bank_manifest.json", "parity.json", "execution.json", "predictions/manifest.json"}
        if not required.issubset(p["parent_hashes"]):
            raise ValueError("incomplete frozen parent identity chain")
        for name, expected in p["parent_hashes"].items():
            bind(source / name, expected)
        for name, expected in p["asset_sha256"].items():
            bind(asset / name, expected)
        parent = read(source / "protocol.json")
        cohort = read(source / "cohort.json")
        if cohort["protocol_sha256"] != p["parent_hashes"]["protocol.json"]:
            raise ValueError("parent cohort protocol mismatch")
        selected = select_queries(cohort)
        prediction_manifest = {(r["image"], r["seed"]): r for r in read(source / "predictions/manifest.json")}
        feature_manifest = {r["file"]: r["sha256"] for r in read(source / "feature_manifest.json")}
        saved, bank_arrays, bank_metadata = {}, {}, {}
        for cls, rows in selected.items():
            bankrow, = [b for b in read(source / "bank_manifest.json") if b["class_name"] == cls and b["seed"] == 0]
            bind(source / bankrow["file"], bankrow["sha256"])
            with np.load(source / bankrow["file"], allow_pickle=False) as z:
                bank_arrays[cls] = np.ascontiguousarray(z["deep"], dtype=np.float32)
            bank_metadata[cls] = dict(file=bankrow["file"], sha256=bankrow["sha256"],
                                      rows=len(bank_arrays[cls]), bytes=bank_arrays[cls].nbytes)
            for row in rows:
                bind(data / row["image"], row["sha256"])
                rec = prediction_manifest[row["image"], 0]
                bind(source / "predictions" / rec["file"], rec["sha256"])
                bind(source / rec["feature_file"], feature_manifest[rec["feature_file"]])
                with np.load(source / "predictions" / rec["file"], allow_pickle=False) as z:
                    saved[row["image"]] = {k: z[k].copy() for k in ("grid_scores", "image_scores", "keep", "native_hw", "grid_hw")}
                with np.load(source / rec["feature_file"], allow_pickle=False) as z:
                    saved[row["image"]]["raw_deep"] = z["raw_deep"].copy()
        resources.append(dict(stage="before_model_load", **snapshot()))
        import cv2
        import torch
        import faiss
        from scipy.ndimage import gaussian_filter
        torch.set_num_threads(2)
        faiss.omp_set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device(config.get("device", "cuda:0"))
        if device.type != "cuda":
            raise ValueError("production profiling requires the frozen CUDA device")
        torch.cuda.set_device(device)
        sys.path.insert(0, str(asset / "scripts/p1"))
        from run_rotref_minimal import load_frozen_model
        wrapper = load_frozen_model(str(device), dict(smaller_edge=448))
        wrapper.model.eval().requires_grad_(False)
        cpu_indices = {}
        for cls, bank in bank_arrays.items():
            if hasattr(faiss, "IndexFlatL2"):
                index = faiss.IndexFlatL2(bank.shape[1]); index.add(bank)
                cpu_indices[cls] = index
        runtime = dict(torch=str(torch.__version__), numpy=np.__version__, faiss=getattr(faiss, "__version__", "unknown"),
            cuda=torch.version.cuda, device=str(device), gpu_name=torch.cuda.get_device_name(device),
            cpu_threads=2, tf32_matmul=False, tf32_cudnn=False,
            sdpa_default_flags=dict(flash=torch.backends.cuda.flash_sdp_enabled(),
                efficient=torch.backends.cuda.mem_efficient_sdp_enabled(), math=torch.backends.cuda.math_sdp_enabled()),
            standard_kernel="default dispatch; no backend override or kernel profiling")
        resources.append(dict(stage="loaded_before_profile", **snapshot()))
        distance_tolerance = float(p.get("distance_tolerance", 2e-5))
        raw_tolerance = float(p.get("raw_feature_tolerance", parent.get("raw_feature_tolerance", 2e-4)))
        if not (0 < distance_tolerance <= 2e-5 and 0 < raw_tolerance <= 2e-4):
            raise ValueError("profile parity tolerances cannot be relaxed")
        memory_cap = int(config.get("gpu_bytes", p.get("gpu_bytes", 20 * 1024**3)))
        start = time.monotonic()

        def guard():
            if time.monotonic() - start > seconds:
                raise RuntimeError("profile wall budget exceeded")
            if torch.cuda.max_memory_allocated(device) > memory_cap:
                raise RuntimeError("profile GPU memory budget exceeded")

        for cls, rows in selected.items():
            # Only one class bank is resident: peak reflects this query's model/bank.
            bank = torch.from_numpy(bank_arrays[cls]).to(device)
            torch.cuda.synchronize(device)
            sequence = [(rows[0], -1)] + [(row, repeat) for repeat in range(3) for row in rows]
            for row, repeat in sequence:
                guard()
                if count + 1 > cap:
                    raise RuntimeError("profile forward cap exceeded")
                count += 1
                append(outputs[1], dict(number=count, image=row["image"], class_name=cls, seed=0,
                                        repeat=repeat, warmup=repeat < 0, reason="official_profile"))
                timing = {}

                def timed(name, operation):
                    torch.cuda.synchronize(device)
                    then = time.perf_counter()
                    value = operation()
                    torch.cuda.synchronize(device)
                    timing[name] = time.perf_counter() - then
                    return value

                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                began = time.perf_counter()
                rgb = timed("rgb_decode", lambda: cv2.cvtColor(cv2.imread(str(data / row["image"])), cv2.COLOR_BGR2RGB))
                prepared, grid = timed("prepare", lambda: wrapper.prepare_image(rgb))
                image = timed("image_upload", lambda: prepared.unsqueeze(0).to(device))
                with torch.inference_mode():
                    feature = timed("encoder", lambda: wrapper.model.get_intermediate_layers(image, n=[11], norm=True)[0][0])
                    raw = timed("feature_download", lambda: feature.cpu().numpy())

                    def mask():
                        np.random.seed(0)
                        return np.asarray(wrapper.compute_background_mask(raw, grid, threshold=10, masking_type=True), bool)

                    keep = timed("pca_mask", mask)

                    def normalize():
                        unit = raw.copy()
                        faiss.normalize_L2(unit)
                        return unit

                    unit = timed("normalization", normalize)
                    query_cpu = timed("foreground_selection", lambda: np.ascontiguousarray(unit[keep]))
                    query = timed("query_upload", lambda: torch.from_numpy(query_cpu).to(device))
                    distances_gpu = timed("torch_matching", lambda: exhaustive_torch(query, bank, torch))
                    distances = timed("distance_download", lambda: distances_gpu.cpu().numpy())

                    def score():
                        values = np.zeros(int(np.prod(grid)), dtype=np.float64)
                        values[keep] = distances
                        return values, top1(values)

                    values, image_score = timed("image_score", score)
                    timing["classification_observed"] = time.perf_counter() - began
                    native = timed("native_heatmap", lambda: gaussian_filter(
                        cv2.resize(values.reshape(grid), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR), sigma=4))
                    timing["full_heatmap_observed"] = time.perf_counter() - began
                timing["classification_component_sum"] = sum(timing[k] for k in CLASSIFICATION_COMPONENTS)
                timing["full_heatmap_component_sum"] = timing["classification_component_sum"] + timing["native_heatmap"]
                peak = int(torch.cuda.max_memory_allocated(device))
                guard()
                expected = saved[row["image"]]
                if not np.array_equal(keep, expected["keep"]) or not np.array_equal(grid, expected["grid_hw"]):
                    raise ValueError("saved official mask/grid parity failed")
                if not np.array_equal(rgb.shape[:2], expected["native_hw"]) or not np.isfinite(native).all():
                    raise ValueError("saved native geometry or finite heatmap check failed")
                raw_error = float(np.max(np.abs(raw - expected["raw_deep"])))
                grid_error = float(np.max(np.abs(values - expected["grid_scores"][0].ravel())))
                score_error = abs(image_score - float(expected["image_scores"][0]))
                if raw_error > raw_tolerance or max(grid_error, score_error) > distance_tolerance:
                    raise ValueError(f"saved official parity: raw={raw_error}, grid={grid_error}, score={score_error}")
                faiss_seconds, faiss_error = None, None
                if cls in cpu_indices:
                    torch.cuda.synchronize(device)
                    then = time.perf_counter()
                    reference_distances = cpu_indices[cls].search(query_cpu, 1)[0][:, 0] * .5
                    torch.cuda.synchronize(device)
                    faiss_seconds = time.perf_counter() - then
                    faiss_error = float(np.max(np.abs(distances - reference_distances)))
                    if faiss_error > distance_tolerance:
                        raise ValueError(f"FAISS/Torch matching parity {faiss_error}")
                record = dict(image=row["image"], class_name=cls, label=row["label"], seed=0, repeat=repeat,
                    warmup=repeat < 0, seconds=timing, peak_gpu_bytes=peak, keep_count=int(keep.sum()),
                    token_count=len(raw), grid_hw=list(map(int, grid)), native_hw=list(rgb.shape[:2]),
                    image_score=image_score, saved_raw_error=raw_error, saved_grid_error=grid_error,
                    saved_score_error=score_error, mask_exact=True,
                    faiss_cached_matching_seconds=faiss_seconds, faiss_torch_max_error=faiss_error)
                # Fresh outputs permit an independent CPU parity check;
                # serialization is outside both timed pipeline totals.
                array_file = f"profile_arrays/{count:02d}.npz"
                with (run / array_file).open("xb") as stream:
                    np.savez_compressed(stream, grid_scores=values.reshape(grid), keep=keep,
                        image_score=np.array(image_score), grid_hw=np.array(grid),
                        native_hw=np.array(rgb.shape[:2]))
                record.update(array_file=array_file, array_sha256=sha(run / array_file))
                records.append(record); append(outputs[2], record)
                del feature, image, query, distances_gpu
            del bank
            torch.cuda.empty_cache()
            print(json.dumps(dict(stage="official_profile", class_name=cls, forwards=count)), flush=True)
        guard()
        if count != 26 or len(records) != 26:
            raise ValueError("unexpected final profile call count")
        elapsed = time.monotonic() - start
        resources.append(dict(stage="after_profile", **snapshot()))
        for path, expected in sources.items():
            if sha(path) != expected:
                raise ValueError(f"input changed during profiling: {path}")
        result = dict(status="COMPLETE", scope="official representation; fixed seed0 development timing only",
            protocol_sha256=sha(protocol_path), profiler_sha256=sha(__file__), input_sha256=sources,
            runtime=runtime, shared=True, resource_snapshots=resources, bank_metadata=bank_metadata,
            records=records, summary=summarize(records), encoder_forwards=count, forward_cap=cap,
            elapsed_profile_seconds=elapsed, time_cap_seconds=seconds, excluded_from_time_cap="input verification, model/index loading, final resource/hash audit",
            measured_images=8, measured_repeats=3, warmup_forwards=2, gt_masks_decoded=0,
            timing_contract=dict(classification_components=list(CLASSIFICATION_COMPONENTS),
                full_heatmap_addition="native_heatmap", synchronization="CUDA synchronize before and after every component",
                sums="Component sums exclude Python gaps; observed totals include instrumentation overhead.",
                classification="Image anomaly score only; no threshold or early stopping decision fitted.",
                excludes=["model load", "bank/index construction", "file hashing", "parity checks", "record writes", "resource snapshots", "warmup"],
                cached_faiss="CPU IndexFlatL2 search only, same fresh normalized features; excluded from both Torch pipeline totals; no additional encoder.",
                comparison="A new contemporaneous breakdown, not directly paired with the historical 170 ms run."),
            forward_ledger_sha256=sha(outputs[1]), records_sha256=sha(outputs[2]))
        save(outputs[0], result)
        return result
    except Exception as error:
        save(outputs[3], dict(status="FAILED_PRESERVED", error=repr(error), traceback=traceback.format_exc(),
            reserved_forwards=count, completed_records=len(records), gt_masks_decoded=0,
            elapsed_profile_seconds=None if start is None else time.monotonic() - start,
            policy="No automatic retry or overwrite; retain profile ledger and completed records."))
        raise


def selftest():
    import torch
    torch.set_num_threads(2)
    checks = 0
    cohort = {"samples": [dict(class_name=c, role="query", label=y, image=f"{c}/{y}/{i}")
                           for c in CLASSES for y in (0, 1) for i in (3, 1, 2)]}
    selected = select_queries(cohort)
    assert all([r["image"].split("/")[-1] for r in rows] == ["1", "2", "1", "2"] for rows in selected.values()); checks += 1
    assert top1(np.arange(299)) == 297.5 and top1(np.array([0., 0., 2.])) == 2.; checks += 1
    rng = np.random.default_rng(20261103)
    q, b = rng.normal(size=(7, 9)).astype(np.float32), rng.normal(size=(13, 9)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True); b /= np.linalg.norm(b, axis=1, keepdims=True)
    expected = np.min(np.sum((q.astype(np.float64)[:, None] - b.astype(np.float64)[None])**2, axis=-1), axis=1) / 2
    actual = exhaustive_torch(torch.from_numpy(q), torch.from_numpy(b), torch, 3, 4).numpy()
    assert np.max(abs(actual - expected)) < 2e-7; checks += 1
    records = []
    for c in CLASSES:
        for warmup in (True, False, False):
            times = {k: 1. for k in CLASSIFICATION_COMPONENTS}
            times.update(native_heatmap=2., classification_component_sum=12., full_heatmap_component_sum=14.,
                         classification_observed=13., full_heatmap_observed=15.)
            records.append(dict(class_name=c, image=c, warmup=warmup, seconds=times,
                                peak_gpu_bytes=100, faiss_cached_matching_seconds=None))
    summary = summarize(records)
    assert summary["all"]["measured_records"] == 4 and summary["all"]["timing"]["native_heatmap"]["mean_ms"] == 2000.; checks += 1
    return dict(status="PASS", checks=checks, encoder_forwards=0, real_images=0, device="cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        print(json.dumps(selftest(), sort_keys=True)); return
    if args.protocol is None or args.run is None:
        parser.error("--protocol and --run are required")
    result = profile(args.protocol, args.run)
    print(json.dumps(dict(status=result["status"], encoder_forwards=result["encoder_forwards"],
                          profile=str(args.run / "profile.json")), sort_keys=True))


if __name__ == "__main__":
    main()
