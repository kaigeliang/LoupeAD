#!/usr/bin/env python3
"""Fixed-input numerical diagnosis of normal-context attention permutations.

This is a reusable tracer and a bounded, separately frozen diagnostic runner.
It never runs nearest-neighbor matching, decodes masks, fits a detector, or
changes the historical experiment. Production usage::

    python diagnose_normal_context.py --protocol protocol.json --output NEW_DIR

``--selftest`` uses a tiny synthetic CPU model only. The production matrix has
ten transformer passes plus one separately recorded token-preparation call.
Full-double traces begin with the SAME prepared FP32 tokens and saved FP32
K/V promoted to double; preprocessing is deliberately not recomputed in FP64.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

# Importing the pinned encoder/loader must not add bytecode to the failed run.
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch.nn import functional as F


PASS_MATRIX = [
    "frozen_fp32_original", "frozen_fp32_permuted",
    "frozen_fp32_original_repeat", "frozen_fp32_permuted_repeat",
    "trace_fp32_original", "trace_fp32_permuted",
    "trace_attention_fp64_original", "trace_attention_fp64_permuted",
    "trace_blocks_fp64_original", "trace_blocks_fp64_permuted",
]
STAGES = ("input", "norm1", "q", "attention_compute", "attention", "projected",
          "scaled_attention", "after_attention", "norm2", "mlp",
          "scaled_mlp", "output")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_sha(tensor):
    raw = tensor.detach().cpu().contiguous()
    return hashlib.sha256(raw.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def state_hashes(model):
    return {name: tensor_sha(value) for name, value in model.state_dict().items()}


def tensor_difference(reference, comparison, *, normalized=False):
    """Compute error in CPU FP64; relative denominators use reference norms.

    ``relative_l2`` and ``relative_linf`` are undefined (None) for a zero
    denominator and nonzero error. Unit-vector comparisons, when requested,
    normalize both raw vectors in FP64 along their last dimension.
    """
    a = reference.detach().cpu().double().numpy()
    b = comparison.detach().cpu().double().numpy()
    if a.shape != b.shape or not a.size or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("difference requires same-shape finite nonempty tensors")
    delta = b - a
    absolute = np.abs(delta)
    flat_index = int(absolute.argmax())
    index = tuple(int(x) for x in np.unravel_index(flat_index, a.shape))
    largest = float(absolute[index])
    numerator = float(np.linalg.norm(delta.ravel()))
    denominator = float(np.linalg.norm(a.ravel()))
    ref_max = float(np.abs(a).max())

    def ratio(n, d):
        return n / d if d else (0.0 if n == 0 else None)

    result = dict(shape=list(a.shape), exact_equal=bool(np.array_equal(a, b)),
                  max_abs=largest, mean_abs=float(absolute.mean()),
                  rms=float(np.sqrt(np.mean(delta * delta))), l2=numerator,
                  relative_l2=ratio(numerator, denominator),
                  relative_linf=ratio(largest, ref_max), reference_l2=denominator,
                  reference_max_abs=ref_max, argmax=list(index),
                  reference_at_argmax=float(a[index]), comparison_at_argmax=float(b[index]))
    if normalized:
        na, nb = np.linalg.norm(a, axis=-1, keepdims=True), np.linalg.norm(b, axis=-1, keepdims=True)
        if np.any(na == 0) or np.any(nb == 0):
            raise ValueError("cannot unit-normalize a zero raw feature")
        unit_difference = b / nb - a / na
        distances = np.linalg.norm(unit_difference, axis=-1)
        angles = 2 * np.arcsin(np.clip(distances * .5, 0, 1))
        result["unit_normalized_fp64"] = dict(
            max_abs=float(np.abs(unit_difference).max()),
            mean_abs=float(np.abs(unit_difference).mean()),
            max_token_l2=float(distances.max()), mean_token_l2=float(distances.mean()),
            max_angle_radians=float(angles.max()), mean_angle_radians=float(angles.mean()),
            global_l2=float(np.linalg.norm(unit_difference.ravel())))
    return result


@torch.inference_mode()
def trace_from_tokens(model, tokens, context, *, query_chunk_size=256,
                      attention_dtype=None, sink=None, guard=None):
    """Trace fixed-normal-K/V blocks without preparing or changing tokens.

    ``sink(layer, stage_dict)`` receives detached-compatible tensors after each
    block. A sink that retains values must copy them. ``attention_dtype`` only
    promotes Q/K/V for SDPA; the result is cast back BEFORE output projection.
    Residual, MLP, normalization, and Q projection retain the model's dtype.
    The caller supplies the same SDPA backend context as the frozen encoder.
    """
    if tokens.ndim != 3 or query_chunk_size < 1:
        raise ValueError("expected [batch,patches,width] tokens and positive chunk")
    if len(model.blocks) != len(context.keys) or len(context.keys) != len(context.values):
        raise ValueError("context depth mismatch")
    if any(module.training for module in model.modules()) or any(p.requires_grad for p in model.parameters()):
        raise ValueError("tracing requires a frozen eval model")
    if attention_dtype not in (None, torch.float64):
        raise ValueError("only unchanged or FP64 attention is in scope")
    parameter = next(model.parameters())
    if parameter.dtype != tokens.dtype or parameter.device != tokens.device:
        raise ValueError("model/tokens dtype or device mismatch")
    x = tokens.clone()
    for layer, block in enumerate(model.blocks):
        if guard:
            guard()
        stages = {"input": x}
        normed = block.norm1(x)
        batch, count, width = normed.shape
        qkv = block.attn.qkv(normed).reshape(batch, count, 3, block.attn.num_heads,
                                           width // block.attn.num_heads)
        q, _, _ = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        key, value = context.keys[layer], context.values[layer]
        if key.dtype != tokens.dtype or value.dtype != tokens.dtype or key.device != tokens.device or value.device != tokens.device:
            raise ValueError("cached context must match base transformer dtype/device")
        aq = q if attention_dtype is None else q.to(attention_dtype)
        ak = key if attention_dtype is None else key.to(attention_dtype)
        av = value if attention_dtype is None else value.to(attention_dtype)
        attention_compute = torch.cat([
            F.scaled_dot_product_attention(aq[:, :, start:start + query_chunk_size], ak, av,
                                           dropout_p=0.0, is_causal=False)
            for start in range(0, count, query_chunk_size)
        ], dim=2)
        attention = attention_compute.to(q.dtype)
        merged = attention.transpose(1, 2).contiguous().reshape(batch, count, width)
        projected = block.attn.proj_drop(block.attn.proj(merged))
        scaled_attention = block.ls1(projected)
        after_attention = x + scaled_attention
        norm2 = block.norm2(after_attention)
        mlp = block.mlp(norm2)
        scaled_mlp = block.ls2(mlp)
        x = after_attention + scaled_mlp
        stages.update(norm1=normed, q=q, attention_compute=attention_compute,
                      attention=attention, projected=projected,
                      scaled_attention=scaled_attention, after_attention=after_attention,
                      norm2=norm2, mlp=mlp, scaled_mlp=scaled_mlp, output=x)
        if sink:
            sink(layer, stages)
    result = model.norm(x).contiguous()
    return result


def promote_context(context, dtype):
    """Promote already saved tensors, without recapturing normal references."""
    return replace(context, keys=tuple(k.to(dtype) for k in context.keys),
                   values=tuple(v.to(dtype) for v in context.values),
                   standard_reference_features=tuple(x.to(dtype) for x in context.standard_reference_features))


class ArtifactWriter:
    def __init__(self, root):
        self.root = Path(root)
        self.rows = []

    def tensors(self, relative, values):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        cpu = {name: tensor.detach().cpu().contiguous().clone() for name, tensor in values.items()}
        with path.open("xb") as stream:
            torch.save(cpu, stream)
        row = dict(file=relative, sha256=sha(path), bytes=path.stat().st_size,
                   tensors={name: dict(shape=list(t.shape), dtype=str(t.dtype), sha256=tensor_sha(t))
                            for name, t in cpu.items()})
        self.rows.append(row)
        with (self.root / "artifacts.jsonl").open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return row

    def load(self, relative):
        expected = next(row["sha256"] for row in self.rows if row["file"] == relative)
        if sha(self.root / relative) != expected:
            raise ValueError("artifact changed after writing")
        return torch.load(self.root / relative, map_location="cpu", weights_only=True)


def compare_traces(writer, left, right, depth):
    rows = []
    previous = None
    for layer in range(depth):
        a = writer.load(f"traces/{left}/layer_{layer:02d}.pt")
        b = writer.load(f"traces/{right}/layer_{layer:02d}.pt")
        for stage in STAGES:
            metrics = tensor_difference(a[stage], b[stage])
            metrics.update(layer=layer, stage=stage)
            if previous is not None:
                metrics["max_abs_ratio_to_previous_stage"] = (metrics["max_abs"] / previous
                                                               if previous else None)
                metrics["introduced_after_exact_previous_stage"] = bool(previous == 0 and metrics["max_abs"] > 0)
            previous = metrics["max_abs"]
            rows.append(metrics)
    first = next(({"layer": x["layer"], "stage": x["stage"], "max_abs": x["max_abs"]}
                  for x in rows if not x["exact_equal"]), None)
    block_output = [{"layer": row["layer"], "max_abs": row["max_abs"],
                     "relative_l2": row["relative_l2"]} for row in rows if row["stage"] == "output"]
    return dict(reference=left, comparison=right, first_nonzero=first,
                block_output_errors=block_output, stages=rows,
                amplification_scope="Descriptive max-error ratios across stages; different stages can have different shapes/scales and argmax locations. Not a causal decomposition.")


def verify_inputs(protocol_path, output):
    p = read(protocol_path)
    if p["status"] != "FROZEN" or p["schema"] != "normal-context-numerical-diagnosis-v1":
        raise ValueError("diagnostic protocol is not frozen")
    if sha(__file__) != p["script_sha256"]:
        raise ValueError("diagnostic source hash mismatch")
    if Path(output).resolve() != Path(p["output_root"]).resolve() or Path(output).exists():
        raise ValueError("output must be the frozen, nonexistent new directory")
    expected = (p["expected_full_passes"], p["expected_prepare_calls"], p["expected_equivalent_passes"])
    if expected != (10, 1, 11) or p["forward_cap"] > 12 or p["forward_cap"] < 11:
        raise ValueError("unapproved pass budget")
    if p["pass_matrix"] != PASS_MATRIX:
        raise ValueError("pass matrix mismatch")
    if p["gpu_seconds"] > 300 or p["gpu_bytes"] > 20 * 1024**3:
        raise ValueError("unapproved time/memory budget")
    failed = Path(p["failed_run"])
    required = {"protocol.json", "cohort.json", "context_manifest.json", "context_seal.json",
                "failure.json", "forward_ledger.jsonl"}
    if not required.issubset(p["failed_run_hashes"]):
        raise ValueError("incomplete failed-run provenance")
    sources = {str(Path(protocol_path).resolve()): sha(protocol_path), str(Path(__file__).resolve()): sha(__file__)}
    for name, expected_sha in p["failed_run_hashes"].items():
        path = failed / name
        if sha(path) != expected_sha:
            raise ValueError(f"failed-run input hash mismatch: {name}")
        sources[str(path)] = expected_sha
    old = read(failed / "protocol.json")
    historical_ledger = [json.loads(line) for line in (failed / "forward_ledger.jsonl").read_text().splitlines()]
    if [row["number"] for row in historical_ledger] != list(range(1, len(historical_ledger) + 1)):
        raise ValueError("historical forward ledger is not contiguous")
    if historical_ledger[-1]["reason"] != "joint_permutation|capsules|1":
        raise ValueError("historical ledger does not end at the selected failed pass")
    prior = len(historical_ledger) + old["prior_failed_forwards"]
    if prior != p["prior_experiment_forward_reservations"] or p["original_total_cap"] != old["overall_forward_cap"]:
        raise ValueError("historical budget provenance mismatch")
    if prior + p["expected_equivalent_passes"] > p["original_total_cap"]:
        raise ValueError("cumulative conservative budget exceeded")
    if p["raw_feature_tolerance"] != old["raw_feature_tolerance"] or p["raw_feature_tolerance"] != 2e-4:
        raise ValueError("historical tolerance changed")
    if p["joint_permutation_seed"] != old["joint_permutation_seed"] or p["query_chunk_size"] != 256:
        raise ValueError("joint seed or original query chunk changed")
    if p["class_name"] != "capsules" or p["seed"] != 1:
        raise ValueError("only the failed context group is authorized")
    if "JOINT_PERMUTATION" not in read(failed / "failure.json")["error"]:
        raise ValueError("unexpected historical failure")
    seal = read(failed / "context_seal.json")
    if seal["context_manifest_sha256"] != sha(failed / "context_manifest.json") or seal["protocol_sha256"] != sha(failed / "protocol.json"):
        raise ValueError("failed context seal mismatch")
    cohort = read(failed / "cohort.json")
    chosen = min((r for r in cohort["samples"] if r["class_name"] == p["class_name"] and
                  r["role"] == "query" and r["label"] == 0), key=lambda row: row["image"])
    if p["image_id"] != chosen["image"] or p["image_sha256"] != cohort["identities"][p["image_id"]]["sha256"]:
        raise ValueError("fixed historical normal image mismatch")
    image_path = Path(old["data_root"]) / p["image_id"]
    if sha(image_path) != p["image_sha256"]:
        raise ValueError("normal image changed")
    sources[str(image_path)] = p["image_sha256"]
    items = [x for x in read(failed / "context_manifest.json") if
             x["class_name"] == p["class_name"] and x["seed"] == p["seed"]]
    if len(items) != 1:
        raise ValueError("failed context is not unique")
    item = items[0]
    if item["reference_ids"] != cohort["references"][p["class_name"]][str(p["seed"])] or item["angles"] != [0] * 4:
        raise ValueError("reference context membership changed")
    context_path = failed / item["file"]
    if sha(context_path) != item["sha256"]:
        raise ValueError("saved context changed")
    sources[str(context_path)] = item["sha256"]
    encoder_path = failed / "source/normal_context_encoder.py"
    if sha(encoder_path) != p["encoder_sha256"] or p["encoder_sha256"] != old["code_sha256"]["normal_context_encoder.py"]:
        raise ValueError("frozen encoder changed")
    sources[str(encoder_path)] = p["encoder_sha256"]
    asset = Path(old["asset_root"])
    for name, expected_sha in old["asset_sha256"].items():
        if sha(asset / name) != expected_sha:
            raise ValueError(f"frozen model asset changed: {name}")
        sources[str(asset / name)] = expected_sha
    historical = failed / p["historical_feature"]["file"]
    expected_name = "features/" + hashlib.sha256(
        f"normal_context|{p['image_id']}|{p['seed']}|None".encode()).hexdigest()[:24] + ".npz"
    if p["historical_feature"]["file"] != expected_name or sha(historical) != p["historical_feature"]["sha256"]:
        raise ValueError("historical canonical feature identity/hash mismatch")
    sources[str(historical)] = p["historical_feature"]["sha256"]
    return p, old, item, sources


def run_diagnostic(protocol_path, output):
    p, old, item, sources = verify_inputs(protocol_path, output)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    with (root / "protocol.json").open("xb") as stream:
        stream.write(Path(protocol_path).read_bytes())
    save_json(root / "input_verification.json", dict(status="PASS", sources=sources,
              gt_masks_decoded=0, selected_image=p["image_id"], selected_context=item["file"]))
    writer = ArtifactWriter(root)
    started = time.monotonic()
    ledger = []
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        import cv2
        os.environ["XFORMERS_DISABLED"] = "1"
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[key] = "2"
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device(p["device"])
        if device.type != "cuda":
            raise ValueError("production device must match the GPU diagnostic protocol")
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

        def guard():
            if time.monotonic() - started > p["gpu_seconds"]:
                raise RuntimeError("diagnostic wall-time budget exceeded")
            if torch.cuda.max_memory_allocated(device) > p["gpu_bytes"]:
                raise RuntimeError("diagnostic GPU-memory budget exceeded")

        def reserve(label, kind="full"):
            guard()
            if len(ledger) + 1 > p["forward_cap"]:
                raise RuntimeError("diagnostic forward budget exceeded")
            row = dict(number=len(ledger) + 1, label=label, kind=kind,
                       conservative_equivalents=1, elapsed_seconds=time.monotonic() - started)
            ledger.append(row)
            with (root / "forward_ledger.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                os.fsync(stream.fileno())

        encoder_path = Path(p["failed_run"]) / "source/normal_context_encoder.py"
        spec = importlib.util.spec_from_file_location("frozen_normal_context_diagnostic", encoder_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        asset = Path(old["asset_root"])
        sys.path.insert(0, str(asset / "scripts/p1"))
        from run_rotref_minimal import load_frozen_model
        wrapper = load_frozen_model(str(device), dict(smaller_edge=448))
        model = wrapper.model.eval().requires_grad_(False)
        encoder = module.FixedNormalContextEncoder(model, query_chunk_size=p["query_chunk_size"],
                                                   shuffle_seed=old["shuffle_seed"])
        original_state = state_hashes(model)
        state = torch.load(Path(p["failed_run"]) / item["file"], map_location="cpu", weights_only=True)
        context = module.ContextCache.from_state(state, device=device)
        if context.metadata() != item["metadata"]:
            raise ValueError("context tensor metadata mismatch")
        permuted = context.jointly_permuted(seed=p["joint_permutation_seed"])
        rgb = cv2.cvtColor(cv2.imread(str(Path(old["data_root"]) / p["image_id"])), cv2.COLOR_BGR2RGB)
        prepared, grid = wrapper.prepare_image(rgb)
        image = prepared.unsqueeze(0).to(device)
        if image.dtype != torch.float32:
            raise ValueError("historical prepared image must remain FP32")
        reserve("prepare_fp32_tokens", "prepare")
        with torch.inference_mode():
            tokens = encoder._prepare(image)[:, 1:].contiguous()
        writer.tensors("prepared.pt", {"image_fp32": image, "patch_tokens_fp32": tokens})

        def input_state():
            return dict(image_file_sha256=sha(Path(old["data_root"]) / p["image_id"]),
                        prepared_image_sha256=tensor_sha(image),
                        prepared_tokens_sha256=tensor_sha(tokens),
                        original_context=context.metadata(), permuted_context=permuted.metadata())

        inputs_before = input_state()
        runtime = dict(torch=str(torch.__version__), numpy=np.__version__, cuda=torch.version.cuda,
                       cudnn=torch.backends.cudnn.version(), device=str(device), device_name=torch.cuda.get_device_name(device),
                       tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
                       math_sdpa_only=True, deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                       source_default_sdpa_flags=dict(flash=torch.backends.cuda.flash_sdp_enabled(),
                           memory_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                           math=torch.backends.cuda.math_sdp_enabled(),
                           cudnn=getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: None)()),
                       grid_hw=list(grid), original_state_sha256=original_state,
                       preparation="One explicit FP32 patch+position token preparation; frozen encode also performs its unchanged internal preparation on each full pass.")
        save_json(root / "runtime.json", runtime)
        outputs = {}
        timings = {}

        def execute(label, operation):
            reserve(label)
            torch.cuda.synchronize(device)
            begin = time.monotonic()
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                result = operation()
            torch.cuda.synchronize(device)
            timings[label] = time.monotonic() - begin
            # Persist before parity/repeat/tolerance gates; failed evidence survives.
            writer.tensors(f"outputs/{label}.pt", {"raw": result})
            outputs[label] = result.detach().cpu().clone()
            guard()

        for label, ctx in zip(PASS_MATRIX[:4], (context, permuted, context, permuted)):
            execute(label, lambda ctx=ctx: encoder.encode(image, context=ctx))

        def traced(label, trace_model, initial, ctx, attention_dtype=None):
            def sink(layer, stages):
                writer.tensors(f"traces/{label}/layer_{layer:02d}.pt", stages)
            execute(label, lambda: trace_from_tokens(trace_model, initial, ctx,
                    query_chunk_size=p["query_chunk_size"], attention_dtype=attention_dtype,
                    sink=sink, guard=guard))

        traced(PASS_MATRIX[4], model, tokens, context)
        traced(PASS_MATRIX[5], model, tokens, permuted)
        traced(PASS_MATRIX[6], model, tokens, context, torch.float64)
        traced(PASS_MATRIX[7], model, tokens, permuted, torch.float64)
        double_model = copy.deepcopy(model).double().eval().requires_grad_(False)
        double_context, double_permuted = promote_context(context, torch.float64), promote_context(permuted, torch.float64)
        double_tokens = tokens.double()
        writer.tensors("promoted_tokens.pt", {"patch_tokens_fp64": double_tokens})
        if not torch.equal(double_tokens, tokens.double()):
            raise ValueError("controlled initial tokens changed")
        traced(PASS_MATRIX[8], double_model, double_tokens, double_context)
        traced(PASS_MATRIX[9], double_model, double_tokens, double_permuted)
        final_state = state_hashes(model)
        inputs_after = input_state()
        save_json(root / "state_verification.json", dict(original_state_unchanged=original_state == final_state,
                  final_state_sha256=final_state, inputs_before=inputs_before, inputs_after=inputs_after,
                  original_inputs_unchanged=inputs_before == inputs_after,
                  double_source="deepcopy of original frozen FP32 model, then double"))
        del double_model, double_context, double_permuted
        torch.cuda.synchronize(device)
        compute_seconds = time.monotonic() - started
        guard()
        pairs = {
            "frozen_repeat_original": (PASS_MATRIX[0], PASS_MATRIX[2]),
            "frozen_repeat_permuted": (PASS_MATRIX[1], PASS_MATRIX[3]),
            "fp32_trace_parity_original": (PASS_MATRIX[0], PASS_MATRIX[4]),
            "fp32_trace_parity_permuted": (PASS_MATRIX[1], PASS_MATRIX[5]),
            "frozen_joint_order_gap": (PASS_MATRIX[0], PASS_MATRIX[1]),
            "traced_fp32_joint_order_gap": (PASS_MATRIX[4], PASS_MATRIX[5]),
            "attention_fp64_joint_order_gap": (PASS_MATRIX[6], PASS_MATRIX[7]),
            "blocks_fp64_joint_order_gap": (PASS_MATRIX[8], PASS_MATRIX[9]),
            "attention_precision_effect_original": (PASS_MATRIX[4], PASS_MATRIX[6]),
            "attention_precision_effect_permuted": (PASS_MATRIX[5], PASS_MATRIX[7]),
            "blocks_precision_effect_original": (PASS_MATRIX[4], PASS_MATRIX[8]),
            "blocks_precision_effect_permuted": (PASS_MATRIX[5], PASS_MATRIX[9]),
        }
        comparisons = {name: dict(reference=a, comparison=b,
                       **tensor_difference(outputs[a], outputs[b], normalized=True)) for name, (a, b) in pairs.items()}
        with np.load(Path(p["failed_run"]) / p["historical_feature"]["file"], allow_pickle=False) as z:
            historical = torch.from_numpy(z["raw"].copy()).unsqueeze(0)
        comparisons["historical_canonical_replay"] = tensor_difference(historical, outputs[PASS_MATRIX[0]], normalized=True)
        trace_comparisons = {}
        for name, left, right in [
            ("fp32_order", PASS_MATRIX[4], PASS_MATRIX[5]),
            ("attention_fp64_order", PASS_MATRIX[6], PASS_MATRIX[7]),
            ("blocks_fp64_order", PASS_MATRIX[8], PASS_MATRIX[9]),
        ]:
            guard()
            report = compare_traces(writer, left, right, len(model.blocks))
            save_json(root / f"layers_{name}.json", report)
            trace_comparisons[name] = dict(file=f"layers_{name}.json", sha256=sha(root / f"layers_{name}.json"),
                                          first_nonzero=report["first_nonzero"], block_output_errors=report["block_output_errors"])
        exact_checks = {name: comparisons[name]["exact_equal"] for name in (
            "frozen_repeat_original", "frozen_repeat_permuted", "fp32_trace_parity_original", "fp32_trace_parity_permuted")}
        exact_checks["original_model_unchanged"] = original_state == final_state
        exact_checks["original_image_tokens_and_both_contexts_unchanged"] = inputs_before == inputs_after
        full = sum(x["kind"] == "full" for x in ledger)
        prep = sum(x["kind"] == "prepare" for x in ledger)
        exact_checks["fixed_budget_counts"] = (full, prep, len(ledger)) == (10, 1, 11)
        eligible = all(exact_checks.values())
        gap = comparisons["frozen_joint_order_gap"]["max_abs"]
        summary = dict(schema="normal-context-numerical-diagnosis-result-v1",
            status="COMPLETE_EXACT_CONTROLS_PASS" if eligible else "COMPLETE_ATTRIBUTION_BLOCKED",
            protocol_sha256=sha(root / "protocol.json"), script_sha256=sha(__file__),
            encoder_sha256=p["encoder_sha256"], input_verification_sha256=sha(root / "input_verification.json"),
            exact_checks=exact_checks, causal_attribution_eligible=eligible,
            comparisons=comparisons, layer_comparisons=trace_comparisons,
            historical_gate=dict(tolerance_unchanged=p["raw_feature_tolerance"],
                new_joint_gap_exceeds_old_gate=gap > p["raw_feature_tolerance"],
                historical_failure_max_abs=0.00021409988403320312,
                historical_failed_joint_tensor_saved=False,
                interpretation="New diagnostic replay, not recovery of the missing historical failed joint tensor."),
            budget=dict(full_passes=full, explicit_preparation_calls=prep, conservative_equivalents=len(ledger),
                        cap=p["forward_cap"], compute_seconds=compute_seconds, total_seconds=time.monotonic()-started,
                        peak_gpu_bytes=torch.cuda.max_memory_allocated(device), pass_seconds=timings,
                        prior_experiment_full_reservations=p["prior_experiment_forward_reservations"],
                        cumulative_full_reservations=p["prior_experiment_forward_reservations"]+full,
                        cumulative_conservative_reservations=p["prior_experiment_forward_reservations"]+len(ledger)),
            gt_masks_decoded=0, detection_metrics_computed=0, nearest_neighbor_calls=0, reference_recaptures=0,
            limitations=["Controlled full FP64 starts after FP32 patch embedding/position interpolation; it is not full-pipeline FP64.",
                "Attention-only FP64 changes only SDPA arithmetic, casting its result back before projection; Q projection and all residual/MLP/norm operations remain FP32.",
                "Exact trace parity and repeats are required before attributing differences to controlled precision interventions.",
                "Observed precision sensitivity is specific to this fixed input/context/backend; no detection or robustness benefit is evaluated.",
                "Artifact writing and tracing alter timing; these durations are diagnostic costs, not efficiency benchmarks."],
            artifacts_jsonl_sha256=sha(root / "artifacts.jsonl"), forward_ledger_sha256=sha(root / "forward_ledger.jsonl"))
        guard()
        save_json(root / "diagnostic_summary.json", summary)
        save_json(root / "receipt.json", dict(status=summary["status"],
                  summary_sha256=sha(root / "diagnostic_summary.json"), protocol_sha256=sha(root / "protocol.json"),
                  full_passes=full, conservative_equivalents=len(ledger), gt_masks_decoded=0))
        return summary
    except Exception as error:
        save_json(root / "failure.json", dict(status="FAILED_PRESERVED", error=repr(error),
                  traceback=traceback.format_exc(), elapsed_seconds=time.monotonic()-started,
                  reserved_equivalents=len(ledger), gt_masks_decoded=0,
                  policy="Keep all partial artifacts; no automatic restart, overwrite, or tolerance relaxation."))
        raise


def selftest():
    """Synthetic CPU regression checks, no real images or pretrained weights."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from normal_context_encoder import FixedNormalContextEncoder
    from test_normal_context_encoder import ToyDino
    torch.set_num_threads(2)
    torch.manual_seed(20261104)
    model = ToyDino().float().eval().requires_grad_(False)
    encoder = FixedNormalContextEncoder(model, query_chunk_size=3)
    references = [torch.randn(1, 3, 6, 8), torch.randn(1, 3, 8, 8)]
    query = torch.randn(1, 3, 6, 8)
    checks = []

    def check(condition, name):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        context = encoder.capture_context(references, reference_ids=["a", "b"])
        joint = context.jointly_permuted(seed=20261104)
        tokens = encoder._prepare(query)[:, 1:].contiguous()
        frozen = [encoder.encode(query, context=c) for c in (context, joint)]
        before = state_hashes(model)
        captured = []
        for i, ctx in enumerate((context, joint)):
            stages = []
            trace = trace_from_tokens(model, tokens, ctx, query_chunk_size=3,
                    sink=lambda layer, values: stages.append({k: v.clone() for k, v in values.items()}))
            check(torch.equal(trace, frozen[i]), f"exact_unmodified_parity_{i}")
            check(len(stages) == 3 and all(tuple(s) == STAGES for s in stages), f"all_block_stages_{i}")
            captured.append(trace)
        mixed = [trace_from_tokens(model, tokens, c, query_chunk_size=3, attention_dtype=torch.float64) for c in (context, joint)]
        check(all(t.dtype == torch.float32 for t in mixed), "attention_only_casts_back")
        double_model = copy.deepcopy(model).double()
        double_results = [trace_from_tokens(double_model, tokens.double(), promote_context(c, torch.float64),
                                           query_chunk_size=3) for c in (context, joint)]
        check(max((double_results[0]-double_results[1]).abs().flatten()).item() < 1e-12, "double_joint_null")
        check(state_hashes(model) == before, "original_model_unchanged")
        check(torch.equal(tokens.double().float(), tokens), "identical_initial_fp32_tokens")
        repeated = encoder.encode(query, context=context)
        check(torch.equal(repeated, frozen[0]), "repeat_exact")
        diff = tensor_difference(frozen[0], frozen[0], normalized=True)
        check(diff["exact_equal"] and diff["unit_normalized_fp64"]["global_l2"] == 0, "difference_identity")
        known = tensor_difference(torch.tensor([1., 2.]), torch.tensor([1., 2.25]))
        check(known["max_abs"] == .25 and known["argmax"] == [1] and known["relative_linf"] == .125, "known_difference")
        old_prepare = model.prepare_tokens_with_masks
        model.prepare_tokens_with_masks = lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unexpected preparation"))
        check(torch.equal(trace_from_tokens(model, tokens, context, query_chunk_size=3), frozen[0]), "trace_never_prepares")
        model.prepare_tokens_with_masks = old_prepare
        try:
            trace_from_tokens(model, tokens.double(), context)
        except ValueError:
            checks.append("reject_dtype_mismatch")
        else:
            raise AssertionError("dtype mismatch accepted")
    return dict(status="PASS", checks=len(checks), names=checks, pretrained_models=0, real_images=0,
                gt_masks_decoded=0, device="cpu", production_execution=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        print(json.dumps(selftest(), sort_keys=True))
    else:
        if args.protocol is None or args.output is None:
            parser.error("--protocol and --output are required")
        result = run_diagnostic(args.protocol, args.output)
        print(json.dumps(dict(status=result["status"], exact_checks=result["exact_checks"],
                              summary=str(args.output / "diagnostic_summary.json")), sort_keys=True))
        if not result["causal_attribution_eligible"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
