#!/usr/bin/env python3
"""Normal-context pilot: sealed five-arm evaluation using frozen BNM primitives.

No model is loaded. The independent prediction audit must pass before any GT
mask bytes are read. Only cal20 supplies demonstration thresholds; query-normal
pixel oracles and low-FPR ROC recall are explicitly diagnostic, not deployment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ARMS = ["official", "independent_mean", "self_only", "shuffled_value", "normal_context"]
CANDIDATE = "normal_context"
CONTROLS = ["official", "self_only", "shuffled_value"]
NUMERIC_FLAG_THRESHOLD = .001
LOW_FPR = .05
COMPANIONS = ["cohort.json", "feature_manifest.json", "bank_manifest.json",
              "context_manifest.json", "context_seal.json", "parity.json", "execution.json"]
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 20261102
BASE_EVALUATOR_SHA256 = "da4cc7b5a801dde851fe8c05cee378f83d03df226b03b7b55e95fd29f8c5026d"
BASE_PATH = Path(__file__).resolve().with_name("evaluate_bnm.py")


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _load_base():
    # Check the dependency before executing its module body, including in tests.
    if sha256(BASE_PATH) != BASE_EVALUATOR_SHA256:
        raise ValueError("Frozen BNM evaluator dependency changed")
    spec = importlib.util.spec_from_file_location("_normal_context_frozen_bnm_evaluator", BASE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load_base()
PIXEL_BINS, PIXEL_ALPHA = base.PIXEL_BINS, base.PIXEL_ALPHA
json_write = base.json_write
exact_metrics = base.exact_metrics
histogram_metrics = base.histogram_metrics
score_histogram = base.score_histogram
render_map = base.render_map
tail_sample = base.tail_sample
oracle_threshold = base.oracle_threshold
component_descriptors = base.component_descriptors
region_observations = base.region_observations


def load_mask(row, data_root, hw):
    if row["label"] and sha256(base._resolve(data_root, row["mask"])) != row["mask_sha256"]:
        raise ValueError("Mask changed before decoding")
    return base.load_mask(row, data_root, hw)


def read_json(path):
    return json.loads(Path(path).read_text())


def confined(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError("Path escapes its declared root: " + str(relative))
    return path


def verify_parent_bindings(run_root, protocol, seal):
    source = Path(protocol["source_run"]).resolve()
    if source == Path(run_root).resolve():
        raise ValueError("New run must differ from source run")
    expected = protocol["parent_hashes"]
    required = {"protocol.json", "cohort.json", "feature_manifest.json", "bank_manifest.json",
                "prediction_seal.json", "parity.json", "execution.json", "predictions/manifest.json"}
    if not isinstance(expected, dict) or not required.issubset(expected) or seal.get("parent_hashes") != expected:
        raise ValueError("Incomplete or inconsistent BNM parent bindings")
    for relative, value in expected.items():
        if sha256(confined(source, relative)) != value:
            raise ValueError("Parent SHA mismatch: " + relative)
    if sha256(Path(run_root) / "cohort.json") != expected["cohort.json"]:
        raise ValueError("Cohort differs from immutable BNM cohort")
    return str(source), expected


def verify_prediction_audit(run_root, protocol, protocol_hash, seal_path, companions):
    # This gate precedes mask hashing as well as decoding.
    path = run_root / "audit_predictions/receipt.json"
    audit = read_json(path)
    expected = {"status": "PASS_PREDICTIONS", "protocol_sha256": protocol_hash,
                "manifest_sha256": sha256(run_root / "predictions/manifest.json"),
                "prediction_seal_sha256": sha256(seal_path),
                "auditor_sha256": protocol["auditor_sha256"], "gt_masks_decoded": 0,
                "parent_hashes": protocol["parent_hashes"]}
    expected.update({name.removesuffix(".json") + "_sha256": value
                     for name, value in companions.items() if name != "cohort.json"})
    if any(audit.get(k) != v for k, v in expected.items()):
        raise ValueError("Independent prediction audit failed or has mismatched bindings")
    source = Path(__file__).resolve().with_name("audit_normal_context.py")
    if sha256(source) != protocol["auditor_sha256"]:
        raise ValueError("Independent auditor source SHA mismatch")
    return {"path": str(path), "sha256": sha256(path), "source_path": str(source),
            "source_sha256": protocol["auditor_sha256"], "status": audit["status"]}


def verify_inputs(run_root, protocol_path, seal_path=None):
    run_root, protocol_path = Path(run_root).resolve(), Path(protocol_path).resolve()
    protocol = read_json(protocol_path)
    fixed = {"status": "FROZEN", "evaluator_sha256": sha256(__file__),
             "base_evaluator_sha256": BASE_EVALUATOR_SHA256, "arms": ARMS,
             "primary_candidate": CANDIDATE, "primary_controls": CONTROLS,
             "classes": ["capsules", "cashew"], "seeds": [0, 1, 2], "shots": 4,
             "cal_per_class": 20, "additional_normal_fit": 0,
             "bootstrap_repeats": BOOTSTRAP_REPEATS, "bootstrap_seed": BOOTSTRAP_SEED,
             "numeric_flag_threshold": NUMERIC_FLAG_THRESHOLD}
    if any(protocol.get(k) != v for k, v in fixed.items()) or sha256(BASE_PATH) != BASE_EVALUATOR_SHA256:
        raise ValueError("Protocol differs from frozen normal-context evaluation")
    pred_root = run_root / "predictions"
    manifest_path = pred_root / "manifest.json"
    if seal_path is None:
        found = [p for p in (run_root / "prediction_seal.json", pred_root / "prediction_seal.json") if p.exists()]
        if len(found) != 1:
            raise ValueError("Expected exactly one prediction seal")
        seal_path = found[0]
    seal_path = Path(seal_path).resolve()
    seal = read_json(seal_path)
    if (seal.get("protocol_sha256") != sha256(protocol_path)
            or seal.get("manifest_sha256") != sha256(manifest_path)
            or seal.get("gt_masks_decoded") != 0):
        raise ValueError("Invalid prediction seal or GT-before-seal declaration")
    parent_root, parent_hashes = verify_parent_bindings(run_root, protocol, seal)
    companions = {}
    for name in COMPANIONS:
        actual = sha256(run_root / name)
        if seal.get(name.removesuffix(".json") + "_sha256") != actual:
            raise ValueError("Missing or incorrect sealed companion: " + name)
        companions[name] = actual
    audit = verify_prediction_audit(run_root, protocol, sha256(protocol_path), seal_path, companions)
    cohort = read_json(run_root / "cohort.json")
    if cohort.get("protocol_sha256") != parent_hashes["protocol.json"] or cohort.get("gt_masks_decoded") != 0:
        raise ValueError("Inherited cohort lineage failure")
    sources = {r["id"]: r for r in cohort["samples"]}
    if len(sources) != 168 or len(sources) != len(cohort["samples"]):
        raise ValueError("Expected exactly 168 distinct cohort sources")
    rows = read_json(manifest_path)
    if not isinstance(rows, list) or len(rows) != 504:
        raise ValueError("Expected exactly 504 source/seed predictions")
    keys, files, groups = set(), set(), {}
    for row in rows:
        key = (row["class_name"], row["seed"], row["id"])
        if (key in keys or type(row["seed"]) is not int or row["seed"] not in protocol["seeds"]
                or row["class_name"] not in protocol["classes"] or type(row["label"]) is not int
                or row["label"] not in (0, 1) or row["role"] not in ("cal", "query")):
            raise ValueError("Invalid or repeated prediction identity")
        keys.add(key)
        source = sources.get(row["id"])
        if source is None or any(row.get(k) != source.get(k) for k in
                                ("class_name", "image", "role", "label", "mask", "mask_sha256")):
            raise ValueError("Prediction differs from sealed cohort")
        file = confined(pred_root, row["file"])
        if file in files or sha256(file) != row["sha256"]:
            raise ValueError("Duplicate prediction file or SHA mismatch")
        files.add(file)
        row["_cohort_native_hw"] = source["native_hw"]
        groups.setdefault((row["class_name"], row["seed"], row["role"]), []).append(row)
    for cls in protocol["classes"]:
        cal_ids, query_ids = None, None
        for seed in protocol["seeds"]:
            current = {}
            for role in ("cal", "query"):
                group = groups.get((cls, seed, role), [])
                if [sum(r["label"] == lab for r in group) for lab in (0, 1)] != ([20, 0] if role == "cal" else [32, 32]):
                    raise ValueError("Incorrect class/seed/role counts")
                current[role] = {r["id"] for r in group}
                if len({r["image"] for r in group}) != len(group):
                    raise ValueError("Duplicate image path within group")
            if current["cal"] & current["query"]:
                raise ValueError("Calibration/query source overlap")
            if cal_ids is not None and (cal_ids != current["cal"] or query_ids != current["query"]):
                raise ValueError("Reference seeds do not share query/calibration identities")
            cal_ids, query_ids = current["cal"], current["query"]
            refs = cohort["references"][cls][str(seed)]
            used = {sources[i]["image"] for i in cal_ids | query_ids}
            if len(refs) != 4 or len(set(refs)) != 4 or set(refs) & used:
                raise ValueError("Reference count or role separation failure")
    # Prediction audit and all prediction SHA checks have passed before mask I/O.
    mask_hashes = {}
    for row in rows:
        if row["label"]:
            if not row.get("mask") or not row.get("mask_sha256"):
                raise ValueError("Abnormal mask identity/hash missing")
            path = base._resolve(Path(protocol["data_root"]), row["mask"])
            if str(path) not in mask_hashes:
                mask_hashes[str(path)] = sha256(path)
            if mask_hashes[str(path)] != row["mask_sha256"]:
                raise ValueError("Mask SHA mismatch before decoding")
    return protocol, rows, {"protocol_sha256": sha256(protocol_path), "seal_path": str(seal_path),
        "seal_sha256": sha256(seal_path), "manifest_sha256": sha256(manifest_path),
        "evaluator_sha256": sha256(__file__), "base_evaluator_sha256": BASE_EVALUATOR_SHA256,
        "sealed_companions_verified": companions, "parent_source_run": parent_root,
        "parent_hashes_verified": parent_hashes, "prediction_audit_verified_before_gt": audit,
        "npz_files_verified": len(rows), "mask_hashes_verified_before_gt_decode": mask_hashes,
        "primary_candidate": CANDIDATE, "primary_controls": CONTROLS}


def load_prediction(row, pred_root):
    path = confined(pred_root, row["file"])
    if sha256(path) != row["sha256"]:
        raise ValueError("Prediction changed after seal verification")
    with np.load(path, allow_pickle=False) as z:
        grids, scores = np.asarray(z["grid_scores"], dtype=float), np.asarray(z["image_scores"], dtype=float)
        native, geometry, keep = np.asarray(z["native_hw"]), np.asarray(z["grid_hw"]), np.asarray(z["keep"])
    if (native.shape != (2,) or geometry.shape != (2,) or not np.issubdtype(native.dtype, np.integer)
            or not np.issubdtype(geometry.dtype, np.integer) or min(native) <= 0 or min(geometry) <= 0):
        raise ValueError("Invalid prediction geometry")
    hw, ghw = tuple(map(int, native)), tuple(map(int, geometry))
    if hw != tuple(row["_cohort_native_hw"]) or grids.shape != (len(ARMS), *ghw) or scores.shape != (len(ARMS),):
        raise ValueError("Prediction shape differs from cohort/arm contract")
    if keep.dtype != np.bool_ or keep.shape != (int(np.prod(ghw)),) or not keep.any():
        raise ValueError("Invalid shared keep mask")
    if (not np.all(np.isfinite(grids)) or not np.all(np.isfinite(scores))
            or grids.min() < 0 or grids.max() > 2 or scores.min() < 0 or scores.max() > 2
            or np.any(grids.reshape(len(ARMS), -1)[:, ~keep] != 0)):
        raise ValueError("Prediction domain, finite-value or shared-mask failure")
    return grids, scores, hw


def low_fpr_recall(labels, scores, alpha=LOW_FPR):
    """Exact grouped ROC endpoint, not a threshold selected for deployment."""
    y, s = np.asarray(labels, dtype=bool), np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != s.shape or not y.any() or y.all() or not np.isfinite(s).all():
        raise ValueError("Invalid ROC diagnostic input")
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    tp, fp = np.cumsum(yy)[ends], np.cumsum(~yy)[ends]
    valid = np.flatnonzero(fp / (~y).sum() <= alpha)
    if not len(valid):
        return {"recall": 0., "actual_fpr": 0., "fpr_limit": alpha}
    j = valid[-1]
    return {"recall": float(tp[j] / y.sum()), "actual_fpr": float(fp[j] / (~y).sum()), "fpr_limit": alpha}


def bootstrap_low_fpr(scores, positive, negative, pcounts, ncounts):
    """Recompute tied ROC endpoints for every source-count bootstrap draw."""
    _, group = np.unique(-np.asarray(scores), return_inverse=True)
    groups = int(group.max()) + 1
    pos = np.zeros((len(positive), groups))
    neg = np.zeros((len(negative), groups))
    pos[np.arange(len(positive)), group[positive]] = 1
    neg[np.arange(len(negative)), group[negative]] = 1
    tp = np.cumsum(pcounts @ pos, axis=1)
    fp = np.cumsum(ncounts @ neg, axis=1)
    return np.max(np.where(fp <= LOW_FPR * len(negative), tp, 0), axis=1) / len(positive)


def image_bootstrap(per_image, classes, seeds):
    """Exact AUROC pair wins; class/label source bootstrap pairs all seeds/arms."""
    lookup = {(r["class_name"], r["seed"], r["id"], r["arm"]): r for r in per_image}
    if len(lookup) != len(per_image):
        raise ValueError("Duplicate bootstrap source/seed/arm record")
    by_class = {}
    for cls in classes:
        sources = sorted({r["id"] for r in per_image if r["class_name"] == cls})
        labels = np.array([lookup[cls, seeds[0], source, ARMS[0]]["label"] for source in sources])
        for seed in seeds:
            for arm in ARMS:
                if any(lookup[cls, seed, source, arm]["label"] != lab for source, lab in zip(sources, labels)):
                    raise ValueError("Unpaired bootstrap labels")
        scores = np.array([[[lookup[cls, seed, source, arm]["image_score"] for source in sources]
                            for arm in ARMS] for seed in seeds])
        alarms = np.array([[[lookup[cls, seed, source, arm]["image_alarm"] for source in sources]
                            for arm in ARMS] for seed in seeds], dtype=float)
        positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
        if not len(positive) or not len(negative) or not np.all(np.isfinite(scores)):
            raise ValueError("Invalid bootstrap scores/labels")
        difference = scores[..., positive, None] - scores[..., None, negative]
        wins = (difference > 0).astype(float) + .5 * (difference == 0)
        by_class[cls] = positive, negative, wins, alarms[..., positive], alarms[..., negative], scores, labels
    point = np.mean([entry[2].mean(axis=(-2, -1)) for entry in by_class.values()], axis=0).mean(axis=0)
    fpr_point = np.mean([entry[4].mean(axis=(0, 2)) for entry in by_class.values()], axis=0)
    fnr_point = np.mean([(1 - entry[3]).mean(axis=(0, 2)) for entry in by_class.values()], axis=0)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.zeros((BOOTSTRAP_REPEATS, len(ARMS)))
    fpr_draws, fnr_draws, low_fpr_draws = np.zeros_like(draws), np.zeros_like(draws), np.zeros_like(draws)
    low_fpr_point = np.mean([[[low_fpr_recall(entry[6], ss)["recall"] for ss in seed_scores]
                              for seed_scores in entry[5]] for entry in by_class.values()], axis=(0, 1))
    for cls in classes:
        positive, negative, wins, positive_alarms, negative_alarms, scores, _ = by_class[cls]
        pcounts = np.array([np.bincount(rng.integers(len(positive), size=len(positive)), minlength=len(positive))
                           for _ in range(BOOTSTRAP_REPEATS)], dtype=float)
        ncounts = np.array([np.bincount(rng.integers(len(negative), size=len(negative)), minlength=len(negative))
                           for _ in range(BOOTSTRAP_REPEATS)], dtype=float)
        draws += np.einsum("bp,sapn,bn->ba", pcounts, wins, ncounts, optimize=True) / (
            len(positive) * len(negative) * len(seeds) * len(classes))
        fpr_draws += np.einsum("bn,san->ba", ncounts, negative_alarms, optimize=True) / (
            len(negative) * len(seeds) * len(classes))
        fnr_draws += np.einsum("bp,sap->ba", pcounts, 1 - positive_alarms, optimize=True) / (
            len(positive) * len(seeds) * len(classes))
        for seed_scores in scores:
            for index, arm_scores in enumerate(seed_scores):
                low_fpr_draws[:, index] += bootstrap_low_fpr(
                    arm_scores, positive, negative, pcounts, ncounts) / (len(seeds) * len(classes))
    contrasts, candidate_index = {}, ARMS.index(CANDIDATE)
    for arm in CONTROLS:
        index = ARMS.index(arm)
        difference = draws[:, candidate_index] - draws[:, index]
        contrasts[CANDIDATE + "_minus_" + arm] = {
            "image_auroc_delta": float(point[candidate_index] - point[index]),
            "ci95": np.quantile(difference, [.025, .975]).tolist(),
            "ci_familywise_bonferroni": np.quantile(difference, [.05 / 6, 1 - .05 / 6]).tolist(),
            "bootstrap_positive_fraction_descriptive": float(np.mean(difference > 0)),
            "image_fpr": {"delta": float(fpr_point[candidate_index] - fpr_point[index]),
                          "ci95": np.quantile(fpr_draws[:, candidate_index] - fpr_draws[:, index], [.025, .975]).tolist()},
            "image_fnr": {"delta": float(fnr_point[candidate_index] - fnr_point[index]),
                          "ci95": np.quantile(fnr_draws[:, candidate_index] - fnr_draws[:, index], [.025, .975]).tolist()},
            "image_recall_at_fpr_le_0_05": {
                "delta": float(low_fpr_point[candidate_index] - low_fpr_point[index]),
                "ci95": np.quantile(low_fpr_draws[:, candidate_index] - low_fpr_draws[:, index], [.025, .975]).tolist(),
                "ci_familywise_bonferroni": np.quantile(
                    low_fpr_draws[:, candidate_index] - low_fpr_draws[:, index], [.05 / 6, 1 - .05 / 6]).tolist()},
        }
    return {"repeats": BOOTSTRAP_REPEATS, "rng_seed": BOOTSTRAP_SEED,
            "candidate": CANDIDATE, "controls": CONTROLS,
            "unit": "source image; class/label stratified; reference seeds paired",
            "conditional_on": "fixed references, calibration, selected historical development cohort",
            "multiple_comparison_family": "three predeclared normal_context image-AUROC contrasts",
            "low_fpr_family": "separate family of the same three ROC-recall contrasts; no joint six-contrast FWER claim",
            "low_fpr_definition": "recompute unique tied ROC endpoints at FPR<=.05 within each resampled class/seed; no interpolation; diagnostic only",
            "fpr_fnr_intervals": "marginal 95%; same source bootstrap weights as AUROC; negative favors normal_context",
            "interval_method": "percentile; marginal 95% and familywise Bonferroni 98.33333333333333%",
            "familywise_interval_confidence": 1 - .05 / 3, "contrasts": contrasts}


def _mean(values):
    return float(np.mean(values)) if len(values) else None


def summarize(metrics, regions, image_rows, protocol):
    fields = ["image_auroc", "image_ap", "image_recall", "image_fpr", "image_fnr", "pixel_auroc", "pixel_ap", "image_recall_at_fpr_le_0_05",
              "oracle_normal_fp_mean", "oracle_normal_fp_max", "oracle_gt_recall_image_mean", "oracle_region_coverage_mean"]
    arms = {}
    for arm in ARMS:
        matched = [r for r in metrics if r["arm"] == arm]
        per_seed = {str(seed): {field: _mean([r[field] for r in matched if r["seed"] == seed and r[field] is not None])
                                for field in fields} for seed in protocol["seeds"]}
        macro = {}
        for field in fields:
            values = [per_seed[str(seed)][field] for seed in protocol["seeds"]]
            macro[field] = {"mean": float(np.mean(values)), "std_across_reference_seeds_ddof1": float(np.std(values, ddof=1))}
        arms[arm] = {"macro": macro, "per_seed_class_macro": per_seed,
                     "pooled_repeated_seed_counts": {f: sum(r[f] for r in matched) for f in
                        ["image_tp", "image_fn", "image_fp", "image_tn", "oracle_small_count", "oracle_small_hits", "oracle_small_joint_hits"]}}
    region_lookup = {(r["class_name"], r["seed"], r["id"], r["component_id"], r["arm"]): r for r in regions}
    image_lookup = {(r["class_name"], r["seed"], r["id"], r["arm"]): r for r in image_rows}
    contrasts = {}
    for control in [arm for arm in ARMS if arm != CANDIDATE]:
        counts = {"region_gained": 0, "region_lost": 0, "small_gained": 0, "small_lost": 0,
                  "small_joint_gained": 0, "small_joint_lost": 0,
                  "image_fn_rescued": 0, "image_fn_added": 0, "image_fp_removed": 0, "image_fp_added": 0}
        for row in regions:
            if row["arm"] != CANDIDATE:
                continue
            other = region_lookup[row["class_name"], row["seed"], row["id"], row["component_id"], control]
            gained, lost = row["hit"] and not other["hit"], other["hit"] and not row["hit"]
            counts["region_gained"] += int(gained)
            counts["region_lost"] += int(lost)
            if row["small"]:
                counts["small_gained"] += int(gained)
                counts["small_lost"] += int(lost)
                counts["small_joint_gained"] += int(row["joint_hit"] and not other["joint_hit"])
                counts["small_joint_lost"] += int(other["joint_hit"] and not row["joint_hit"])
        for row in image_rows:
            if row["arm"] != CANDIDATE:
                continue
            other = image_lookup[row["class_name"], row["seed"], row["id"], control]
            up, down = row["image_alarm"] and not other["image_alarm"], other["image_alarm"] and not row["image_alarm"]
            counts["image_fn_rescued" if row["label"] else "image_fp_added"] += int(up)
            counts["image_fn_added" if row["label"] else "image_fp_removed"] += int(down)
        contrasts[CANDIDATE + "_minus_" + control] = counts
    return {"status": "EVALUATED_DEVELOPMENT_PILOT", "candidate": CANDIDATE, "controls": CONTROLS,
            "arms": arms, "paired_gain_loss": contrasts,
            "macro_definition": "equal class mean within each reference seed, then mean and sample std across three seeds",
            "pixel_metrics": "all normal and abnormal query pixels within each class; no per-image score normalization",
            "image_threshold": "cal20 q95 linear, strict >; demo only, not a 5% population FPR guarantee",
            "low_fpr_warning": "Exact query-label ROC endpoint at FPR<=.05; diagnostic only, no deployable threshold.",
            "scientific_boundary": "Clean pilot and implementation locality probes do not establish context-robust detection gain.",
            "oracle_warning": "Pixel thresholds use all 32 query normals/class. Diagnostic only, never deployment or method selection.",
            "counts_warning": "Sources and GT components repeat across reference seeds; pooled events are not independent samples."}


def evaluate(run_root, protocol_path, output, seal_path=None):
    started = time.monotonic()
    run_root, protocol_path, output = Path(run_root).resolve(), Path(protocol_path).resolve(), Path(output).resolve()
    def check_wall_budget():
        if time.monotonic() - started > 3600:
            raise TimeoutError("Frozen evaluator wall budget of 3600 seconds exceeded")
    if output.exists():
        raise ValueError("Output directory exists; frozen evaluations may not be overwritten")
    protocol, rows, binding = verify_inputs(run_root, protocol_path, seal_path)
    output.mkdir(parents=True)
    json_write(output / "input_verification.json", binding)
    data_root, pred_root = Path(protocol["data_root"]), run_root / "predictions"
    image_rows, metrics, regions, oracle_rows, exact_checks, calibration_rows = [], [], [], [], [], []
    input_mask_hashes = {}
    for cls in protocol["classes"]:
        for seed in protocol["seeds"]:
            check_wall_budget()
            selected = sorted([r for r in rows if r["class_name"] == cls and r["seed"] == seed], key=lambda r: r["id"])
            calibration_source = [r for r in selected if r["role"] == "cal"]
            calibration = [load_prediction(r, pred_root)[1] for r in calibration_source]
            thresholds = np.quantile(np.stack(calibration), .95, axis=0, method="linear")
            for source, scores in zip(calibration_source, calibration):
                for index, arm in enumerate(ARMS):
                    calibration_rows.append({"class_name": cls, "seed": seed, "id": source["id"], "arm": arm,
                                             "image_score": float(scores[index]),
                                             "image_threshold_cal20_q95_linear": float(thresholds[index])})
            query = [r for r in selected if r["role"] == "query"]
            hist = np.zeros((len(ARMS), 2, max(PIXEL_BINS)), dtype=np.int64)
            tails, exact_samples = [[] for _ in ARMS], [[] for _ in ARMS]
            exact_ids = {next(r["id"] for r in query if r["label"] == lab) for lab in (0, 1)}
            local_images = []
            for row in query:
                check_wall_budget()
                grids, scores, hw = load_prediction(row, pred_root)
                mask = load_mask(row, data_root, hw)
                if row["label"]:
                    mask_file = base._resolve(data_root, row["mask"])
                    actual_mask_hash = sha256(mask_file)
                    if actual_mask_hash != row["mask_sha256"]:
                        raise ValueError("Mask mutated after verification")
                    input_mask_hashes[str(mask_file)] = actual_mask_hash
                for index, arm in enumerate(ARMS):
                    native = render_map(grids[index], hw)
                    positive, negative = score_histogram(native, mask, max(PIXEL_BINS))
                    hist[index, 0] += positive
                    hist[index, 1] += negative
                    item = {"class_name": cls, "seed": seed, "id": row["id"], "label": row["label"], "arm": arm,
                            "image_score": float(scores[index]), "image_threshold_cal20_q95_linear": float(thresholds[index]),
                            "image_alarm": bool(scores[index] > thresholds[index]), "native_height": hw[0], "native_width": hw[1],
                            "map_q999": float(np.quantile(native, .999)), "map_max": float(native.max())}
                    if row["label"] == 0:
                        tails[index].append(tail_sample(native, normal_count=32))
                    if row["id"] in exact_ids:
                        exact_samples[index].append((native.copy(), mask.copy()))
                    local_images.append(item)
            certificates = [oracle_threshold(tail) for tail in tails]
            del tails
            for index, arm in enumerate(ARMS):
                check_wall_budget()
                oracle_rows.append({"class_name": cls, "seed": seed, "arm": arm, **certificates[index]})
                fine = histogram_metrics(hist[index, 0], hist[index, 1])
                coarse = histogram_metrics(hist[index, 0].reshape(-1, 2).sum(axis=1), hist[index, 1].reshape(-1, 2).sum(axis=1))
                exact_maps = np.concatenate([v.ravel() for v, _ in exact_samples[index]])
                exact_labels = np.concatenate([v.ravel() for _, v in exact_samples[index]])
                exact = exact_metrics(exact_labels, exact_maps)
                subset_p, subset_n = score_histogram(exact_maps, exact_labels, max(PIXEL_BINS))
                subset_approx = histogram_metrics(subset_p, subset_n)
                exact_checks.append({"class_name": cls, "seed": seed, "arm": arm, "source_ids": sorted(exact_ids),
                                     "exact": exact, "histogram_131072": subset_approx,
                                     "abs_error": {k: abs(exact[k] - subset_approx[k]) for k in exact}})
                source_rows = [r for r in local_images if r["arm"] == arm]
                labels = np.array([r["label"] for r in source_rows])
                scores = np.array([r["image_score"] for r in source_rows])
                image, alarms = exact_metrics(labels, scores), scores > thresholds[index]
                low_fpr = low_fpr_recall(labels, scores)
                metrics.append({"class_name": cls, "seed": seed, "arm": arm,
                    "image_auroc": image["auroc"], "image_ap": image["ap"],
                    "image_recall_at_fpr_le_0_05": low_fpr["recall"],
                    "low_fpr_roc_actual_fpr": low_fpr["actual_fpr"],
                    "image_tp": int(np.sum(alarms & (labels == 1))), "image_fn": int(np.sum(~alarms & (labels == 1))),
                    "image_fp": int(np.sum(alarms & (labels == 0))), "image_tn": int(np.sum(~alarms & (labels == 0))),
                    "image_recall": float(np.mean(alarms[labels == 1])), "image_fnr": float(np.mean(~alarms[labels == 1])),
                    "image_fpr": float(np.mean(alarms[labels == 0])), "pixel_auroc": fine["auroc"], "pixel_ap": fine["ap"],
                    "pixel_auroc_coarse": coarse["auroc"], "pixel_ap_coarse": coarse["ap"],
                    "pixel_auroc_bin_sensitivity": abs(fine["auroc"] - coarse["auroc"]),
                    "pixel_ap_bin_sensitivity": abs(fine["ap"] - coarse["ap"]),
                    "normal_map_q999_mean": _mean([r["map_q999"] for r in source_rows if not r["label"]]),
                    "normal_map_q999_max": max(r["map_q999"] for r in source_rows if not r["label"]),
                    "normal_map_max": max(r["map_max"] for r in source_rows if not r["label"]),
                    "image_threshold_cal20_q95_linear": float(thresholds[index])})
            del exact_samples, hist
            local_lookup = {(r["id"], r["arm"]): r for r in local_images}
            # Identical optional-region diagnostic to BNM: query-normal oracle.
            for row in query:
                check_wall_budget()
                grids, _, hw = load_prediction(row, pred_root)
                mask = load_mask(row, data_root, hw)
                components, descriptors = component_descriptors(mask)
                for index, arm in enumerate(ARMS):
                    native, threshold = render_map(grids[index], hw), certificates[index]["threshold"]
                    item = local_lookup[row["id"], arm]
                    item["oracle_pixel_threshold"] = threshold
                    item["oracle_normal_fp_area"] = float(np.mean(native > threshold)) if row["label"] == 0 else None
                    item["oracle_gt_pixel_recall"] = float(np.mean(native[mask] > threshold)) if row["label"] else None
                    for component in region_observations(native, threshold, components, descriptors, item["image_alarm"]):
                        regions.append({"class_name": cls, "seed": seed, "id": row["id"], "arm": arm, **component})
            for record in metrics[-len(ARMS):]:
                rr = [r for r in regions if r["class_name"] == cls and r["seed"] == seed and r["arm"] == record["arm"]]
                small = [r for r in rr if r["small"]]
                local = [r for r in local_images if r["arm"] == record["arm"]]
                fp = [r["oracle_normal_fp_area"] for r in local if r["label"] == 0]
                record.update({"oracle_normal_fp_mean": _mean(fp), "oracle_normal_fp_max": max(fp),
                    "oracle_gt_recall_image_mean": _mean([r["oracle_gt_pixel_recall"] for r in local if r["label"]]),
                    "oracle_region_coverage_mean": _mean([r["coverage"] for r in rr]), "oracle_region_count": len(rr),
                    "oracle_region_hits": sum(r["hit"] for r in rr), "oracle_small_count": len(small),
                    "oracle_small_hits": sum(r["hit"] for r in small), "oracle_small_joint_hits": sum(r["joint_hit"] for r in small)})
            image_rows.extend(local_images)
            print(json.dumps({"completed_class": cls, "seed": seed, "elapsed_seconds": time.monotonic() - started}), flush=True)
    summary = summarize(metrics, regions, image_rows, protocol)
    check_wall_budget()
    json_write(output / "calibration_scores.json", calibration_rows)
    json_write(output / "metrics.json", metrics)
    json_write(output / "oracle_thresholds.json", {"status": "DIAGNOSTIC_QUERY_NORMAL_ORACLE_ONLY", "thresholds": oracle_rows})
    json_write(output / "regions.json", regions)
    numeric_flags = []
    for row in exact_checks:
        for metric, error in row["abs_error"].items():
            if error > NUMERIC_FLAG_THRESHOLD:
                numeric_flags.append({"kind": "fixed_exact_subset", "class_name": row["class_name"],
                                      "seed": row["seed"], "arm": row["arm"], "metric": metric, "error": error})
    for row in metrics:
        for metric in ("auroc", "ap"):
            error = row["pixel_" + metric + "_bin_sensitivity"]
            if error > NUMERIC_FLAG_THRESHOLD:
                numeric_flags.append({"kind": "dual_histogram", "class_name": row["class_name"],
                                      "seed": row["seed"], "arm": row["arm"], "metric": metric, "error": error})
    json_write(output / "numeric_checks.json", {"status": "FLAGGED_DISCLOSED" if numeric_flags else "NO_FLAGS",
        "flag_threshold": NUMERIC_FLAG_THRESHOLD, "flags": numeric_flags, "domain": [0, 2], "primary_bins": max(PIXEL_BINS),
        "coarse_bins": min(PIXEL_BINS), "fixed_exact_subset": "lexical first 1 normal and 1 abnormal per class",
        "checks": exact_checks, "interpretation": "empirical numerical sensitivity, not confidence interval or strict error bound"})
    json_write(output / "paired_bootstrap.json", image_bootstrap(image_rows, protocol["classes"], protocol["seeds"]))
    check_wall_budget()
    json_write(output / "summary.json", summary)
    with (output / "per_image.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(image_rows[0]))
        writer.writeheader()
        writer.writerows(image_rows)
    json_write(output / "mask_input_hashes.json", input_mask_hashes)
    if sha256(__file__) != binding["evaluator_sha256"] or sha256(BASE_PATH) != BASE_EVALUATOR_SHA256:
        raise ValueError("Evaluation source changed during evaluation")
    if (sha256(protocol_path) != binding["protocol_sha256"]
            or sha256(pred_root / "manifest.json") != binding["manifest_sha256"]
            or sha256(binding["seal_path"]) != binding["seal_sha256"]):
        raise ValueError("Prediction/protocol binding changed during evaluation")
    for name, expected_hash in binding["sealed_companions_verified"].items():
        if sha256(run_root / name) != expected_hash:
            raise ValueError("Sealed companion changed during evaluation: " + name)
    verify_parent_bindings(run_root, protocol, {"parent_hashes": binding["parent_hashes_verified"]})
    audit_binding = binding["prediction_audit_verified_before_gt"]
    if sha256(audit_binding["path"]) != audit_binding["sha256"] or sha256(audit_binding["source_path"]) != audit_binding["source_sha256"]:
        raise ValueError("Independent prediction audit changed during evaluation")
    for row in rows:
        if sha256(confined(pred_root, row["file"])) != row["sha256"]:
            raise ValueError("Prediction changed during evaluation")
    outputs = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
    json_write(output / "receipt.json", {"status": "COMPLETE", "input_binding": binding,
        "evaluator_sha256": sha256(__file__), "base_evaluator_sha256": BASE_EVALUATOR_SHA256,
        "elapsed_seconds": time.monotonic() - started, "image_records": len(image_rows), "metric_groups": len(metrics),
        "primary_candidate": CANDIDATE, "primary_controls": CONTROLS, "outputs": outputs,
        "numeric_status": "FLAGGED_DISCLOSED" if numeric_flags else "NO_FLAGS", "numeric_flags": numeric_flags,
        "new_encoder_forwards": 0, "interpretation": "historically exposed development pilot; oracle metrics are not deployable"})
    return summary


def selftest():
    """CPU synthetic contracts only; no model, dataset or real GT access."""
    import tempfile
    checks = 0

    def check(condition):
        nonlocal checks
        if not condition:
            raise AssertionError("Synthetic contract failure")
        checks += 1

    def rejects(fn):
        try:
            fn()
        except (ValueError, KeyError, FileNotFoundError):
            check(True)
        else:
            check(False)

    check(ARMS.index(CANDIDATE) == 4 and CONTROLS == ["official", "self_only", "shuffled_value"])
    check(exact_metrics([0, 1], [.5, .5]) == {"auroc": .5, "ap": .5})
    check(low_fpr_recall([0, 0, 1, 1], [.2, .8, .8, .9])["recall"] == .5)
    check(low_fpr_recall([0, 1], [1., 0.])["recall"] == 0.)
    check(low_fpr_recall([0, 1], [0., 1.])["recall"] == 1.)
    rejects(lambda: low_fpr_recall([0, 1], [0., float("nan")]))
    pc, nc = np.array([[2., 0.], [1., 1.], [0., 2.]]), np.array([[1., 1.], [0., 2.], [2., 0.]])
    example = np.array([.1, .8, .8, .9])
    weighted = bootstrap_low_fpr(example, np.array([2, 3]), np.array([0, 1]), pc, nc)
    for index in range(len(pc)):
        counts = np.r_[nc[index], pc[index]].astype(int)
        explicit = low_fpr_recall(np.repeat([0, 0, 1, 1], counts), np.repeat(example, counts))
        check(weighted[index] == explicit["recall"])
    scores32 = np.r_[np.arange(32) / 32, np.linspace(.2, 1., 32)]
    pc32, nc32 = np.ones((2, 32)), np.ones((2, 32))
    nc32[1, 0], nc32[1, -1] = 0, 2  # Duplicate the highest negative: ties cost two FPs.
    result32 = bootstrap_low_fpr(scores32, np.arange(32, 64), np.arange(32), pc32, nc32)
    for index in range(2):
        cutoff = np.sort(np.repeat(scores32[:32], nc32[index].astype(int)))[-2]
        check(result32[index] == np.mean(scores32[32:] > cutoff))
    cal = np.arange(20, dtype=float)
    threshold = np.quantile(cal, .95, method="linear")
    check(np.isclose(threshold, 18.05) and not bool(threshold > threshold))
    y = np.array([[False, False], [True, False]])
    s = np.array([[0., .2], [1., .1]])
    p, n = score_histogram(s, y, 65536)
    check(p.sum() == 1 and n.sum() == 3 and histogram_metrics(p, n)["auroc"] == 1.)
    p0, n0 = score_histogram(s, np.zeros_like(y), 65536)
    check(p0.sum() == 0 and n0.sum() == 4)
    check(render_map(np.ones((2, 3)), (4, 6)).shape == (4, 6))
    rows = []
    distributions = {"official": [.8, .9, .1, .2], "independent_mean": [.3, .4, .3, .4],
                     "self_only": [.3, .4, .3, .4], "shuffled_value": [.1, .2, .8, .9],
                     "normal_context": [.1, .2, .8, .9]}
    for cls in ["capsules", "cashew"]:
        for seed in [0, 1, 2]:
            for arm in ARMS:
                for i, score in enumerate(distributions[arm]):
                    rows.append({"class_name": cls, "seed": seed, "id": str(i), "label": int(i >= 2),
                                 "arm": arm, "image_score": score, "image_alarm": score > .5})
    boot = image_bootstrap(rows, ["capsules", "cashew"], [0, 1, 2])
    check(len(boot["contrasts"]) == 3)
    check(np.isclose(boot["familywise_interval_confidence"], 1 - .05 / 3))
    for control, expected in [("official", 1.), ("self_only", .5), ("shuffled_value", 0.)]:
        result = boot["contrasts"][CANDIDATE + "_minus_" + control]
        check(np.isclose(result["image_auroc_delta"], expected))
        check(len(result["ci95"]) == len(result["ci_familywise_bonferroni"]) == 2)
    check(np.allclose(boot["contrasts"][CANDIDATE + "_minus_shuffled_value"]["ci95"], [0, 0]))
    check(np.allclose(boot["contrasts"][CANDIDATE + "_minus_shuffled_value"]["image_recall_at_fpr_le_0_05"]["ci95"], [0, 0]))
    check(np.isclose(boot["contrasts"][CANDIDATE + "_minus_official"]["image_recall_at_fpr_le_0_05"]["delta"], 1.))
    check(boot["contrasts"][CANDIDATE + "_minus_official"]["image_fpr"]["delta"] == -1.)
    check(boot["contrasts"][CANDIDATE + "_minus_official"]["image_fnr"]["delta"] == -1.)
    rejects(lambda: image_bootstrap(rows + rows[:1], ["capsules", "cashew"], [0, 1, 2]))
    malformed = [dict(r) for r in rows]
    malformed[4]["label"] = 1
    rejects(lambda: image_bootstrap(malformed, ["capsules", "cashew"], [0, 1, 2]))
    with tempfile.TemporaryDirectory(prefix="normal-context-evaluator-selftest-") as temporary:
        root = Path(temporary)
        row = {"file": "prediction.npz", "_cohort_native_hw": [4, 6]}
        valid = {"grid_scores": np.full((5, 2, 3), .1, dtype=np.float32),
                 "image_scores": np.full(5, .1, dtype=np.float32), "native_hw": np.array([4, 6]),
                 "grid_hw": np.array([2, 3]), "keep": np.ones(6, dtype=bool)}

        def store(values):
            np.savez(root / row["file"], **values)
            row["sha256"] = sha256(root / row["file"])

        store(valid)
        grids, scores, hw = load_prediction(row, root)
        check(grids.shape == (5, 2, 3) and scores.shape == (5,) and hw == (4, 6))
        for key, value in [("grid_scores", np.full((4, 2, 3), .1)),
                           ("image_scores", np.array([0., 0., np.nan, 0., 0.])),
                           ("image_scores", np.full(5, 2.1)),
                           ("grid_hw", np.array([2., 3.])),
                           ("keep", np.ones(6, dtype=np.uint8)),
                           ("keep", np.array([False, True, True, True, True, True]))]:
            store({**valid, key: value})
            rejects(lambda: load_prediction(row, root))
        store(valid)
        (root / row["file"]).write_bytes(b"changed")
        rejects(lambda: load_prediction(row, root))
        rejects(lambda: confined(root, "../escape"))
        rejects(lambda: verify_prediction_audit(root, {}, "", root / "seal.json", {}))
        (root / "audit_predictions").mkdir()
        json_write(root / "audit_predictions/receipt.json", {"status": "FAILED", "gt_masks_decoded": 0})
        (root / "predictions").mkdir()
        json_write(root / "predictions/manifest.json", [])
        json_write(root / "seal.json", {})
        rejects(lambda: verify_prediction_audit(root, {"auditor_sha256": "bad", "parent_hashes": {}},
                                                "bad", root / "seal.json", {}))
    check(sha256(BASE_PATH) == BASE_EVALUATOR_SHA256)
    print(json.dumps({"status": "SELFTEST_PASS", "checks": checks, "model_forwards": 0,
                      "real_gt_decoded": 0, "base_evaluator_sha256": BASE_EVALUATOR_SHA256}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if args.run_root is None or args.protocol is None or args.output is None:
        parser.error("--run-root, --protocol and --output are required")
    output_existed = args.output.exists()
    try:
        evaluate(args.run_root, args.protocol, args.output, args.seal)
    except Exception:
        if not output_existed and args.output.exists() and not (args.output / "failure.json").exists():
            json_write(args.output / "failure.json", {"status": "FAILED_PRESERVED", "traceback": traceback.format_exc(),
                       "evaluator_sha256": sha256(__file__), "base_evaluator_sha256": BASE_EVALUATOR_SHA256})
        raise


if __name__ == "__main__":
    main()
