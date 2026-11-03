#!/usr/bin/env python3
"""Independent CPU audit of reference-balanced Delta settings.

No producer/evaluator module, model, RGB, or GT-mask reader is imported.
The prediction stage checks saved reference moments and all map/readout algebra.
The metrics stage independently replays image metrics and source bootstrap.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"
import numpy as np

ARMS = ["official", "independent_mean", "delta_mean_v1", "delta_late_v1",
        "delta_unit_map", "delta_balanced_map", "delta_balanced_late",
        "shuffled_balanced_late", "independent_balanced_late"]
CANDIDATE = "delta_balanced_late"
CONTROLS = ["official", "independent_mean", "delta_mean_v1",
            "shuffled_balanced_late", "independent_balanced_late"]
BRANCHES = ["deep", "mid", "delta", "shuffled_delta"]
DESCRIPTIVE_PAIRS = [["delta_balanced_map", "delta_mean_v1"], ["delta_late_v1", "delta_mean_v1"],
                     [CANDIDATE, "delta_balanced_map"], [CANDIDATE, "delta_late_v1"],
                     ["delta_unit_map", "delta_mean_v1"]]
TOLERANCE = 2e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def child(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    require(not Path(relative).is_absolute() and result.is_relative_to(root), "Path escaped root")
    return result


def identity(row):
    return row["class_name"], int(row["seed"]), row["role"], row["id"]


class Checks:
    def __init__(self, seconds):
        self.started, self.seconds = time.monotonic(), seconds
        self.count, self.max_error = 0, 0.0
        self.tracked = {}

    def guard(self):
        require(time.monotonic() - self.started <= self.seconds, "AUDIT_WALL_BUDGET")

    def equal(self, actual, expected, name):
        require(actual == expected, name + ": mismatch")
        self.count += 1

    def close(self, actual, expected, name, tolerance=TOLERANCE):
        a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        require(a.shape == b.shape and a.size > 0 and np.isfinite(a).all() and np.isfinite(b).all(), name + ": invalid arrays")
        error = float(np.max(np.abs(a - b)))
        require(error <= tolerance, f"{name}: error {error:.17g}")
        self.max_error = max(self.max_error, error)
        self.count += 1

    def exact(self, actual, expected, name):
        require(np.array_equal(actual, expected), name + ": arrays differ")
        self.count += 1

    def verify(self, path, expected, track=True):
        self.guard()
        self.equal(sha(path), expected, "SHA " + str(path))
        if track:
            self.tracked[str(Path(path).resolve())] = expected

    def unchanged(self):
        for path, expected in self.tracked.items():
            self.guard()
            self.equal(sha(path), expected, "unchanged " + path)


def top1(grid):
    x = np.asarray(grid, dtype=np.float64).ravel()
    require(x.size > 0 and np.isfinite(x).all(), "Invalid top1 input")
    count = max(1, int(.01 * len(x)))
    return float(np.sort(x)[-count:].mean())


def q_transform(protocol):
    q = protocol["q_transform"]
    rng = np.random.default_rng(20261103)
    perm, sign = np.asarray(q["perm"]), np.asarray(q["sign"])
    require(q["seed"] == 20261103 and perm.shape == sign.shape == (384,), "Invalid Q")
    require(np.array_equal(perm, rng.permutation(384)) and np.array_equal(sign, rng.choice([-1, 1], 384)), "Q sequence mismatch")
    canonical = json.dumps({"perm": q["perm"], "sign": q["sign"]}, sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(canonical).hexdigest() == q["sha256"], "Q hash mismatch")
    return perm.astype(np.int64), sign.astype(np.float32)


def mask_method(path):
    # Execute only the original method AST, not backbones.py's model imports.
    import cv2
    from sklearn.decomposition import PCA
    tree = ast.parse(Path(path).read_text())
    classes = [x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == "DINOv2Wrapper"]
    require(len(classes) == 1, "Official DINOv2Wrapper not uniquely found")
    methods = [x for x in classes[0].body if isinstance(x, ast.FunctionDef) and x.name == "compute_background_mask"]
    require(len(methods) == 1, "Official background method not uniquely found")
    method = methods[0]
    method.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    scope = {"np": np, "cv2": cv2, "PCA": PCA}
    exec(compile(module, str(path), "exec"), scope)
    return scope[method.name]


def read_arrays(path, arms):
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k].copy() for k in ("grid_scores", "image_scores", "grid_hw", "native_hw", "keep")}
    grid, hw, keep = arrays["grid_hw"], arrays["native_hw"], arrays["keep"]
    require(grid.shape == hw.shape == (2,) and grid.dtype.kind in "iu" and hw.dtype.kind in "iu"
            and (grid > 0).all() and (hw > 0).all(), "Invalid geometry")
    require(arrays["grid_scores"].shape == (arms, *grid) and arrays["image_scores"].shape == (arms,), "Invalid prediction shapes")
    require(keep.dtype == np.bool_ and keep.shape == (int(np.prod(grid)),) and keep.any(), "Invalid keep mask")
    require(np.isfinite(arrays["grid_scores"]).all() and np.isfinite(arrays["image_scores"]).all(), "Nonfinite prediction")
    return arrays


def formula(bnm, delta, scales):
    d, m = bnm["grid_scores"][0], 2 * bnm["grid_scores"][1] - bnm["grid_scores"][0]
    a = delta["grid_scores"][2]
    q = 2 * delta["grid_scores"][4] - d
    for name, x in (("mid", m), ("shuffled", q)):
        require(x.min() >= -1e-12, "Negative recovered " + name)
    # Only cancellation-sized negatives are clipped, as fixed in protocol.
    m, q = np.maximum(m, 0), np.maximum(q, 0)
    alpha, aq, am = (scales[k] for k in ("delta", "shuffled_delta", "mid"))
    maps = np.stack([d, bnm["grid_scores"][1], delta["grid_scores"][3], delta["grid_scores"][3],
                     (d + 4 * a) / 5, (d + alpha * a) / (1 + alpha),
                     (d + alpha * a) / (1 + alpha), (d + aq * q) / (1 + aq),
                     (d + am * m) / (1 + am)])
    scores = np.array([top1(x) for x in maps])
    scores[0:2] = bnm["image_scores"][0:2]
    scores[2] = delta["image_scores"][3]
    scores[3] = (top1(d) + top1(a)) / 2
    scores[6] = (top1(d) + alpha * top1(a)) / (1 + alpha)
    scores[7] = (top1(d) + aq * top1(q)) / (1 + aq)
    scores[8] = (top1(d) + am * top1(m)) / (1 + am)
    return maps, scores


def bindings(run, check):
    protocol, seal = read(run / "protocol.json"), read(run / "prediction_seal.json")
    check.equal(protocol["status"], "FROZEN", "protocol status")
    check.equal(protocol["arms"], ARMS, "arms")
    check.equal(protocol["primary_candidate"], CANDIDATE, "candidate")
    check.equal(protocol["primary_controls"], CONTROLS, "controls")
    check.equal(protocol["descriptive_contrasts"], DESCRIPTIVE_PAIRS, "descriptive pairs")
    check.equal(protocol["variance_floor"], 1e-12, "variance floor")
    check.equal(protocol["reconstruction_negative_tolerance"], 1e-12, "negative tolerance")
    check.equal(protocol["auditor_sha256"], sha(__file__), "auditor source")
    check.equal(protocol["classes"], ["capsules", "cashew"], "classes")
    check.equal(protocol["seeds"], [0, 1, 2], "reference seeds")
    check.verify(run / "protocol.json", seal["protocol_sha256"])
    check.verify(run / "prediction_seal.json", sha(run / "prediction_seal.json"))
    check.equal(seal["gt_masks_decoded"], 0, "GT boundary")
    roots = {"bnm": Path(protocol["source_run"]).resolve(), "delta": Path(protocol["delta_run"]).resolve()}
    require(len({run.resolve(), *roots.values()}) == 3, "Source and new runs must differ")
    for kind, field in (("bnm", "parent_hashes"), ("delta", "delta_parent_hashes")):
        check.equal(seal[field], protocol[field], "parent bindings " + kind)
        for relative, expected in protocol[field].items():
            check.verify(child(roots[kind], relative), expected)
    for key, name in (("cohort_sha256", "cohort.json"), ("manifest_sha256", "predictions/manifest.json"),
                      ("fit_sha256", "fit.json"), ("fit_seal_sha256", "fit_seal.json")):
        check.verify(run / name, seal[key])
    check.equal(sha(run / "cohort.json"), protocol["parent_hashes"]["cohort.json"], "unchanged cohort")
    fit_seal = read(run / "fit_seal.json")
    check.equal(fit_seal["protocol_sha256"], seal["protocol_sha256"], "fit protocol")
    check.equal(fit_seal["fit_sha256"], seal["fit_sha256"], "fit SHA")
    check.equal(fit_seal["prediction_arrays_read_before_fit_seal"], 0, "fit prediction boundary")
    check.equal(fit_seal["gt_masks_decoded"], 0, "fit GT boundary")
    for field in ("parent_hashes", "delta_parent_hashes"):
        check.equal(fit_seal[field], protocol[field], "fit " + field)
    check.verify(run / "events.jsonl", seal["events_sha256"])
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    check.equal([r["event"] for r in events], ["fit_start", "fit_sealed", "prediction_arrays_start", "predictions_sealed"], "fit-before-prediction event ordering")
    times = [r["elapsed_seconds"] for r in events]
    require(all(math.isfinite(v) and v >= 0 for v in times) and times == sorted(times), "Invalid event elapsed times")
    for event in events[:2]:
        check.equal(event["prediction_arrays_read"], 0, "pre-fit prediction loads")
    for event in events[1:3]:
        check.equal(event["fit_sha256"], seal["fit_sha256"], "event fit SHA")
        check.equal(event["fit_seal_sha256"], seal["fit_seal_sha256"], "event fit-seal SHA")
    check.equal(events[3]["manifest_sha256"], seal["manifest_sha256"], "event manifest SHA")
    check.equal(events[3]["records"], 504, "event prediction count")
    cohort = read(run / "cohort.json")
    rows = read(run / "predictions/manifest.json")
    check.equal(len(rows), 504, "prediction rows")
    check.equal(len({identity(r) for r in rows}), 504, "unique prediction identities")
    check.equal(len({r["file"] for r in rows}), 504, "unique prediction files")
    sources = {r["id"]: r for r in cohort["samples"]}
    check.equal(len(sources), 168, "unique sources")
    for row in rows:
        origin = sources[row["id"]]
        for field in ("id", "image", "class_name", "role", "label", "mask", "mask_sha256"):
            check.equal(row[field], origin[field], "cohort identity " + field)
        check.verify(child(run / "predictions", row["file"]), row["sha256"], track=False)
    return protocol, seal, roots, cohort, rows


def fit_audit(run, protocol, roots, cohort, check):
    fit = read(run / "fit.json")
    check.equal(fit["schema"], "delta-settings-reference-moments-v1", "fit schema")
    check.equal(fit["scope"], "strict_K_reference_only_original_0deg", "fit scope")
    for key in ("additional_normal_fit", "calibration_sources_used", "query_sources_used", "prediction_arrays_read", "gt_masks_decoded", "new_encoder_forwards"):
        check.equal(fit[key], 0, "reference-only declaration " + key)
    check.equal(fit["reference_source_count"], 24, "reference source count")
    check.equal(fit["variance_floor"], 1e-12, "fit variance floor")
    check.equal(fit["q_transform_sha256"], protocol["q_transform"]["sha256"], "fit Q")
    check.equal(fit["official_backbone_sha256"], protocol["official_backbone_sha256"], "fit mask source")
    features = {r["file"]: r for r in read(roots["bnm"] / "feature_manifest.json")}
    banks = {(r["class_name"], r["seed"]): r for r in read(roots["bnm"] / "bank_manifest.json")}
    check.verify(Path(protocol["official_backbone_path"]), protocol["official_backbone_sha256"])
    original = read(roots["bnm"] / "protocol.json")
    check.equal(protocol["official_backbone_sha256"], original["asset_sha256"]["third_party/AnomalyDINO/src/backbones.py"], "original mask source")
    compute_mask = mask_method(protocol["official_backbone_path"])
    perm, sign = q_transform(protocol)
    groups = {(g["class_name"], g["seed"]): g for g in fit["groups"]}
    check.equal(len(groups), 6, "fit groups")
    result = []
    for cls in protocol["classes"]:
        for seed in protocol["seeds"]:
            check.guard()
            group = groups[cls, seed]
            refs = cohort["references"][cls][str(seed)]
            check.equal(group["reference_ids"], refs, "fit reference identities")
            check.equal([r["id"] for r in group["sources"]], refs, "fit source order")
            blocks = {b["image"]: b for b in banks[cls, seed]["blocks"] if b["angle"] == 0}
            arrays = {branch: [] for branch in BRANCHES}
            for source in group["sources"]:
                check.guard()
                check.equal(source["angle"], 0, "original reference angle")
                check.equal(source["source_weight"], .25, "equal source weight")
                file = source["feature_file"]
                check.equal(file, blocks[source["id"]]["feature_file"], "reference zero-degree feature")
                check.equal(features[file]["reason"], "reference|" + source["id"] + "|0", "feature reason")
                check.equal(source["feature_sha256"], features[file]["sha256"], "reference feature binding")
                check.verify(child(roots["bnm"], file), features[file]["sha256"], track=False)
                with np.load(child(roots["bnm"], file), allow_pickle=False) as z:
                    deep, mid, raw = z["deep"], z["mid"], z["raw_deep"]
                    grid = z["grid_hw"].copy()
                require(deep.dtype == mid.dtype == np.float32 and deep.shape == mid.shape
                        and deep.shape == (int(np.prod(grid)), 384), "Invalid reference feature shape/dtype")
                require(np.isfinite(deep).all() and np.isfinite(mid).all() and np.isfinite(raw).all(), "Nonfinite reference")
                np.random.seed(0)
                keep = np.asarray(compute_mask(None, raw.copy(), tuple(grid), threshold=10, masking_type=True), dtype=bool).ravel()
                require(keep.shape == (len(deep),) and keep.any(), "Degenerate reference mask")
                check.equal(source["grid_hw"], grid.tolist(), "reference grid")
                check.equal(source["keep_count"], int(keep.sum()), "official mask count")
                check.equal(source["keep_sha256"], array_sha(keep), "official mask SHA")
                branch_values = {"deep": deep[keep].astype(np.float64), "mid": mid[keep].astype(np.float64),
                                 "delta": (deep - mid)[keep].astype(np.float64),
                                 "shuffled_delta": (deep - mid[:, perm] * sign)[keep].astype(np.float64)}
                for branch, x in branch_values.items():
                    moments = source["moments"][branch]
                    mean = x.mean(axis=0)
                    check.close(float(np.mean(np.sum(x * x, axis=1))), moments["mean_squared_norm"], "reference second moment " + branch)
                    check.close(float(mean @ mean), moments["mean_norm_squared"], "reference mean norm " + branch)
                    check.close(float(np.mean(np.sum((x - mean) ** 2, axis=1))), moments["within_source_variance"], "reference within-source variance " + branch)
                    require(isinstance(moments["mean_vector_sha256"], str) and len(moments["mean_vector_sha256"]) == 64, "Missing mean-vector hash")
                    arrays[branch].append(x)
            variances = {}
            for branch, parts in arrays.items():
                # Independent centered formula; every source has weight 1/4,
                # regardless of the number of kept tokens in that image.
                center = sum(x.mean(axis=0) for x in parts) / 4
                value = math.fsum(float(np.mean(np.sum((x - center) ** 2, axis=1))) for x in parts) / 4
                require(math.isfinite(value) and value > 1e-12, "Degenerate reference variance")
                check.close(value, group["variances"][branch], "equal-image centered variance " + branch)
                moments = group["moments"][branch]
                check.close(math.fsum(float(np.mean(np.sum(x*x, axis=1))) for x in parts) / 4,
                            moments["mean_squared_norm"], "group second moment " + branch)
                check.close(float(center @ center), moments["global_mean_norm_squared"], "group mean norm " + branch)
                check.close(value, moments["variance"], "group moment variance " + branch)
                variances[branch] = value
            scales = {"delta": 4 * variances["deep"] / variances["delta"],
                      "shuffled_delta": 4 * variances["deep"] / variances["shuffled_delta"],
                      "mid": variances["deep"] / variances["mid"]}
            for branch, value in scales.items():
                check.close(value, group["scales"][branch], "variance scale " + branch, tolerance=2e-10)
            result.append({"class_name": cls, "seed": seed, "variances": variances, "scales": scales})
    return groups, result


def prediction_audit(run, protocol, seal, roots, cohort, rows, check, output):
    groups, fit_result = fit_audit(run, protocol, roots, cohort, check)
    indices = {}
    for kind, root in roots.items():
        previous = read(root / "predictions/manifest.json")
        index = {identity(r): r for r in previous}
        check.equal(len(index), 504, "parent identities " + kind)
        check.equal(set(index), {identity(r) for r in rows}, "shared parent identities " + kind)
        for row in previous:
            check.verify(child(root / "predictions", row["file"]), row["sha256"], track=False)
        indices[kind] = index
    maxima = {arm: {"grid": 0.0, "score": 0.0} for arm in ARMS}
    for row in rows:
        check.guard()
        previous = {}
        for kind, root in roots.items():
            old = indices[kind][identity(row)]
            for field in ("id", "image", "class_name", "role", "label", "mask", "mask_sha256", "seed"):
                check.equal(row[field], old[field], "parent record " + field)
            previous[kind] = read_arrays(child(root / "predictions", old["file"]), 5)
        actual = read_arrays(child(run / "predictions", row["file"]), 9)
        for key in ("keep", "grid_hw", "native_hw"):
            check.exact(actual[key], previous["bnm"][key], "new geometry/mask " + key)
            check.exact(previous["delta"][key], previous["bnm"][key], "parent geometry/mask " + key)
        expected_maps, expected_scores = formula(previous["bnm"], previous["delta"], groups[row["class_name"], row["seed"]]["scales"])
        maps, scores = actual["grid_scores"], actual["image_scores"]
        require(maps.min() >= 0 and maps.max() <= 2 and scores.min() >= 0 and scores.max() <= 2, "Prediction outside [0,2]")
        require(np.all(maps.reshape(9, -1)[:, ~actual["keep"]] == 0), "Nonzero outside keep")
        for i, arm in enumerate(ARMS):
            check.close(maps[i], expected_maps[i], "grid formula " + arm)
            check.close(scores[i], expected_scores[i], "readout formula " + arm)
            maxima[arm]["grid"] = max(maxima[arm]["grid"], float(np.max(abs(maps[i] - expected_maps[i]))))
            maxima[arm]["score"] = max(maxima[arm]["score"], float(abs(scores[i] - expected_scores[i])))
        check.exact(maps[:2], previous["bnm"]["grid_scores"][:2], "exact BNM baseline maps")
        check.exact(scores[:2], previous["bnm"]["image_scores"][:2], "exact BNM baseline scores")
        check.exact(maps[2], previous["delta"]["grid_scores"][3], "exact Delta v1 map")
        check.exact(scores[2], previous["delta"]["image_scores"][3], "exact Delta v1 score")
        check.exact(maps[2], maps[3], "raw early/late same pixel map")
        check.exact(maps[5], maps[6], "balanced early/late same pixel map")
        require(scores[3] + TOLERANCE >= scores[2] and scores[6] + TOLERANCE >= scores[5], "Top-k convexity bound violated")
    write(output / "reference_fit.json", fit_result)
    return {"records": len(rows), "all_arm_formula_checks": len(rows) * 9,
            "reference_original_images": 24, "maximum_errors": maxima,
            "variance_recalculation": "equal-image centered sums, independent of saved second moments"}


def quantile(values, probability):
    ordered = sorted(float(x) for x in values)
    require(ordered and all(math.isfinite(x) for x in ordered), "Invalid quantile")
    position = (len(ordered) - 1) * probability
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (position - lo)


def twice_wins(positive, negative):
    a, b = np.asarray(positive)[:, None], np.asarray(negative)[None, :]
    return 2 * (a > b).astype(np.int64) + (a == b).astype(np.int64)


def average_precision(scores, labels):
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    total, found, seen, start = sum(labels), 0, 0, 0
    require(total > 0, "No positives for AP")
    terms = []
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        gained = sum(labels[order[i]] for i in range(start, end))
        found, seen = found + gained, seen + end - start
        terms.append(gained * found / seen)
        start = end
    return math.fsum(terms) / total


def bootstrap(index, protocol, saved, check):
    repeats, seed = 2000, 20261102
    check.equal(protocol["bootstrap_repeats"], repeats, "bootstrap repeats")
    check.equal(protocol["bootstrap_seed"], seed, "bootstrap seed")
    check.equal(saved["repeats"], repeats, "saved repeats")
    check.equal(saved["rng_seed"], seed, "saved RNG seed")
    check.equal(saved["candidate"], CANDIDATE, "bootstrap candidate")
    check.equal(saved["controls"], CONTROLS, "bootstrap controls")
    rng = np.random.default_rng(seed)
    totals = np.zeros((3, repeats, len(ARMS)), dtype=np.int64)
    points = np.zeros((3, len(ARMS)), dtype=np.int64)
    for cls in protocol["classes"]:
        ids = sorted({key[3] for key in index if key[0] == cls})
        positive = [i for i in ids if index[cls, 0, ARMS[0], i]["label"] == 1]
        negative = [i for i in ids if index[cls, 0, ARMS[0], i]["label"] == 0]
        require(len(positive) == len(negative) == 32, "Bootstrap label count")
        ps = np.stack([rng.integers(32, size=32) for _ in range(repeats)])
        ns = np.stack([rng.integers(32, size=32) for _ in range(repeats)])
        for ai, arm in enumerate(ARMS):
            check.guard()
            wins, fp, fn = np.zeros((32, 32), dtype=np.int64), np.zeros(32, dtype=np.int64), np.zeros(32, dtype=np.int64)
            for reference_seed in protocol["seeds"]:
                pos = [index[cls, reference_seed, arm, source] for source in positive]
                neg = [index[cls, reference_seed, arm, source] for source in negative]
                wins += twice_wins([r["image_score"] for r in pos], [r["image_score"] for r in neg])
                fp += [int(r["image_alarm"]) for r in neg]
                fn += [int(not r["image_alarm"]) for r in pos]
            points[:, ai] += [int(wins.sum()), int(fp.sum()), int(fn.sum())]
            for b in range(repeats):
                totals[0, b, ai] += int(wins[np.ix_(ps[b], ns[b])].sum())
            totals[1, :, ai] += fp[ns].sum(axis=1)
            totals[2, :, ai] += fn[ps].sum(axis=1)
    denominators = np.array([2 * 3 * 32 * 32 * 2, 2 * 3 * 32, 2 * 3 * 32])
    result = {}
    primary_pairs = [(CANDIDATE, arm) for arm in CONTROLS]
    for family, pairs in (("contrasts", primary_pairs), ("descriptive_contrasts", protocol["descriptive_contrasts"])):
        result[family] = {}
        check.equal(set(saved[family]), {left + "_minus_" + right for left, right in pairs}, "contrast keys " + family)
        for left, right in pairs:
            name = left + "_minus_" + right
            li, ri = ARMS.index(left), ARMS.index(right)
            draws = (totals[:, :, li] - totals[:, :, ri]) / denominators[:, None]
            point = (points[:, li] - points[:, ri]) / denominators
            target = saved[family][name]
            value = {"left": left, "right": right, "image_auroc_delta": float(point[0]),
                     "ci95": [quantile(draws[0], q) for q in (.025, .975)],
                     "image_fpr": {"delta": float(point[1]), "ci95": [quantile(draws[1], q) for q in (.025, .975)]},
                     "image_fnr": {"delta": float(point[2]), "ci95": [quantile(draws[2], q) for q in (.025, .975)]}}
            if family == "contrasts":
                value["ci99_bonferroni_five"] = [quantile(draws[0], q) for q in (.005, .995)]
            check.equal(target["left"], left, "left " + name)
            check.equal(target["right"], right, "right " + name)
            for field in ("image_auroc_delta", "ci95", "ci99_bonferroni_five"):
                if field in value:
                    check.close(value[field], target[field], name + "/" + field)
            for field in ("image_fpr", "image_fnr"):
                for sub in ("delta", "ci95"):
                    check.close(value[field][sub], target[field][sub], name + "/" + field + "/" + sub)
            lower, upper = float(np.mean(draws[0] > TOLERANCE)), float(np.mean(draws[0] >= -TOLERANCE))
            reported = target["bootstrap_positive_fraction_descriptive"]
            require(lower - 1e-12 <= reported <= upper + 1e-12, "Positive fraction differs away from zero ties")
            value["exact_integer_positive_fraction"] = float(np.mean(draws[0] > 0))
            value["reported_positive_fraction"] = reported
            value["zero_boundary_bounds"] = [lower, upper]
            result[family][name] = value
    return {"repeats": repeats, "seed": seed, "method": "direct source-index resampling with integer doubled rank wins", **result}


def metric_audit(run, protocol, seal, roots, cohort, rows, check, output):
    evaluation = run / "evaluation"
    receipt = read(evaluation / "receipt.json")
    check.equal(receipt["status"], "COMPLETE", "evaluation complete")
    check.equal(receipt["evaluator_sha256"], protocol["evaluator_sha256"], "evaluator binding")
    check.equal(receipt["primary_candidate"], CANDIDATE, "evaluated candidate")
    check.equal(receipt["primary_controls"], CONTROLS, "evaluated controls")
    check.equal(receipt["input_binding"]["protocol_sha256"], seal["protocol_sha256"], "evaluated protocol")
    check.equal(receipt["input_binding"]["seal_sha256"], sha(run / "prediction_seal.json"), "evaluated prediction seal")
    check.verify(evaluation / "receipt.json", sha(evaluation / "receipt.json"))
    for name in ("per_image.csv", "calibration_scores.json", "metrics.json", "summary.json", "paired_bootstrap.json"):
        check.verify(evaluation / name, receipt["outputs"][name])
    with (evaluation / "per_image.csv").open(newline="") as f:
        images = list(csv.DictReader(f))
    cal = read(evaluation / "calibration_scores.json")
    check.equal(len(images), 384 * 9, "query metric rows")
    check.equal(len(cal), 120 * 9, "calibration metric rows")
    for row in images:
        row["seed"], row["label"] = int(row["seed"]), int(row["label"])
        row["image_score"] = float(row["image_score"])
        require(row["image_alarm"] in ("True", "False"), "Invalid CSV alarm")
        row["image_alarm"] = row["image_alarm"] == "True"
    def key(r):
        return r["class_name"], int(r["seed"]), r["arm"], r["id"]
    image_index, cal_index = {key(r): r for r in images}, {key(r): r for r in cal}
    check.equal(len(image_index), len(images), "unique query keys")
    check.equal(len(cal_index), len(cal), "unique calibration keys")
    # Bind every reported score directly to the sealed NPZ, including calibration.
    source_index = {s["id"]: s for s in cohort["samples"]}
    for row in rows:
        check.guard()
        with np.load(child(run / "predictions", row["file"]), allow_pickle=False) as z:
            scores = z["image_scores"].copy()
        require(scores.shape == (9,) and np.isfinite(scores).all(), "Invalid saved image scores")
        index = cal_index if row["role"] == "cal" else image_index
        for ai, arm in enumerate(ARMS):
            item = index[row["class_name"], row["seed"], arm, row["id"]]
            check.close(float(item["image_score"]), scores[ai], "NPZ to metric score")
            if row["role"] == "query":
                check.equal(item["label"], source_index[row["id"]]["label"], "metric label")
    reported_rows = read(evaluation / "metrics.json")
    reported = {(r["class_name"], r["seed"], r["arm"]): r for r in reported_rows}
    check.equal(len(reported), 54, "unique metric groups")
    check.equal(len(reported_rows), 54, "metric group rows")
    recomputed = {}
    for cls in protocol["classes"]:
        normal_ids = sorted(s["id"] for s in cohort["samples"] if s["class_name"] == cls and s["role"] == "cal")
        query_ids = sorted(s["id"] for s in cohort["samples"] if s["class_name"] == cls and s["role"] == "query")
        check.equal(len(normal_ids), 20, "cal20 count")
        check.equal(len(query_ids), 64, "query64 count")
        for reference_seed in protocol["seeds"]:
            for arm in ARMS:
                group = cls, reference_seed, arm
                threshold = quantile([cal_index[group + (i,)]["image_score"] for i in normal_ids], .95)
                for source in normal_ids:
                    check.close(cal_index[group + (source,)]["image_threshold_cal20_q95_linear"], threshold, "cal threshold")
                items = [image_index[group + (i,)] for i in query_ids]
                for item in items:
                    check.close(item["image_threshold_cal20_q95_linear"], threshold, "image threshold")
                    check.equal(item["image_alarm"], item["image_score"] > threshold, "strict image alarm")
                pos, neg = ([i for i in items if i["label"] == label] for label in (1, 0))
                check.equal((len(pos), len(neg)), (32, 32), "query strata counts")
                tp, fp = sum(i["image_alarm"] for i in pos), sum(i["image_alarm"] for i in neg)
                values = {"image_auroc": int(twice_wins([i["image_score"] for i in pos], [i["image_score"] for i in neg]).sum()) / 2048,
                          "image_ap": average_precision([i["image_score"] for i in items], [i["label"] for i in items]),
                          "image_tp": tp, "image_fn": 32 - tp, "image_fp": fp, "image_tn": 32 - fp,
                          "image_recall": tp / 32, "image_fpr": fp / 32, "image_fnr": (32 - tp) / 32,
                          "image_threshold_cal20_q95_linear": threshold}
                for field, value in values.items():
                    check.close(value, reported[group][field], "metric " + field)
                recomputed[group] = values
    summary = read(evaluation / "summary.json")
    check.equal(summary["candidate"], CANDIDATE, "summary candidate")
    check.equal(summary["controls"], CONTROLS, "summary controls")
    for arm in ARMS:
        for field in ("image_auroc", "image_ap", "image_recall", "image_fpr", "image_fnr"):
            values = [math.fsum(recomputed[cls, s, arm][field] for cls in protocol["classes"]) / 2 for s in protocol["seeds"]]
            target = summary["arms"][arm]
            for seed, value in zip(protocol["seeds"], values):
                check.close(value, target["per_seed_class_macro"][str(seed)][field], "seed macro")
            check.close(statistics.mean(values), target["macro"][field]["mean"], "macro mean")
            check.close(statistics.stdev(values), target["macro"][field]["std_across_reference_seeds_ddof1"], "reference SD")
    # Earlier/later fusion deliberately shares each pixel map; pixel and region
    # localization scores must agree, whereas joint hits can differ by alarm.
    for cls in protocol["classes"]:
        for seed in protocol["seeds"]:
            for early, late in (("delta_mean_v1", "delta_late_v1"), ("delta_balanced_map", CANDIDATE)):
                a, b = reported[cls, seed, early], reported[cls, seed, late]
                for field in a:
                    if field.startswith("pixel_") or field in ("oracle_gt_recall_image_mean", "oracle_region_coverage_mean", "oracle_region_hits", "oracle_small_hits"):
                        check.close(a[field], b[field], "identical early/late pixel metric " + field)
    replay = bootstrap(image_index, protocol, read(evaluation / "paired_bootstrap.json"), check)
    write(output / "group_metrics.json", [{"class_name": k[0], "seed": k[1], "arm": k[2], **v} for k, v in recomputed.items()])
    write(output / "paired_bootstrap.json", replay)
    return {"query_records": len(images), "calibration_records": len(cal), "npz_score_checks": 504 * 9,
            "evaluation_receipt_sha256": sha(evaluation / "receipt.json"), "group_metrics": len(recomputed)}


def audit(run, output, stage):
    run, output = Path(run).resolve(), Path(output).resolve()
    require(not output.exists(), "Audit output exists; refusing to overwrite")
    output.mkdir(parents=True)
    check = Checks(1200)
    check.tracked[str(Path(__file__).resolve())] = sha(__file__)
    try:
        protocol, seal, roots, cohort, rows = bindings(run, check)
        require(0 < protocol["audit_seconds"] <= 1200, "Invalid frozen audit budget")
        check.seconds = protocol["audit_seconds"]
        details = (prediction_audit if stage == "predictions" else metric_audit)(run, protocol, seal, roots, cohort, rows, check, output)
        check.unchanged()
        result = {"status": "PASS_PREDICTIONS" if stage == "predictions" else "PASS_METRICS", "stage": stage,
                  "checks": check.count, "maximum_absolute_error": check.max_error, "tolerance": TOLERANCE, "scale_tolerance": 2e-10,
                  "auditor_sha256": sha(__file__), "protocol_sha256": sha(run / "protocol.json"),
                  "manifest_sha256": sha(run / "predictions/manifest.json"), "prediction_seal_sha256": sha(run / "prediction_seal.json"),
                  "fit_sha256": sha(run / "fit.json"), "fit_seal_sha256": sha(run / "fit_seal.json"),
                  "elapsed_seconds": time.monotonic() - check.started, "gt_masks_decoded": 0,
                  "new_encoder_forwards": 0, "new_training_steps": 0, "input_metadata_sha256": check.tracked,
                  "outputs": {p.name: sha(p) for p in output.iterdir() if p.is_file()}, **details,
                  "limitations": ["No new encoder, nearest-neighbor search, RGB or GT-mask decoding.",
                                  "Reference masks execute only the original frozen mask method AST.",
                                  "Compact mean-vector hashes are retained as provenance; independent numerical moment checks allow differing reduction order.",
                                  "Image metric audit uses source-index resampling, independent of count/einsum implementation.",
                                  "No independent recomputation of pixel metrics; early/late map equality is checked.",
                                  "Seals/events document producer ordering; they are not externally trusted timestamps."]}
        write(output / "receipt.json", result)
        print(json.dumps({k: result[k] for k in ("status", "checks", "maximum_absolute_error", "elapsed_seconds")}), flush=True)
        return result
    except Exception:
        write(output / "failure.json", {"status": "FAIL_PRESERVED", "stage": stage, "auditor_sha256": sha(__file__),
              "checks": check.count, "elapsed_seconds": time.monotonic() - check.started, "traceback": traceback.format_exc()})
        raise


def selftest():
    require(abs(quantile(range(20), .95) - 18.05) < 1e-12, "Linear quantile")
    require(int(twice_wins([1, 2], [0, 1]).sum()) / 8 == .875, "Tied AUROC")
    require(average_precision([1, 1, 0], [1, 0, 0]) == .5, "Tied AP")
    # Unequal token counts expose an accidental pooled-token variance fit.
    parts = [np.array([[0.], [2.]]), np.array([[4.]]), np.array([[6.], [6.], [6.]]), np.array([[8.]])]
    center = sum(x.mean(0) for x in parts) / 4
    centered = sum(np.mean(np.sum((x - center) ** 2, axis=1)) for x in parts) / 4
    second = sum(np.mean(np.sum(x*x, axis=1)) for x in parts) / 4 - float(center @ center)
    require(abs(centered - second) < 1e-12 and abs(centered - np.var(np.concatenate(parts))) > .01, "Equal-image moments")
    d, a, m, q = [np.zeros((10, 20)) for _ in range(4)]
    d.ravel()[0:2], a.ravel()[2:4] = 1, .5
    m.ravel()[4:6], q.ravel()[6:8] = .2, .7
    bg = np.stack([d, (d+m)/2, d, d, d])
    dg = np.stack([d, (d+m)/2, a, (d+a)/2, (d+q)/2])
    bnm = {"grid_scores": bg, "image_scores": np.array([top1(x) for x in bg])}
    delta = {"grid_scores": dg, "image_scores": np.array([top1(x) for x in dg])}
    maps, scores = formula(bnm, delta, {"delta": 4., "shuffled_delta": 3., "mid": 2.})
    require(np.array_equal(maps[2], maps[3]) and scores[3] > scores[2], "Early/late distinction")
    require(np.array_equal(maps[4], maps[5]) and scores[6] > scores[5], "Balanced alpha4")
    require(ARMS.index(CANDIDATE) == 6 and len(CONTROLS) == 5, "Candidate index")
    # All resamples have a hand-computable result, including two tie arms.
    index, expected = {}, {}
    constants = [(0., 2.), (2., 0.), (1., 1.), (0., 0.), (0., 2.), (2., 0.), (1., 1.), (0., 2.), (2., 0.)]
    for arm, (negative, positive) in zip(ARMS, constants):
        expected[arm] = np.array([float(positive > negative) + .5 * (positive == negative), float(negative > 1), float(positive <= 1)])
        for cls in ("capsules", "cashew"):
            for seed in (0, 1, 2):
                for label in (0, 1):
                    for i in range(32):
                        score = (negative, positive)[label]
                        index[cls, seed, arm, f"{label}_{i:02d}"] = {"label": label, "image_score": score, "image_alarm": score > 1}
    saved = {"candidate": CANDIDATE, "controls": CONTROLS, "repeats": 2000, "rng_seed": 20261102,
             "contrasts": {}, "descriptive_contrasts": {}}
    for family, pairs in (("contrasts", [(CANDIDATE, a) for a in CONTROLS]), ("descriptive_contrasts", DESCRIPTIVE_PAIRS)):
        for left, right in pairs:
            diff = expected[left] - expected[right]
            value = {"left": left, "right": right, "image_auroc_delta": diff[0], "ci95": [diff[0]] * 2,
                     "bootstrap_positive_fraction_descriptive": float(diff[0] > 0),
                     "image_fpr": {"delta": diff[1], "ci95": [diff[1]] * 2},
                     "image_fnr": {"delta": diff[2], "ci95": [diff[2]] * 2}}
            if family == "contrasts":
                value["ci99_bonferroni_five"] = [diff[0]] * 2
            saved[family][left + "_minus_" + right] = value
    check = Checks(30)
    bootstrap(index, {"bootstrap_repeats": 2000, "bootstrap_seed": 20261102, "classes": ["capsules", "cashew"],
                     "seeds": [0, 1, 2], "descriptive_contrasts": DESCRIPTIVE_PAIRS}, saved, check)
    print(json.dumps({"status": "SELFTEST_PASS", "bootstrap_checks": check.count,
                     "cases": ["linear_q95", "tied_AUROC_AP", "equal_image_variance", "early_late_top1", "alpha4", "candidate_index6", "five_primary_five_descriptive_bootstraps"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=["predictions", "metrics"])
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    else:
        if args.run_root is None or args.stage is None:
            parser.error("--run-root and --stage are required")
        audit(args.run_root, args.output or args.run_root / ("audit_predictions" if args.stage == "predictions" else "audit_metrics"), args.stage)
