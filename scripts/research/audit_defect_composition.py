"""Independent, no-forward audit of the frozen defect-composition screen.

Does not import the producer, its feature helpers, or the evaluator. All cached
file hashes and scalar-table decisions are checked. Float64 nearest-neighbor
arithmetic is checked on A/B region tokens of the first synthetic and first
valid native case per class, not a reproduction of every model forward.
Run only after receipt.json and summary.json are complete; audit.json is never
overwritten. Optional --archive verifies selected input bytes and reconstructs
the sampled native GT weights; optional --asset-root rehashes model weights.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "2"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "research/outputs/defect_composition_v1"
ARMS = ("checker", "noise", "normal_source")
RAW_ATOL = 3e-6
RATIO_ATOL = 3e-4


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


class Checks:
    def __init__(self):
        self.count = 0
        self.failures = []
        self.largest_errors = {}

    def require(self, condition, label):
        self.count += 1
        if not condition:
            self.failures.append(label)

    def close(self, actual, expected, label, atol=RAW_ATOL, rtol=2e-5):
        a, b = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
        same = a.shape == b.shape
        error = float(np.max(np.abs(a-b))) if same and a.size else 0.0
        key = label.split(":", 1)[0]
        self.largest_errors[key] = max(self.largest_errors.get(key, 0.0), error)
        self.require(same and np.isfinite(a).all() and np.isfinite(b).all()
                     and np.allclose(a, b, atol=atol, rtol=rtol),
                     f"{label}: max_absolute_error={error}, atol={atol}, rtol={rtol}")


def read_table(path):
    result = {}
    with Path(path).open(newline="") as handle:
        for raw in csv.DictReader(handle):
            row = {}
            for key, value in raw.items():
                if key in ("image", "class_name", "kind"):
                    row[key] = value
                elif key in ("baseline_hit", "modified_hit", "pixel_integrity"):
                    if value not in ("True", "False"):
                        raise ValueError(f"Bad boolean {key} in {path}")
                    row[key] = value == "True"
                else:
                    row[key] = float(value)
                    if not np.isfinite(row[key]):
                        raise ValueError(f"Nonfinite {key} in {path}")
            key = row["image"]
            if row["kind"] in result.setdefault(key, {}):
                raise ValueError(f"Duplicate arm for {key}")
            result[key][row["kind"]] = row
    for key, arms in result.items():
        if set(arms) != set(ARMS):
            raise ValueError(f"Incomplete arms for {key}")
    return result


def unit_rows(array):
    a = np.asarray(array, dtype=np.float64)
    norm = np.sqrt(np.einsum("ij,ij->i", a, a))
    if a.ndim != 2 or not np.isfinite(a).all() or np.any(norm <= 0):
        raise ValueError("Invalid cached feature matrix")
    return a / norm[:, None]


def distances(features, normalized_bank, anchors):
    q = unit_rows(features)
    similarity = q @ normalized_bank.T
    best = np.argmax(similarity, axis=1)
    nearest = 1.0 - np.clip(similarity[np.arange(len(q)), best], -1.0, 1.0)
    anchored = 1.0 - np.clip(np.einsum("ij,ij->i", q, normalized_bank[anchors]), -1.0, 1.0)
    return nearest, anchored


def wmean(values, weights):
    return float(np.sum(np.asarray(values, dtype=np.float64)*weights) / np.sum(weights))


def macro(rows, value):
    by_class = {}
    for row in rows:
        by_class.setdefault(row["class_name"], []).append(value(row))
    per_class = {c: float(np.mean(v)) for c, v in sorted(by_class.items())}
    return (float(np.mean(list(per_class.values()))) if per_class else None), per_class


def interval(values, labels, gates):
    if not values:
        return {"class_macro": None, "per_class": {}, "confidence_interval": None}
    rng = np.random.default_rng(gates["bootstrap_seed"])
    distributions, means = [], {}
    for name in sorted(set(labels)):
        v = np.asarray([x for x, c in zip(values, labels) if c == name], dtype=np.float64)
        means[name] = float(v.mean())
        selections = rng.integers(0, len(v), size=(gates["bootstrap_replicates"], len(v)))
        distributions.append(v[selections].mean(axis=1))
    draws = np.asarray(distributions).mean(axis=0)
    tail = (1.0-gates["confidence"])/2
    return {"class_macro": float(np.mean(list(means.values()))), "per_class": means,
            "confidence_interval": np.quantile(draws, [tail, 1-tail]).tolist(),
            "bootstrap_values_sha256": hashlib.sha256(draws.astype("<f8").tobytes()).hexdigest()}


def audit_decision(synthetic, native, protocol, summary, checks):
    g = protocol["evaluation_gates"]
    ni = sorted(i for i, a in native.items() if a["checker"]["baseline_hit"]
                and a["checker"]["b_score"] > a["checker"]["tau"])
    si = sorted(i for i, a in synthetic.items()
                if a["checker"]["a_increment"] >= g["synthetic_increment_min"])
    nrows = [native[i]["checker"] for i in ni]
    normal_count = sum(native[i]["normal_source"]["b_score"] <= native[i]["normal_source"]["tau"] for i in ni)
    adequate = normal_count/len(ni) if ni else None
    classes = [r["class_name"] for r in nrows]
    support = {
        "native_valid_count": len(native) >= g["min_valid_native"],
        "native_eligible_count": len(ni) >= g["min_eligible_native"],
        "native_eligible_classes": len(set(classes)) >= g["min_native_classes"],
        "normal_source_operational_adequacy": adequate is not None and adequate >= g["min_normal_control_fraction"],
        "synthetic_eligible_count": len(si) >= g["min_synthetic_eligible"],
    }
    drop, _ = macro(nrows, lambda r: int(r["drop_ratio"] >= g["native_drop_threshold"]))
    losses = sum(r["baseline_hit"] and not r["modified_hit"] for r in nrows)
    excess = {}
    for other in ("normal_source", "noise"):
        values = [int(native[i]["checker"]["drop_ratio"] >= g["native_drop_threshold"])
                  - int(native[i][other]["drop_ratio"] >= g["native_drop_threshold"]) for i in ni]
        excess[other] = interval(values, classes, g)
    encoder = {kind: interval([synthetic[i][kind]["encoder_gap"] for i in si],
                              [synthetic[i][kind]["class_name"] for i in si], g) for kind in ARMS}
    e, c = excess["normal_source"], encoder["checker"]
    positive = sum(v > 0 for v in c["per_class"].values())
    effects = {
        "native_checker_drop_fraction": drop is not None and drop >= g["native_drop_fraction_min"],
        "native_checker_hit_losses": losses >= g["min_hit_losses"],
        "native_excess_drop_fraction": e["class_macro"] is not None and e["class_macro"] >= g["native_excess_min"],
        "native_excess_ci_positive": e["confidence_interval"] is not None and e["confidence_interval"][0] > 0,
        "synthetic_encoder_gap": c["class_macro"] is not None and c["class_macro"] >= g["encoder_gap_min"],
        "synthetic_encoder_ci_positive": c["confidence_interval"] is not None and c["confidence_interval"][0] > 0,
        "synthetic_positive_classes": positive >= g["min_positive_encoder_classes"],
    }
    decision = "INCONCLUSIVE" if not all(support.values()) else (
        "SUPPORT_NATIVE_A_REMOTE_SYNTHETIC_B_INTERFERENCE" if all(effects.values()) else "NO_GO")
    checks.require(support == summary["support_gates"], "Support gate mismatch")
    checks.require(effects == summary["effect_gates"], "Effect gate mismatch")
    checks.require(decision == summary["status"], "Final decision mismatch")
    checks.require(ni == summary["native"]["eligible_ids"], "Native eligibility mismatch")
    checks.require(si == summary["synthetic"]["eligible_ids"], "Synthetic eligibility mismatch")
    checks.require(losses == summary["native"]["eligible"]["arms"]["checker"]["hit_losses"], "Hit-loss count mismatch")
    checks.require(drop == summary["native"]["eligible"]["arms"]["checker"]["drop_fraction"]["class_macro"], "Drop incidence mismatch")
    for ours, official in ((excess, summary["native"]["paired_checker_excess_drop_fraction"]),
                           (encoder, summary["synthetic"]["encoder_gap_bootstrap"])):
        for kind, stats in ours.items():
            for key, value in stats.items():
                checks.require(value == official[kind][key], f"Bootstrap or estimate mismatch: {kind}/{key}")
    return {"status": decision, "support_gates": support, "effect_gates": effects,
            "native_eligible": len(ni), "synthetic_eligible": len(si), "native_drop_class_macro": drop,
            "native_hit_losses": losses, "normal_control_fraction": adequate,
            "native_excess": excess, "synthetic_encoder": encoder}


def inspect_case(cache, bank, row_arms, tau, geometry, checks, image, synthetic, gt_weights=None):
    wa, wb = cache["weights_a"].astype(np.float64), cache["weights_b"].astype(np.float64)
    checks.require(wa.shape == wb.shape == (1024,) and np.all((wa >= 0) & (wa <= 1))
                   and np.all((wb >= 0) & (wb <= 1)) and wa.sum() > 0, "Invalid region weights: " + image)
    y0, x0, y1, x1 = geometry["b_box"]
    expected_b = np.zeros((32, 32)); expected_b[y0//14:y1//14, x0//14:x1//14] = 1
    checks.close(wb, expected_b.ravel(), "B region weights:"+image, atol=0, rtol=0)
    if synthetic:
        y0, x0, y1, x1 = geometry["a_box"]
        expected_a = np.zeros((32, 32)); expected_a[y0//14:y1//14, x0//14:x1//14] = 1
        checks.close(wa, expected_a.ravel(), "A region weights:"+image, atol=0, rtol=0)
        checks.require(np.count_nonzero(wa) == 4 and wa.sum() == 4, "Synthetic A is not four tokens: "+image)
    else:
        checks.close(wa.sum()*196, geometry["gt_positive_pixels"], "Native GT area:"+image, atol=1e-8, rtol=0)
        if gt_weights is not None:
            checks.close(wa, gt_weights, "Native decoded GT weights:"+image, atol=0, rtol=0)
    selected = np.flatnonzero((wa > 0) | (wb > 0))
    a, b = wa[selected], wb[selected]
    anchors = cache["anchors"][selected]
    checks.require(np.issubdtype(anchors.dtype, np.integer) and np.all((anchors >= 0) & (anchors < len(bank))), "Invalid anchors: "+image)
    def read(feature_key, score_key):
        scores, fixed = distances(cache[feature_key][selected], bank, anchors)
        checks.close(scores, cache[score_key][selected], "Float64 cached scores:"+image+"/"+score_key)
        return scores, fixed
    sa, fixed_a = read("fa", "sa")
    checks.close(sa, fixed_a, "Single-A anchor optimality:"+image)
    va = wmean(sa, a)
    ratio_tol = max(RATIO_ATOL, 4*RAW_ATOL/max(va, 1e-8))
    if synthetic:
        s0, fixed_0 = read("f0", "s0")
        f0, fa = cache["f0"][selected].astype(np.float64), cache["fa"][selected].astype(np.float64)
    for kind in ARMS:
        row = row_arms[kind]
        if synthetic:
            sb, fixed_b = read("fb_"+kind, "sb_"+kind)
            sab, fixed_ab = read("fab_"+kind, "sab_"+kind)
            fb, fab = cache["fb_"+kind][selected].astype(np.float64), cache["fab_"+kind][selected].astype(np.float64)
            sadd, fixed_add = distances(fa+fb-f0, bank, anchors)
            checks.close(sadd, cache["sadd_"+kind][selected], "Float64 additive scores:"+image+"/"+kind)
            v0, vb, vab, vadd = map(lambda v: wmean(v, a), (s0, sb, sab, sadd))
            delta, conditional = fa-f0, fab-fb
            projection = float(np.sum(a[:, None]*delta*conditional)/max(float(np.sum(a[:, None]*delta*delta)), 1e-15))
            expected = {"base_a_score": v0, "a_score": va, "b_a_score": vb,
                        "ab_a_score": vab, "additive_a_score": vadd, "a_increment": va-v0,
                        "interaction": vab-vb-va+v0, "fixed_a_score": wmean(fixed_a, a),
                        "fixed_base_a_score": wmean(fixed_0, a), "fixed_b_a_score": wmean(fixed_b, a),
                        "fixed_ab_a_score": wmean(fixed_ab, a), "fixed_additive_a_score": wmean(fixed_add, a),
                        "fixed_interaction": wmean(fixed_ab-fixed_b-fixed_a+fixed_0, a), "b_score": wmean(sb, b)}
            ratios = {"actual_drop": (va-vab)/max(va, 1e-15), "encoder_gap": (vadd-vab)/max(va, 1e-15), "feature_projection": projection}
        else:
            sab, fixed_ab = read("f_"+kind, "s_"+kind)
            vab = wmean(sab, a)
            expected = {"baseline_a_score": va, "modified_a_score": vab,
                        "fixed_modified_a_score": wmean(fixed_ab, a), "b_score": wmean(sab, b)}
            ratios = {"drop_ratio": (va-vab)/max(va, 1e-15)}
        for key, value in expected.items():
            checks.close(value, row[key], "Float64 scalar:"+image+"/"+kind+"/"+key)
        for key, value in ratios.items():
            checks.close(value, row[key], "Float64 ratio:"+image+"/"+kind+"/"+key,
                         atol=RATIO_ATOL if key == "feature_projection" else ratio_tol)
        checks.require(bool(np.any(sa[a > 0] > tau)) == row["baseline_hit"], "Baseline hit mismatch: "+image+"/"+kind)
        checks.require(bool(np.any(sab[a > 0] > tau)) == row["modified_hit"], "Modified hit mismatch: "+image+"/"+kind)
    return {"image": image, "role": "synthetic" if synthetic else "native", "A_tokens": int(np.count_nonzero(a)),
            "B_tokens": int(np.count_nonzero(b)), "recomputed_union_tokens": len(selected),
            "arms": list(ARMS), "native_weights_redecoded": gt_weights is not None,
            "ratio_absolute_tolerance": ratio_tol}


def audit(args):
    started = time.monotonic()
    run = args.run_dir.resolve()
    receipt_path, summary_path = run/"receipt.json", run/"summary.json"
    receipt, summary = read_json(receipt_path), read_json(summary_path)
    if receipt.get("status") != "COMPLETE" or summary.get("status") not in (
            "NO_GO", "INCONCLUSIVE", "SUPPORT_NATIVE_A_REMOTE_SYNTHETIC_B_INTERFERENCE"):
        raise RuntimeError("Main run and non-invalid evaluation must be complete before auditing")
    protocol, manifest = read_json(args.protocol), read_json(args.input_manifest)
    checks = Checks()
    files = {str(receipt_path): digest(receipt_path), str(summary_path): digest(summary_path)}
    for rel, expected in receipt["source_hashes"].items():
        path = ROOT/rel
        actual = digest(path); files[str(path)] = actual
        checks.require(actual == expected, "Recorded source hash: "+rel)
        frozen = subprocess.check_output(["git", "show", f"{receipt['source_commit']}:{rel}"], cwd=ROOT)
        checks.require(hashlib.sha256(frozen).hexdigest() == expected, "Frozen-commit source hash: "+rel)
    for key, path in (("protocol_sha256", args.protocol), ("input_manifest_sha256", args.input_manifest)):
        checks.require(receipt[key] == digest(path), "Explicit source binding: "+key)
    for key in ("source_manifest", "selection_script"):
        path = ROOT/manifest[key]
        actual = digest(path); files[str(path)] = actual
        checks.require(actual == manifest[key+"_sha256"], "Preparation source binding: "+key)
    for key, path in (("protocol", args.protocol), ("input_manifest", args.input_manifest),
                      ("receipt", receipt_path), ("evaluator", ROOT/"scripts/research/evaluate_defect_composition.py")):
        checks.require(summary["source_hashes"][key] == digest(path), "Summary source binding: "+key)
    checks.require(receipt["source_validation_passed"] and receipt["pixel_integrity_passed"]
                   and not summary["invalid_reasons"], "Producer/evaluator validity flags")
    if args.asset_root:
        weight_path = args.asset_root/"weights/dinov2_vits14_pretrain.pth"
        checks.require(digest(weight_path) == receipt["weights_sha256"] == protocol["model"]["weights_sha256"], "Model weight hash")
        source = args.asset_root/"third_party/dinov2"
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=source, text=True)
        checks.require(rev == receipt["dinov2_source_commit"] == protocol["model"]["source_commit"] and not dirty, "Model source identity")
    for name, expected in receipt["result_hashes"].items():
        path = run/name; actual = digest(path); files[str(path)] = actual
        checks.require(actual == expected == summary["result_hashes"][name], "Result hash: "+name)
    cache_dir = (args.cache_dir or Path(receipt["cache_dir"])).resolve()
    recorded = {item["name"] for item in receipt["cache_files"]}
    checks.require(len(recorded) == len(receipt["cache_files"]), "Duplicate cache identities")
    checks.require(recorded == {p.name for p in cache_dir.glob("*.npz")}, "Cache directory identity set")
    total_bytes = 0
    for item in receipt["cache_files"]:
        path = cache_dir/item["name"]; actual = digest(path); files[str(path)] = actual
        checks.require(actual == item["sha256"] and path.stat().st_size == item["bytes"], "Cache hash/size: "+item["name"])
        total_bytes += path.stat().st_size
    checks.require(total_bytes == receipt["feature_cache_bytes"] <= protocol["budget"]["feature_cache_bytes_max"], "Cache byte budget")
    tables = {"synthetic_background": read_table(run/"synthetic.csv"), "native_anomaly": read_table(run/"native.csv")}
    samples = manifest["samples"]
    by_id = {s["image"]: s for s in samples}
    checks.require(len(samples) == len(by_id) == 120 and len({s["image_sha256"] for s in samples}) == 120, "120 disjoint image identities and hashes")
    checks.require(dict(Counter(s["role"] for s in samples)) == protocol["roles"], "Role counts")
    invalid_ids = [item["image"] for item in receipt["invalid_native"]]
    checks.require(len(invalid_ids) == len(set(invalid_ids)), "Invalid native IDs unique")
    for role, table in tables.items():
        expected = {s["image"] for s in samples if s["role"] == role}
        excluded = set(invalid_ids) if role == "native_anomaly" else set()
        checks.require(len(expected) == 24 and not (set(table)&excluded) and set(table)|excluded == expected, "Complete paired cohort: "+role)
        for image, arms in table.items():
            for arm in arms.values():
                checks.require(arm["class_name"] == by_id[image]["class_name"] and arm["pixel_integrity"]
                               and by_id[image]["exposure"] == "old_six_development", "Row identity/protection: "+image)
                checks.require(arm["baseline_hit"] == arms["checker"]["baseline_hit"] and arm["tau"] == arms["checker"]["tau"], "Paired hit/tau: "+image)
                baseline_key = "a_score" if role == "synthetic_background" else "baseline_a_score"
                checks.require(arm[baseline_key] == arms["checker"][baseline_key], "Paired baseline score: "+image)
                if role == "synthetic_background":
                    vals = {"a_increment": arm["a_score"]-arm["base_a_score"],
                            "interaction": arm["ab_a_score"]-arm["b_a_score"]-arm["a_score"]+arm["base_a_score"],
                            "actual_drop": (arm["a_score"]-arm["ab_a_score"])/max(arm["a_score"], 1e-15),
                            "encoder_gap": (arm["additive_a_score"]-arm["ab_a_score"])/max(arm["a_score"], 1e-15)}
                else:
                    vals = {"drop_ratio": (arm["baseline_a_score"]-arm["modified_a_score"])/max(arm["baseline_a_score"], 1e-15)}
                for key, value in vals.items():
                    checks.close(value, arm[key], "Full-table algebra:"+image+"/"+arm["kind"]+"/"+key, atol=1e-12, rtol=0)
    checks.require(receipt["forwards"] == 24+48+24*8+4*len(tables["native_anomaly"]), "Forward accounting")
    checks.require(receipt["forwards"] <= protocol["budget"]["main_forward_max"] and receipt["elapsed_seconds"] <= protocol["budget"]["main_wall_seconds"]
                   and receipt["training_updates"] == 0 and receipt["device"] == "cpu", "Execution budget and device")
    archive = tarfile.open(args.archive, "r:") if args.archive else None
    verified_input_members = 0
    try:
        if archive:
            for sample in samples:
                for field in ("image", "mask"):
                    if sample.get(field):
                        raw = archive.extractfile(sample[field]).read()
                        checks.require(hashlib.sha256(raw).hexdigest() == sample[field+"_sha256"], "Archived input hash: "+sample[field])
                        verified_input_members += 1
        sampled, thresholds = [], {}
        geometries = {g["image"]: g for g in receipt["geometries"]}
        expected_caches = set()
        for category in protocol["classes"]:
            expected_caches.add(category+"_bank.npz")
            with np.load(cache_dir/(category+"_bank.npz"), allow_pickle=False) as data:
                raw_bank = data["bank"]
                checks.require(raw_bank.shape == (4096, 384), "Bank dimensions: "+category)
                bank = unit_rows(raw_bank)
            maps = []
            for j in range(8):
                name = f"{category}_cal_{j}.npz"; expected_caches.add(name)
                with np.load(cache_dir/name, allow_pickle=False) as data:
                    scores = data["scores"]
                    checks.require(scores.shape == (1024,) and np.isfinite(scores).all(), "Calibration score map: "+name)
                    maps.extend(scores.tolist())
            # Direct linear interpolation of the sorted order statistics.
            ordered = np.sort(np.asarray(maps, dtype=np.float64)); rank = .995*(len(ordered)-1)
            low = int(np.floor(rank)); tau = float(ordered[low]+(rank-low)*(ordered[min(low+1, len(ordered)-1)]-ordered[low]))
            thresholds[category] = tau
            checks.close(tau, receipt["thresholds"][category], "Recomputed tau:"+category, atol=1e-14, rtol=0)
            for role, suffix in (("synthetic_background", "synthetic"), ("native_anomaly", "native")):
                cohort = [s for s in samples if s["class_name"] == category and s["role"] == role]
                inspected = False
                for j, sample in enumerate(cohort):
                    image = sample["image"]
                    if image not in tables[role]:
                        continue
                    name = f"{category}_{suffix}_{j}.npz"; expected_caches.add(name)
                    for row in tables[role][image].values():
                        checks.close(tau, row["tau"], "CSV tau:"+image, atol=1e-14, rtol=0)
                    if inspected:
                        continue
                    inspected = True
                    gt = None
                    if role == "native_anomaly" and archive:
                        from PIL import Image
                        with Image.open(io.BytesIO(archive.extractfile(sample["mask"]).read())) as im:
                            mask = np.asarray(im.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
                        gt = np.array([mask[y:y+14, x:x+14].sum()/196.0
                                       for y in range(0, 448, 14) for x in range(0, 448, 14)])
                    with np.load(cache_dir/name, allow_pickle=False) as data:
                        sampled.append(inspect_case(data, bank, tables[role][image], tau, geometries[image], checks,
                                                    image, role == "synthetic_background", gt))
        checks.require(recorded == expected_caches, "Expected role/case cache identity set")
    finally:
        if archive:
            archive.close()
    decision = audit_decision(tables["synthetic_background"], tables["native_anomaly"], protocol, summary, checks)
    for path, before in files.items():
        checks.require(digest(path) == before, "File changed during audit: "+path)
    return {"schema": "defect-composition-independent-audit-v1", "status": "PASS" if not checks.failures else "FAIL",
            "checks": checks.count, "failures": checks.failures, "max_absolute_errors": checks.largest_errors,
            "auditor_sha256": digest(__file__), "numpy": np.__version__, "elapsed_seconds": time.monotonic()-started,
            "source_commit": receipt["source_commit"], "verified_file_hashes": files,
            "verified_cache_files": len(recorded), "verified_input_members": verified_input_members,
            "weights_and_model_source_rechecked": bool(args.asset_root), "threshold_maps_reused": 48,
            "thresholds_recomputed": thresholds, "sampled_feature_readout_cases": sampled,
            "independent_decision": decision, "tolerances": {"raw_atol": RAW_ATOL, "ratio_atol_floor": RATIO_ATOL,
                "ratio_atol_rule": "max(3e-4,4*3e-6/max(single_A_score,1e-8))", "rtol": 2e-5},
            "scope": ["All recorded source/result/cache hashes; optional original-input/model hash verification as reported.",
                      "All 48 cached calibration score maps reaggregated; their model features were not re-extracted.",
                      "Float64 NN/fixed-anchor/additive readouts on A/B region tokens of at most 12 deterministic cases.",
                      "All scalar CSV identities/algebra and frozen decision gates/paired bootstrap independently recomputed.",
                      "No model forwards, training, new data, new scientific conditions, or full-matrix forward reproduction.",
                      "Native GT weights independently redecoded only when --archive is supplied; otherwise cached weights and recorded area are checked."]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path)
    ap.add_argument("--protocol", type=Path, default=DEFAULT/"protocol.json")
    ap.add_argument("--input-manifest", type=Path, default=DEFAULT/"input_manifest.json")
    ap.add_argument("--asset-root", type=Path)
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    output = args.out or args.run_dir/"audit.json"
    if output.exists():
        raise FileExistsError("Refusing to overwrite an audit receipt")
    report = audit(args)
    report["command"] = [sys.executable, *sys.argv]
    with output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": report["status"], "checks": report["checks"], "failures": report["failures"],
                      "sampled_cases": len(report["sampled_feature_readout_cases"])}), flush=True)
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
