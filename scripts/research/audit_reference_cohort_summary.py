#!/usr/bin/env python3
"""Independent, standard-library audit of full-cohort summary tables.

Requires a PASS from audit_reference_cohort.py for the same inputs. Recomputes
all summary cells from audited per-arm/component scalars, with decisions made
again from scores/peaks and fixed thresholds. Never imports a producer, opens
an image/NPZ, fits a parameter, or runs a model. Output is new-only.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

STRATA = ("ALL", "PRIOR125_IMAGE_EXPOSED", "OTHER_DEVELOPMENT",
          "PRIOR125_EXACT_CASE", "NOT_PRIOR125_EXACT_CASE", "FOCUS5")
TAXONOMY = {(True, True): "SINGLE_SUFFICIENT_AND_DELETION_RESTORES",
            (True, False): "SINGLE_SUFFICIENT_BUT_OTHER_SUPPORT_MAINTAINS",
            (False, True): "JOINT_EFFECT_WITH_DELETION_RESTORATION",
            (False, False): "NO_SINGLE_HIT_CHANGE"}
AREA = 448 ** 2
TEXT = {"key", "image", "class_name", "arm", "transition", "reference", "focal_reference"}
INPUTS = ("arm_metrics", "component_metrics", "identity_effects", "normal_costs")
TABLE_KEYS = {
    "arm_summary": ("class_name", "seed", "stratum", "tau_origin", "eta_origin", "arm"),
    "paired_summary": ("class_name", "seed", "stratum", "tau_origin", "eta_origin", "before", "after"),
    "identity_summary": ("class_name", "seed", "stratum", "threshold_origin", "reference_index"),
    "normal_cost_summary": ("class_name", "seed", "stratum", "threshold_origin", "reference_index"),
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def decode(name, value):
    if value == "":
        return None
    if name in TEXT:
        return value
    if value in ("True", "False"):
        return value == "True"
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return [{k: decode(k, v) for k, v in row.items()} for row in csv.DictReader(stream)]


def index(rows, fields):
    result = {tuple(r[f] for f in fields): r for r in rows}
    need(len(result) == len(rows), "Duplicate identities: " + repr(fields))
    return result


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def fraction(n, d):
    return n / d if d else None


class Check:
    def __init__(self):
        self.counts, self.errors = Counter(), defaultdict(float)

    def equal(self, observed, expected, scope):
        if isinstance(expected, dict):
            need(isinstance(observed, dict) and set(observed) == set(expected), scope + ": field set differs")
            for k in expected:
                self.equal(observed[k], expected[k], scope + "." + k)
            return
        if isinstance(expected, list):
            need(isinstance(observed, list) and len(observed) == len(expected), scope + ": list differs")
            for a, b in zip(observed, expected):
                self.equal(a, b, scope)
            return
        if isinstance(expected, float):
            need(isinstance(observed, (float, int)) and not isinstance(observed, bool), scope + ": expected numeric")
            err = abs(observed - expected)
            need(math.isfinite(observed) and math.isfinite(expected) and err <= 1e-12,
                 scope + f": absolute error {err!r}")
            self.errors[scope] = max(self.errors[scope], err)
        else:
            need(type(observed) is type(expected) and observed == expected,
                 scope + f": {observed!r} != {expected!r}")
        self.counts[scope] += 1

    def table(self, observed, expected, fields, name):
        left, right = index(observed, fields), index(expected, fields)
        need(set(left) == set(right), name + ": row identity set differs")
        for key in right:
            self.equal(left[key], right[key], name)


def counts(cases):
    labels = Counter(c["label"] for c in cases)
    return {"records": len(cases), "unique_images": len({(c["class_name"], c["image"]) for c in cases}),
            "anomaly_records": labels[1], "normal_records": labels[0]}


def memberships(cases, prior, focus):
    images = {(c["class_name"], c["image"]) for c in prior}
    exact = {(c["class_name"], c["image"], c["seed"]) for c in prior}
    buckets = {s: [] for s in STRATA}
    for c in cases:
        old_image = (c["class_name"], c["image"]) in images
        old_case = (c["class_name"], c["image"], c["seed"]) in exact
        for s in ("ALL", STRATA[1] if old_image else STRATA[2], STRATA[3] if old_case else STRATA[4]):
            buckets[s].append(c)
        if c["key"] in focus:
            buckets["FOCUS5"].append(c)
    return buckets


def state(case, row, components, tau, eta, scale):
    """Ignore saved booleans; independently derive strict decisions/boundaries."""
    a = bool(case["label"])
    threshold, level = case[f"threshold{tau}"], case[f"map_threshold{eta}"]
    hit = row["gt_peak"] > level if a else False
    area = sum(z["pixels"] for z in components)
    need(area == row["gt_pixels"] and bool(area) == a, "GT/component support mismatch")
    cp = {z["component"]: {"hit": z["peak"] > level, "coverage": z[f"coverage{eta}"], "pixels": z["pixels"]}
          for z in components}
    need(len(cp) == len(components), "Duplicate component")
    coverage = fraction(math.fsum(z["coverage"] * z["pixels"] for z in cp.values()), area)
    return {"label": case["label"], "image": case["image"], "score": row["score"],
            "alarm": row["score"] > threshold, "hit": hit, "coverage": coverage,
            "gt_mean": row["gt_mean"], "gt_pixels": area,
            "image_boundary": abs(row["score"] - threshold) <= scale,
            "gt_boundary": abs(row["gt_peak"] - level) <= scale if a else None,
            "normal_area": row[f"positive_pixels{eta}"] if not a else None, "parts": cp}


def summarize_arm(cases, name, states):
    rows = [states[c["key"], name] for c in cases]
    a, n = [r for r in rows if r["label"]], [r for r in rows if not r["label"]]
    cm = Counter((r["label"], r["alarm"]) for r in rows)
    parts = [p for r in a for p in r["parts"].values()]
    area = math.fsum(r["coverage"] * r["gt_pixels"] for r in a)
    return {**counts(cases), "arm": name, "TP": cm[1, True], "FN": cm[1, False],
            "FP": cm[0, True], "TN": cm[0, False], "image_recall": fraction(cm[1, True], len(a)),
            "normal_FPR": fraction(cm[0, True], len(n)),
            "normal_map_positive_pixels_mean": mean(r["normal_area"] for r in n),
            "normal_map_positive_fraction_mean": mean(r["normal_area"] / AREA for r in n),
            "gt_records": len(a), "gt_negative_records": len(n), "component_count": len(parts),
            "GT_hit_count": sum(r["hit"] for r in a) if a else None,
            "gated_GT_hit_count": sum(r["hit"] and r["alarm"] for r in a) if a else None,
            "GT_coverage_macro": mean(r["coverage"] for r in a),
            "GT_coverage_pixel_weighted": fraction(area, sum(r["gt_pixels"] for r in a)),
            "component_hit_count": sum(r["hit"] for r in parts) if parts else None,
            "component_coverage_macro": mean(r["coverage"] for r in parts),
            "GT_mean_macro": mean(r["gt_mean"] for r in a),
            "image_boundary_count": sum(r["image_boundary"] for r in rows),
            "GT_boundary_count": sum(r["gt_boundary"] for r in a) if a else None}


def summarize_pair(cases, before, after, states):
    pairs = [(states[c["key"], before], states[c["key"], after]) for c in cases]
    a, n = [(b, z) for b, z in pairs if b["label"]], [(b, z) for b, z in pairs if not b["label"]]
    transitions = Counter((b["label"], b["alarm"], z["alarm"]) for b, z in pairs)
    result = {**counts(cases), "before": before, "after": after}
    for label, names in ((0, ("TN", "FP")), (1, ("FN", "TP"))):
        for old in (False, True):
            for new in (False, True):
                result[names[old] + "_to_" + names[new]] = transitions[label, old, new]
    deltas = [z["normal_area"] - b["normal_area"] for b, z in n]
    result.update(normal_map_positive_pixels_delta_mean=mean(deltas),
                  normal_map_positive_fraction_delta_mean=mean(x / AREA for x in deltas),
                  normal_map_area_increase_records=sum(x > 0 for x in deltas) if n else None,
                  normal_map_area_decrease_records=sum(x < 0 for x in deltas) if n else None,
                  normal_map_area_unchanged_records=sum(x == 0 for x in deltas) if n else None,
                  GT_records=len(a), normal_GT_metrics="NOT_DEFINED",
                  score_delta_mean=mean(z["score"] - b["score"] for b, z in pairs),
                  GT_coverage_delta_macro=mean(z["coverage"] - b["coverage"] for b, z in a),
                  GT_mean_delta_macro=mean(z["gt_mean"] - b["gt_mean"] for b, z in a),
                  image_FN_to_TP_without_GT_hit=sum(not b["alarm"] and z["alarm"] and not z["hit"] for b, z in a) if a else None,
                  image_FN_to_TP_with_GT_hit=sum(not b["alarm"] and z["alarm"] and z["hit"] for b, z in a) if a else None)
    for mode in ("raw", "gated"):
        changed = Counter()
        clear = Counter()
        for b, z in a:
            old = b["hit"] and (mode == "raw" or b["alarm"])
            new = z["hit"] and (mode == "raw" or z["alarm"])
            action = "gain" if new and not old else "loss" if old and not new else "unchanged"
            changed[action] += 1
            away = not (b["gt_boundary"] or z["gt_boundary"])
            if mode == "gated":
                away = away and not (b["image_boundary"] or z["image_boundary"])
            clear[action] += int(away)
        for action in ("gain", "loss"):
            result[f"{mode}_GT_hit_{action}"] = changed[action] if a else None
            result[f"{mode}_GT_hit_{action}_clear_at_scale"] = clear[action] if a else None
    component_pairs = []
    for b, z in a:
        need(set(b["parts"]) == set(z["parts"]), "Paired component identities differ")
        for k in b["parts"]:
            need(b["parts"][k]["pixels"] == z["parts"][k]["pixels"], "Paired component areas differ")
            component_pairs.append((b["parts"][k], z["parts"][k]))
    result.update(component_count=len(component_pairs),
                  component_hit_gain=sum(not b["hit"] and z["hit"] for b, z in component_pairs) if component_pairs else None,
                  component_hit_loss=sum(b["hit"] and not z["hit"] for b, z in component_pairs) if component_pairs else None,
                  component_coverage_delta_macro=mean(z["coverage"] - b["coverage"] for b, z in component_pairs))
    return result


def comparisons(focal):
    yield "endpoint", "K4", "K8", None, "baseline"
    for i in range(4, 8):
        role = "focal" if i == focal else "control"
        yield "addition", "K4", f"K5_add_{i}", i, role
        yield "removal", "K8", f"K7_remove_{i}", i, role
    for i in sorted(set(range(4, 8)) - {focal}):
        yield "same_capacity_K5", f"K5_add_{i}", f"K5_add_{focal}", i, "focal_vs_control"
        yield "same_capacity_K7", f"K7_remove_{i}", f"K7_remove_{focal}", i, "focal_vs_control"


def derive(cases, prior, protocol, arm_rows, component_rows, cost_rows):
    cfg = protocol["cohort_summary"]
    arms = index(arm_rows, ("key", "arm"))
    costs = index(cost_rows, ("class_name", "seed", "reference_index", "threshold_origin"))
    parts = defaultdict(list)
    for row in component_rows:
        parts[row["key"], row["arm"]].append(row)
    names = [a["name"] for a in protocol["arms"]]
    required = {"K4", "K8"} | {f"K{capacity}_{operation}_{i}" for capacity, operation in ((5, "add"), (7, "remove")) for i in range(4, 8)}
    need(set(names) == required and len(names) == 10, "All ten arms required")
    need(set(arms) == {(c["key"], n) for c in cases for n in names}, "Per-arm case set differs")
    result = {name: [] for name in TABLE_KEYS}
    scopes = []
    by_group = defaultdict(list)
    for c in cases:
        by_group[c["class_name"], c["seed"]].append(c)
    groups = {(g["class_name"], g["seed"]): g for g in cfg["groups"]}
    need(len(groups) == len(cfg["groups"]) and set(by_group) == set(groups), "Group identities differ")
    for (cls, seed), cs in sorted(by_group.items()):
        g = groups[cls, seed]
        focal, refs = g["focal_index"], cs[0]["references"]
        need(focal in range(4, 8) and refs[focal] == g["focal_reference"], "Focal reference differs")
        need(sum(c["label"] == 1 for c in cs) == g["expected_anomalous"] and
             sum(c["label"] == 0 for c in cs) == g["expected_normal"], "Group denominator differs")
        for field in ("references", "threshold4", "threshold8", "map_threshold4", "map_threshold8"):
            need(all(c[field] == cs[0][field] for c in cs), "Group reference/threshold mismatch")
        selections = memberships(cs, prior, set(protocol["focus_keys"]))
        for stratum, subset in selections.items():
            base = dict(class_name=cls, seed=seed, stratum=stratum, focal_index=focal, focal_reference=refs[focal])
            scopes.append({**base, **counts(subset)})
            for tau in (4, 8):
                for eta in (4, 8):
                    states = {(c["key"], name): state(c, arms[c["key"], name], parts[c["key"], name], tau, eta,
                                                      protocol["numerical"]["sensitivity_scale"])
                              for c in subset for name in names}
                    meta = {**base, "tau_origin": tau, "eta_origin": eta, "tau": cs[0][f"threshold{tau}"],
                            "eta": cs[0][f"map_threshold{eta}"],
                            "threshold_pair_role": "PRIMARY_MATCHED" if tau == eta else "AUXILIARY_CROSS"}
                    for name in names:
                        role = "baseline" if name in ("K4", "K8") else "focal" if int(name.rsplit("_", 1)[1]) == focal else "control"
                        result["arm_summary"].append({**meta, "reference_role": role, **summarize_arm(subset, name, states)})
                    for kind, before, after, i, role in comparisons(focal):
                        result["paired_summary"].append({**meta, "comparison": kind, "compared_reference_index": i,
                            "compared_reference": refs[i] if i is not None else None, "reference_role": role,
                            **summarize_pair(subset, before, after, states)})
                    if tau != eta:
                        continue
                    for i in range(4, 8):
                        m = {**base, "reference_index": i, "reference": refs[i], "threshold_origin": tau,
                             "reference_role": "focal" if i == focal else "control"}
                        positive = [c for c in subset if c["label"]]
                        normal = [c for c in subset if not c["label"]]
                        tally = Counter()
                        changes = Counter()
                        for c in subset:
                            k4, k8, add, remove = [states[c["key"], name] for name in ("K4", "K8", f"K5_add_{i}", f"K7_remove_{i}")]
                            if c["label"]:
                                eligible = k4["hit"] and not k8["hit"]
                                lost, restored = k4["hit"] and not add["hit"], not k8["hit"] and remove["hit"]
                                tally["gt_eligible"] += int(eligible)
                                tally["addition_GT_loss"] += int(lost)
                                tally["removal_GT_restore"] += int(restored)
                                tally[TAXONOMY[lost, restored] if eligible else "NOT_ELIGIBLE"] += 1
                            else:
                                changes["add", int(add["alarm"]) - int(k4["alarm"])] += 1
                                changes["remove", int(remove["alarm"]) - int(k8["alarm"])] += 1
                        fields = ("gt_eligible", "addition_GT_loss", "removal_GT_restore", *TAXONOMY.values(), "NOT_ELIGIBLE")
                        result["identity_summary"].append({**m, "anomaly_records": len(positive), "normal_records": len(normal),
                            **{k: tally[k] if positive else None for k in fields}})
                        cost = {**m, "normal_records": len(normal), "normal_images": len({c["image"] for c in normal}),
                            "denominator_status": "COMPLETE_PROTOCOL_STRATUM" if normal else "UNKNOWN_NO_NORMALS",
                            "frozen_producer_cost_status": costs[cls, seed, i, tau]["cost_status"]}
                        for mode in ("add", "remove"):
                            for suffix, delta in (("increases", 1), ("decreases", -1), ("unchanged", 0)):
                                cost[f"{mode}_alarm_{suffix}"] = changes[mode, delta] if normal else None
                        result["normal_cost_summary"].append(cost)
    return result, scopes


def audit(args):
    start = time.monotonic()
    p, bundle, prior = load(args.protocol), load(args.bundle), load(args.prior_bundle)
    receipt, summary, array = load(args.results / "summary.json"), load(args.summary_dir / "summary.json"), load(args.array_audit)
    check = Check()
    need(bundle["status"] == prior["status"] == array["status"] == "PASS", "Input/array audit is not PASS")
    need(receipt["status"] == summary["status"] == "COMPLETE", "Results/summaries incomplete")
    hashes = {"protocol_sha256": digest(args.protocol), "bundle_sha256": digest(args.bundle),
              "prior_bundle_sha256": digest(args.prior_bundle), "producer_summary_sha256": digest(args.results / "summary.json")}
    need(hashes["bundle_sha256"] == p["bundle_sha256"] == receipt["bundle_sha256"], "Bundle binding mismatch")
    need(hashes["protocol_sha256"] == receipt["protocol_sha256"], "Producer protocol binding mismatch")
    need(hashes["prior_bundle_sha256"] == p["cohort_summary"]["prior_bundle_sha256"], "Exposure bundle binding mismatch")
    source_dir = args.root / "scripts" / "research"
    for filename, expected in (("intervene_reference_identity.py", p["source_sha256"]),
                               ("reference_rotation_geometry.py", p["geometry_source_sha256"]),
                               ("summarize_reference_cohort.py", p["cohort_summary"]["source_sha256"]),
                               ("audit_reference_cohort.py", array["audit_source_sha256"])):
        need(digest(source_dir / filename) == expected, "Source binding mismatch: " + filename)
    need(receipt["source_sha256"] == p["source_sha256"], "Producer source differs")
    for field, expected in {"protocol_sha256": hashes["protocol_sha256"], "bundle_sha256": hashes["bundle_sha256"],
                            "producer_sha256": p["source_sha256"], "geometry_source_sha256": p["geometry_source_sha256"],
                            "result_summary_sha256": hashes["producer_summary_sha256"]}.items():
        need(array[field] == expected, "Array audit bound to different inputs: " + field)
    tables, input_hashes = {}, {}
    for name in INPUTS:
        path = args.results / (name + ".csv")
        input_hashes[path.name] = digest(path)
        need(receipt["output_sha256"][path.name] == input_hashes[path.name], "Input CSV changed: " + name)
        tables[name] = read_csv(path)
    cases = bundle["cases"]
    need([c["key"] for c in cases] == p["case_keys"], "Case order differs")
    index(cases, ("key",)); index(cases, ("class_name", "image", "seed"))
    need(all(type(c["label"]) is int and c["label"] in (0, 1) for c in cases), "Invalid label")
    need(len(cases) == p["cohort_summary"]["expected_cases"] and counts(cases)["unique_images"] == p["cohort_summary"]["expected_unique_images"], "Cohort size mismatch")
    need(len(set(p["focus_keys"])) == len(p["focus_keys"]) and set(p["focus_keys"]) <= {c["key"] for c in cases}, "Focus set mismatch")
    need(all(c["label"] for c in cases if c["key"] in p["focus_keys"]), "Normal case in focus")
    expected, scopes = derive(cases, prior["cases"], p, tables["arm_metrics"], tables["component_metrics"], tables["normal_costs"])
    output_hashes, row_counts = {}, {}
    for name, fields in TABLE_KEYS.items():
        path = args.summary_dir / (name + ".csv")
        output_hashes[path.name] = digest(path)
        rows = read_csv(path)
        check.table(rows, expected[name], fields, name)
        row_counts[name] = len(rows)
    for field, value in {**hashes, "source_sha256": p["cohort_summary"]["source_sha256"],
                         "input_csv_sha256": input_hashes, "output_sha256": output_hashes,
                         "cohort": counts(cases), "groups": p["cohort_summary"]["groups"],
                         "model_forwards": 0, "fitting_updates": 0,
                         "max_output_bytes": p["cohort_summary"].get("max_output_bytes", p["budget"]["max_output_bytes"])}.items():
        check.equal(summary[field], value, "summary." + field)
    check.table(summary["scope_counts"], scopes, ("class_name", "seed", "stratum"), "summary.scope_counts")
    focus = [r for r in expected["paired_summary"] if r["reference_role"] == "focal" and r["tau_origin"] == r["eta_origin"] and
             r["stratum"] in ("ALL", "PRIOR125_IMAGE_EXPOSED", "OTHER_DEVELOPMENT", "FOCUS5")]
    check.table(summary["focal_primary_pairs"], focus, TABLE_KEYS["paired_summary"], "summary.focal_primary_pairs")
    need(sum(f.stat().st_size for f in args.summary_dir.iterdir() if f.is_file()) <= summary["max_output_bytes"], "Summary output byte cap exceeded")
    return {"status": "PASS", "utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": time.monotonic() - start,
            "command": sys.argv, "audit_source_sha256": digest(__file__), **hashes,
            "summary_sha256": digest(args.summary_dir / "summary.json"), "array_audit_sha256": digest(args.array_audit),
            "input_csv_sha256": input_hashes, "output_csv_sha256": output_hashes,
            "csv_rows": row_counts, "checked_values": dict(check.counts), "maximum_absolute_error": dict(check.errors),
            "cohort": counts(cases), "scope_counts": scopes, "model_forwards": 0, "fitting_updates": 0,
            "independence": "Same AI system, separate standard-library implementation; no producer/auditor imports. All summary cells checked, not a human review.",
            "scope": "Audited CSV scalars and components to all four summary CSVs and structured JSON totals; image/GT decisions rederived from scores/peaks and fixed thresholds.",
            "limitations": ["Raw arrays and feature computations are not replayed here; upstream array-audit PASS and exact input hashes are required.",
                            "Per-arm GT means, component coverages and normal positive-pixel counts come from the array-audited CSVs.",
                            "All cohorts are development; original-image and image-seed strata overlap. Repeated seed records are not independent replications.",
                            "This verifies accounting, not a deployable reference selector, causal generalization, or CVPR novelty."]}


def self_test():
    a = dict(key="a", class_name="c", image="same", seed=17, label=1, threshold4=.6, threshold8=.3,
             map_threshold4=.6, map_threshold8=.3)
    n = {**a, "key": "n", "image": "normal", "label": 0}
    other = {**a, "key": "other", "seed": 29}
    buckets = memberships([a, n, other], [other], {"a"})
    need([c["key"] for c in buckets["PRIOR125_IMAGE_EXPOSED"]] == ["a", "other"], "Cross-seed exposure fixture")
    need([c["key"] for c in buckets["PRIOR125_EXACT_CASE"]] == ["other"], "Exact exposure fixture")
    need([c["key"] for c in buckets["FOCUS5"]] == ["a"], "Focus exact-key fixture")
    for tau in (4, 8):
        for eta in (4, 8):
            states = {}
            for c in (a, n):
                for name, score, pixels in (("K8", .4, 100), ("K7_remove_5", .7, 300)):
                    parts = [dict(component=1, pixels=10, peak=score, coverage4=float(score > .6), coverage8=1.)] if c["label"] else []
                    row = dict(score=score, gt_peak=score if c["label"] else None, gt_pixels=10 if c["label"] else 0,
                               gt_mean=score if c["label"] else None, positive_pixels4=pixels, positive_pixels8=pixels)
                    states[c["key"], name] = state(c, row, parts, tau, eta, 2e-5)
            r = summarize_pair([a, n], "K8", "K7_remove_5", states)
            need(r["FN_to_TP"] == r["TN_to_FP"] == int(tau == 4), "Independent image threshold fixture")
            need(r["raw_GT_hit_gain"] == int(eta == 4), "Independent local threshold fixture")
            need(r["gated_GT_hit_gain"] == int(tau == 4 or eta == 4), "Cross-threshold gated fixture")
            need(r["normal_map_positive_pixels_delta_mean"] == 200 and r["normal_map_area_increase_records"] == 1, "Normal area fixture")
            reverse = summarize_pair([a, n], "K7_remove_5", "K8", states)
            need(reverse["TP_to_FN"] == r["FN_to_TP"] and reverse["FP_to_TN"] == r["TN_to_FP"] and
                 reverse["raw_GT_hit_loss"] == r["raw_GT_hit_gain"] and reverse["normal_map_positive_pixels_delta_mean"] == -200, "Pair direction fixture")
            need(summarize_pair([n], "K8", "K7_remove_5", states)["raw_GT_hit_gain"] is None, "Normal GT NA fixture")
            need(summarize_arm([a], "K8", states)["normal_FPR"] is None, "No-normal NA fixture")
    need(len(list(comparisons(5))) == 15 and sum(x[0] == "same_capacity_K7" for x in comparisons(5)) == 3, "All controls fixture")
    mixed_parts = [dict(component=1, pixels=10, peak=.8, coverage4=1., coverage8=1.),
                   dict(component=2, pixels=30, peak=.2, coverage4=0., coverage8=0.)]
    boundary_row = dict(score=.6, gt_peak=.8, gt_pixels=40, gt_mean=.1, positive_pixels4=10, positive_pixels8=10)
    mixed_state = state(a, boundary_row, mixed_parts, 4, 4, 2e-5)
    mixed = summarize_arm([a], "K4", {("a", "K4"): mixed_state})
    need(mixed["GT_coverage_macro"] == .25 and mixed["component_coverage_macro"] == .5,
         "Pixel-area weighting differs from component macro fixture")
    need(mixed["FN"] == 1 and mixed["GT_hit_count"] == 1 and mixed["image_boundary_count"] == 1,
         "Strict threshold and boundary fixture")
    check = Check()
    check.table([{"key": "a", "value": None}], [{"key": "a", "value": None}], ("key",), "fixture")
    for bad in ([{"key": "a", "value": 0}], [{"key": "a", "value": None}, {"key": "a", "value": None}]):
        try:
            check.table(bad, [{"key": "a", "value": None}], ("key",), "fixture")
        except ValueError:
            pass
        else:
            raise AssertionError("Incorrect/duplicate table accepted")
    return {"status": "PASS", "scientific_cases_opened": 0, "model_forwards": 0,
            "checks": ["cross-seed and exact exposure", "exact focus", "all four threshold combinations", "reverse effects", "normal area", "empty-denominator NA", "all controls", "component versus pixel weighting", "strict threshold and boundary", "mutation/duplicate rejection"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "protocol", "bundle", "prior-bundle", "results", "summary-dir", "array-audit", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test()))
        return
    need(all(getattr(args, name) is not None for name in ("root", "protocol", "bundle", "prior_bundle", "results", "summary_dir", "array_audit", "output")), "All paths required")
    need(not args.output.exists(), "Refusing existing audit output")
    result = audit(args)
    result["self_test"] = self_test()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("status", "csv_rows", "cohort", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
