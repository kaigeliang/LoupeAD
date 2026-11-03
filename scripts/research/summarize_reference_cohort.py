#!/usr/bin/env python3
"""Summarize sealed full-cohort reference interventions; no models or fitting.

All groups, references, arms, thresholds and exposure strata are predeclared.
Normal GT metrics are undefined. Original-image exposure carries across seeds;
OTHER_DEVELOPMENT is not a holdout. No best-arm selection is performed.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

STRATA = ("ALL", "PRIOR125_IMAGE_EXPOSED", "OTHER_DEVELOPMENT",
          "PRIOR125_EXACT_CASE", "NOT_PRIOR125_EXACT_CASE", "FOCUS5")
MAP_PIXELS = 448 * 448
TEXT = {"key", "image", "class_name", "arm", "transition", "reference", "focal_reference", "taxonomy", "cost_status"}
TAXONOMY = ("SINGLE_SUFFICIENT_AND_DELETION_RESTORES", "SINGLE_SUFFICIENT_BUT_OTHER_SUPPORT_MAINTAINS",
            "JOINT_EFFECT_WITH_DELETION_RESTORATION", "NO_SINGLE_HIT_CHANGE", "NOT_ELIGIBLE")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def parse(value, name):
    if value == "": return None
    if name in TEXT: return value
    if value in ("True", "False"): return value == "True"
    try: return json.loads(value)
    except json.JSONDecodeError: return value


def csv_rows(path):
    with Path(path).open(newline="") as stream:
        return [{k: parse(v, k) for k, v in r.items()} for r in csv.DictReader(stream)]


def unique(rows, fields):
    out = {tuple(r[k] for k in fields): r for r in rows}
    require(len(out) == len(rows), f"Duplicate keys {fields}")
    return out


def average(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def same(a, b):
    return a == b if a is None or b is None else math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)


def strata_cases(cases, prior, focus_keys=()):
    images = {(c["class_name"], c["image"]) for c in prior}
    exact = {(c["class_name"], c["image"], c["seed"]) for c in prior}
    exposed = lambda c: (c["class_name"], c["image"]) in images
    seen = lambda c: (c["class_name"], c["image"], c["seed"]) in exact
    return {"ALL": cases, "PRIOR125_IMAGE_EXPOSED": [c for c in cases if exposed(c)],
            "OTHER_DEVELOPMENT": [c for c in cases if not exposed(c)],
            "PRIOR125_EXACT_CASE": [c for c in cases if seen(c)],
            "NOT_PRIOR125_EXACT_CASE": [c for c in cases if not seen(c)],
            "FOCUS5": [c for c in cases if c["key"] in set(focus_keys)]}


def case_counts(cases):
    return dict(records=len(cases), unique_images=len({(c["class_name"], c["image"]) for c in cases}),
                anomaly_records=sum(c["label"] == 1 for c in cases), normal_records=sum(c["label"] == 0 for c in cases))


def load_inputs(protocol_path, bundle_path, result_path, prior_path):
    p, b, prior, s = read(protocol_path), read(bundle_path), read(prior_path), read(result_path / "summary.json")
    cfg = p["cohort_summary"]
    require(cfg["source_sha256"] == sha(__file__), "Summary source not sealed")
    require(b["status"] == prior["status"] == "PASS" and s["status"] == "COMPLETE", "Unsealed/incomplete inputs")
    require(sha(bundle_path) == p["bundle_sha256"] == s["bundle_sha256"], "Bundle hash mismatch")
    require(sha(prior_path) == cfg["prior_bundle_sha256"], "Prior exposure bundle hash mismatch")
    require(sha(protocol_path) == s["protocol_sha256"] and p["source_sha256"] == s["source_sha256"], "Producer/protocol hash mismatch")
    cases = b["cases"]
    require([c["key"] for c in cases] == p["case_keys"], "Case order differs from protocol")
    require(len(cases) == cfg["expected_cases"], "Unexpected cohort size")
    require(len({(c["class_name"], c["image"]) for c in cases}) == cfg["expected_unique_images"], "Unexpected unique-image count")
    unique(cases, ("key",)); unique(cases, ("class_name", "image", "seed"))
    focus = p["focus_keys"]
    require(len(focus) == len(set(focus)) and set(focus) <= {c["key"] for c in cases}, "Invalid focus keys")
    require(all(c["label"] == 1 for c in cases if c["key"] in focus), "Focus cases must be anomalous")
    groups = {(g["class_name"], g["seed"]): g for g in cfg["groups"]}
    require(len(groups) == len(cfg["groups"]) and set(groups) == {(c["class_name"], c["seed"]) for c in cases}, "Group mismatch")
    arm_specs = {a["name"]: a["members"] for a in p["arms"]}
    expected = {"K4": list(range(4)), "K8": list(range(8))}
    expected.update({f"K5_add_{i}": [0, 1, 2, 3, i] for i in range(4, 8)})
    expected.update({f"K7_remove_{i}": [j for j in range(8) if j != i] for i in range(4, 8)})
    require(arm_specs == expected, "Expected all ten unchanged arms")
    tables = {}
    for name in ("arm_metrics", "component_metrics", "identity_effects", "normal_costs"):
        path = result_path / (name + ".csv")
        require(sha(path) == s["output_sha256"][path.name], f"Output hash mismatch: {name}")
        tables[name] = csv_rows(path)
    arms = unique(tables["arm_metrics"], ("key", "arm"))
    effects = unique(tables["identity_effects"], ("key", "reference_index", "threshold_origin"))
    costs = unique(tables["normal_costs"], ("class_name", "seed", "reference_index", "threshold_origin"))
    require(len(arms) == len(cases) * 10 and len(effects) == len(cases) * 8, "Missing arm/effect records")
    require(len(costs) == len(groups) * 8, "Missing normal cost rows")
    parts = defaultdict(list)
    unique(tables["component_metrics"], ("key", "arm", "component"))
    for r in tables["component_metrics"]:
        require((r["key"], r["arm"]) in arms, "Component belongs to unknown case/arm")
        parts[r["key"], r["arm"]].append(r)
    for key in parts: parts[key].sort(key=lambda r: r["component"])
    for c in cases:
        require(c["label"] in (0, 1), "Invalid label")
        common_parts = None
        for arm, members in expected.items():
            r = arms[c["key"], arm]
            require(all(r[k] == c[k] for k in ("image", "class_name", "seed", "label", "transition")), "Arm metadata mismatch")
            require(r["members"] == members and r["k"] == len(members), "Arm members mismatch")
            require(bool(r["gt_pixels"]) == bool(c["label"]), "GT support/label mismatch in frozen producer")
            ps = parts[c["key"], arm]
            signature = [(z["component"], z["pixels"]) for z in ps]
            require(common_parts is None or common_parts == signature, "Component support changed between arms")
            common_parts = signature
            require(sum(z["pixels"] for z in ps) == r["gt_pixels"], "Component areas do not cover GT")
            for j in (4, 8):
                require(isinstance(r[f"positive_pixels{j}"], int) and 0 <= r[f"positive_pixels{j}"] <= MAP_PIXELS, "Invalid positive map area")
                require(r[f"image_alarm{j}"] == (r["score"] > c[f"threshold{j}"]), "Fixed image threshold mismatch")
                require(r[f"gt_hit{j}"] == any(z[f"hit{j}"] for z in ps), "GT/component hit mismatch")
                require(same(r[f"gt_coverage{j}"], ratio(sum(z[f"coverage{j}"] * z["pixels"] for z in ps), r["gt_pixels"])), "GT/component coverage mismatch")
        for i in range(4, 8):
            k4, k8, add, remove = [arms[c["key"], n] for n in ("K4", "K8", f"K5_add_{i}", f"K7_remove_{i}")]
            for j in (4, 8):
                e = effects[c["key"], i, j]
                require(e["reference"] == c["references"][i] and e["label"] == c["label"], "Effect identity mismatch")
                eligible = bool(c["label"] and k4[f"gt_hit{j}"] and not k8[f"gt_hit{j}"])
                require(e["gt_eligible"] == eligible, "Effect eligibility mismatch")
                for mode, before, after in (("add", k4, add), ("remove", k8, remove)):
                    require(same(e[f"{mode}_score_delta"], after["score"] - before["score"]), "Effect score delta mismatch")
                    require(e[f"{mode}_image_alarm_delta"] == int(after[f"image_alarm{j}"]) - int(before[f"image_alarm{j}"]), "Effect alarm mismatch")
        require(all((c["key"], n) in parts or not c["label"] for n in expected), "Missing components")
    for group, g in groups.items():
        require(g["focal_index"] in range(4, 8), "Focal index must be one of the four added references")
        cs = [c for c in cases if (c["class_name"], c["seed"]) == group]
        require(sum(not c["label"] for c in cs) == g["expected_normal"], "Group normal count mismatch")
        require(sum(bool(c["label"]) for c in cs) == g["expected_anomalous"], "Group anomalous count mismatch")
        require(cs[0]["references"][g["focal_index"]] == g["focal_reference"], "Focal reference identity mismatch")
        for name in ("references", "threshold4", "threshold8", "map_threshold4", "map_threshold8"):
            require(all(c[name] == cs[0][name] for c in cs), "Group references/thresholds vary")
        for i in range(4, 8):
            for j in (4, 8):
                row = costs[group[0], group[1], i, j]
                ns = [c for c in cs if not c["label"]]
                require(row["selected_normal_records"] == len(ns), "Frozen normal denominator mismatch")
                for mode in ("add", "remove"):
                    for name, value in (("increases", 1), ("decreases", -1), ("unchanged", 0)):
                        count = sum(effects[c["key"], i, j][mode + "_image_alarm_delta"] == value for c in ns) if ns else None
                        require(row[mode + "_alarm_" + name] == count, "Frozen normal costs disagree")
    return p, b, prior, s, groups, arms, parts, effects, costs


def arm_summary(cases, arm, tau, eta, arms, parts):
    rs = [arms[c["key"], arm] for c in cases]
    positive = [r for r in rs if r["label"]]
    comp = [z for c in cases for z in parts[c["key"], arm]]
    alarms = lambda r: r[f"image_alarm{tau}"]
    r = dict(case_counts(cases), arm=arm, TP=sum(alarms(x) for x in positive), FN=sum(not alarms(x) for x in positive),
             FP=sum(alarms(x) for x in rs if not x["label"]), TN=sum(not alarms(x) for x in rs if not x["label"]))
    r.update(image_recall=ratio(r["TP"], r["anomaly_records"]), normal_FPR=ratio(r["FP"], r["normal_records"]),
             normal_map_positive_pixels_mean=average([x[f"positive_pixels{eta}"] for x in rs if not x["label"]]),
             normal_map_positive_fraction_mean=average([x[f"positive_pixels{eta}"] / MAP_PIXELS for x in rs if not x["label"]]),
             gt_records=len(positive), gt_negative_records=r["normal_records"], component_count=len(comp),
             GT_hit_count=sum(x[f"gt_hit{eta}"] for x in positive) if positive else None,
             gated_GT_hit_count=sum(alarms(x) and x[f"gt_hit{eta}"] for x in positive) if positive else None,
             GT_coverage_macro=average([x[f"gt_coverage{eta}"] for x in positive]),
             GT_coverage_pixel_weighted=ratio(sum(x[f"gt_coverage{eta}"] * x["gt_pixels"] for x in positive), sum(x["gt_pixels"] for x in positive)),
             component_hit_count=sum(x[f"hit{eta}"] for x in comp) if comp else None,
             component_coverage_macro=average([x[f"coverage{eta}"] for x in comp]),
             GT_mean_macro=average([x["gt_mean"] for x in positive]),
             image_boundary_count=sum(x[f"image_boundary{tau}"] for x in rs),
             GT_boundary_count=sum(x[f"gt_boundary{eta}"] for x in positive) if positive else None)
    return r


def paired_summary(cases, before, after, tau, eta, arms, parts):
    r = dict(case_counts(cases), before=before, after=after)
    pairs = [(c, arms[c["key"], before], arms[c["key"], after]) for c in cases]
    for lab, names in ((1, ("FN", "TP")), (0, ("TN", "FP"))):
        for x in (0, 1):
            for y in (0, 1):
                r[names[x] + "_to_" + names[y]] = sum(c["label"] == lab and b[f"image_alarm{tau}"] == bool(x) and a[f"image_alarm{tau}"] == bool(y) for c, b, a in pairs)
    gp = [(c, b, a) for c, b, a in pairs if c["label"]]
    normal_area_deltas = [a[f"positive_pixels{eta}"] - b[f"positive_pixels{eta}"] for c, b, a in pairs if not c["label"]]
    r.update(normal_map_positive_pixels_delta_mean=average(normal_area_deltas),
             normal_map_positive_fraction_delta_mean=average([x / MAP_PIXELS for x in normal_area_deltas]),
             normal_map_area_increase_records=sum(x > 0 for x in normal_area_deltas) if normal_area_deltas else None,
             normal_map_area_decrease_records=sum(x < 0 for x in normal_area_deltas) if normal_area_deltas else None,
             normal_map_area_unchanged_records=sum(x == 0 for x in normal_area_deltas) if normal_area_deltas else None)
    r.update(GT_records=len(gp), normal_GT_metrics="NOT_DEFINED", score_delta_mean=average([a["score"] - b["score"] for _, b, a in pairs]),
             GT_coverage_delta_macro=average([a[f"gt_coverage{eta}"] - b[f"gt_coverage{eta}"] for _, b, a in gp]),
             GT_mean_delta_macro=average([a["gt_mean"] - b["gt_mean"] for _, b, a in gp]),
             image_FN_to_TP_without_GT_hit=sum(not b[f"image_alarm{tau}"] and a[f"image_alarm{tau}"] and not a[f"gt_hit{eta}"] for _, b, a in gp) if gp else None,
             image_FN_to_TP_with_GT_hit=sum(not b[f"image_alarm{tau}"] and a[f"image_alarm{tau}"] and a[f"gt_hit{eta}"] for _, b, a in gp) if gp else None)
    for kind in ("raw", "gated"):
        for action, old, new in (("gain", False, True), ("loss", True, False)):
            hit = lambda z: z[f"gt_hit{eta}"] and (kind == "raw" or z[f"image_alarm{tau}"])
            matches = [(b, a) for _, b, a in gp if hit(b) == old and hit(a) == new]
            r[f"{kind}_GT_hit_{action}"] = len(matches) if gp else None
            r[f"{kind}_GT_hit_{action}_clear_at_scale"] = sum(not b[f"gt_boundary{eta}"] and not a[f"gt_boundary{eta}"] and (kind == "raw" or not b[f"image_boundary{tau}"] and not a[f"image_boundary{tau}"]) for b, a in matches) if gp else None
    cp = [(b, a) for c in cases for b, a in zip(parts[c["key"], before], parts[c["key"], after])]
    r.update(component_count=len(cp), component_hit_gain=sum(not b[f"hit{eta}"] and a[f"hit{eta}"] for b, a in cp) if cp else None,
             component_hit_loss=sum(b[f"hit{eta}"] and not a[f"hit{eta}"] for b, a in cp) if cp else None,
             component_coverage_delta_macro=average([a[f"coverage{eta}"] - b[f"coverage{eta}"] for b, a in cp]))
    return r


def comparisons(focal):
    result = [("endpoint", "K4", "K8", None, "baseline")]
    for i in range(4, 8):
        role = "focal" if i == focal else "control"
        result.extend([("addition", "K4", f"K5_add_{i}", i, role), ("removal", "K8", f"K7_remove_{i}", i, role)])
        if i != focal:
            result.extend([("same_capacity_K5", f"K5_add_{i}", f"K5_add_{focal}", i, "focal_vs_control"),
                           ("same_capacity_K7", f"K7_remove_{i}", f"K7_remove_{focal}", i, "focal_vs_control")])
    return result


def summarize(args):
    require(not args.out.exists(), "Refusing existing output directory")
    p, b, prior, producer, groups, arms, parts, effects, costs = load_inputs(args.protocol, args.bundle, args.results, args.prior_bundle)
    arm_rows, pair_rows, identity_rows, cost_rows, scope_rows = [], [], [], [], []
    for (cls, seed), g in sorted(groups.items()):
        cs = [c for c in b["cases"] if (c["class_name"], c["seed"]) == (cls, seed)]
        focal = g["focal_index"]
        for stratum, subset in strata_cases(cs, prior["cases"], p["focus_keys"]).items():
            base = dict(class_name=cls, seed=seed, focal_index=focal, focal_reference=cs[0]["references"][focal], stratum=stratum)
            scope_rows.append(dict(base, **case_counts(subset)))
            for tau in (4, 8):
                for eta in (4, 8):
                    meta = dict(base, tau_origin=tau, eta_origin=eta, tau=cs[0][f"threshold{tau}"], eta=cs[0][f"map_threshold{eta}"],
                                threshold_pair_role="PRIMARY_MATCHED" if tau == eta else "AUXILIARY_CROSS")
                    for name in [a["name"] for a in p["arms"]]:
                        arm_rows.append(dict(meta, reference_role="baseline" if name in ("K4", "K8") else "focal" if name.endswith(str(focal)) else "control",
                                             **arm_summary(subset, name, tau, eta, arms, parts)))
                    for kind, before, after, i, role in comparisons(focal):
                        pair_rows.append(dict(meta, comparison=kind, compared_reference_index=i, compared_reference=cs[0]["references"][i] if i is not None else None, reference_role=role,
                                              **paired_summary(subset, before, after, tau, eta, arms, parts)))
                for i in range(4, 8):
                    es = [effects[c["key"], i, tau] for c in subset]
                    positive, normal = [e for e in es if e["label"]], [e for e in es if not e["label"]]
                    meta = dict(base, reference_index=i, reference=cs[0]["references"][i], reference_role="focal" if i == focal else "control", threshold_origin=tau)
                    identity_rows.append(dict(meta, anomaly_records=len(positive), normal_records=len(normal),
                        gt_eligible=sum(e["gt_eligible"] for e in positive) if positive else None,
                        addition_GT_loss=sum(e["addition_gt_loss"] for e in positive) if positive else None,
                        removal_GT_restore=sum(e["removal_gt_restore"] for e in positive) if positive else None,
                        **{t: sum(e["taxonomy"] == t for e in positive) if positive else None for t in TAXONOMY}))
                    z = dict(meta, normal_records=len(normal), normal_images=len({e["image"] for e in normal}),
                             denominator_status="COMPLETE_PROTOCOL_STRATUM" if normal else "UNKNOWN_NO_NORMALS",
                             frozen_producer_cost_status=costs[cls, seed, i, tau]["cost_status"])
                    for mode in ("add", "remove"):
                        for name, value in (("increases", 1), ("decreases", -1), ("unchanged", 0)):
                            z[f"{mode}_alarm_{name}"] = sum(e[f"{mode}_image_alarm_delta"] == value for e in normal) if normal else None
                    cost_rows.append(z)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("arm_summary", arm_rows), ("paired_summary", pair_rows), ("identity_summary", identity_rows), ("normal_cost_summary", cost_rows)):
        write_csv(args.out / (name + ".csv"), rows)
    report = dict(status="COMPLETE", utc=datetime.now(timezone.utc).isoformat(), source_sha256=sha(__file__), protocol_sha256=sha(args.protocol),
                  bundle_sha256=sha(args.bundle), prior_bundle_sha256=sha(args.prior_bundle), producer_summary_sha256=sha(args.results / "summary.json"),
                  input_csv_sha256={n + ".csv": sha(args.results / (n + ".csv")) for n in ("arm_metrics", "component_metrics", "identity_effects", "normal_costs")},
                  cohort=case_counts(b["cases"]), scope_counts=scope_rows, groups=p["cohort_summary"]["groups"],
                  focal_primary_pairs=[r for r in pair_rows if r["reference_role"] == "focal" and r["stratum"] in (*STRATA[:3], "FOCUS5") and r["tau_origin"] == r["eta_origin"]],
                  output_sha256={f.name: sha(f) for f in args.out.iterdir()}, model_forwards=0, fitting_updates=0,
                  interpretation=["All ten arms and all three same-capacity controls are reported; there is no selected winner or learned policy.",
                      "Primary exposure partition uses original-image membership across seeds. Exact-case partition is secondary; the partitions overlap and must not be summed.",
                      "FOCUS5 uses the five original exact case keys; it overlaps the exposure strata and does not expand to another seed of the same image.",
                      "All data are development, including OTHER_DEVELOPMENT. Focal identities were chosen using prior cases; this is a broader-cohort diagnostic, not independent confirmation.",
                      "Four fixed tau/eta combinations are explicit. Image detection, raw GT hits, gated GT hits, and components are distinct outcomes.",
                      "Matched (tau4,eta4) and (tau8,eta8) are separate primary reports; off-diagonal combinations are auxiliary, never selected for best results.",
                      "Counts are image-seed records unless explicitly unique_images; repeated candle images across two seeds are not independent samples.",
                      "Normal GT and localization metrics are undefined; empty denominators are NA, not evidence of zero cost.",
                      "Normal map-positive area is the fraction of all 448x448 pixels above fixed eta, independent of image alarm; it is a false-alarm-area cost, not GT localization quality.",
                      "Components use the frozen producer's 448 GT raster, not native-resolution components. GT means use its native-mask area fractions.",
                      "Boundary flags are numerical sensitivity screens, not significance tests or validated error bounds.",
                      "CSV/producer/protocol hashes are verified. This summary does not reread or rehash raw NPZ arrays; their verification belongs to the sealed producer.",
                      "Frozen normal_costs retains its legacy SELECTED_CONTROLS_ONLY text; this summary's denominators come from every case in the new sealed protocol."])
    limit = p["cohort_summary"].get("max_output_bytes", p["budget"]["max_output_bytes"])
    report["max_output_bytes"] = limit
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    require(sum(f.stat().st_size for f in args.out.iterdir()) + len(encoded.encode()) <= limit, "Output byte cap before summary")
    with (args.out / "summary.json").open("x") as stream: stream.write(encoded)
    require(sum(f.stat().st_size for f in args.out.iterdir()) <= limit, "Output byte cap after summary")


def self_test():
    cases = [dict(key="a", class_name="c", image="i", seed=17, label=1), dict(key="b", class_name="c", image="j", seed=17, label=0)]
    prior = [dict(class_name="c", image="i", seed=29)]
    strata = strata_cases(cases, prior, ["a"])
    assert len(strata["PRIOR125_IMAGE_EXPOSED"]) == 1 and not strata["PRIOR125_EXACT_CASE"]
    same_image_other_seed = dict(cases[0], key="other-seed", seed=29)
    assert [c["key"] for c in strata_cases([*cases, same_image_other_seed], prior, ["a"])["FOCUS5"]] == ["a"]
    assert len(comparisons(5)) == 15 and sum(x[0] == "same_capacity_K7" for x in comparisons(5)) == 3
    arms, parts = {}, defaultdict(list)
    for c in cases:
        for name, alarm, hit in (("K8", False, False), ("K7_remove_5", True, True)):
            arms[c["key"], name] = dict(label=c["label"], score=float(alarm), image_alarm4=alarm, image_boundary4=False,
                gt_hit4=hit if c["label"] else False, gt_boundary4=False if c["label"] else None,
                gt_coverage4=float(hit) if c["label"] else None, gt_mean=float(hit) if c["label"] else None,
                positive_pixels4=120 if alarm else 20, gt_pixels=100 if c["label"] else 0)
    r = paired_summary(cases, "K8", "K7_remove_5", 4, 4, arms, parts)
    assert r["FN_to_TP"] == r["TN_to_FP"] == r["raw_GT_hit_gain"] == r["image_FN_to_TP_with_GT_hit"] == 1
    assert r["normal_map_positive_pixels_delta_mean"] == 100 and r["normal_map_area_increase_records"] == 1
    assert r["normal_map_positive_fraction_delta_mean"] == 100 / MAP_PIXELS
    assert arm_summary(cases, "K8", 4, 4, arms, parts)["normal_map_positive_fraction_mean"] == 20 / MAP_PIXELS
    normal = paired_summary(cases[1:], "K8", "K7_remove_5", 4, 4, arms, parts)
    assert normal["raw_GT_hit_gain"] is None and normal["component_hit_gain"] is None
    assert ratio(0, 0) is None and average([]) is None
    anomaly = paired_summary(cases[:1], "K8", "K7_remove_5", 4, 4, arms, parts)
    assert anomaly["normal_map_positive_pixels_delta_mean"] is None and anomaly["normal_map_area_increase_records"] is None
    print("PASS: cross-seed exposure, exact-key FOCUS5, all controls, paired FN/FP and normal-area costs, empty-denominator NA")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "bundle", "results", "prior-bundle", "out"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test: self_test()
    elif all(getattr(args, n) is not None for n in ("protocol", "bundle", "results", "prior_bundle", "out")): summarize(args)
    else: parser.error("Use --self-test or --protocol PATH --bundle PATH --results DIR --prior-bundle PATH --out NEW_DIR")
