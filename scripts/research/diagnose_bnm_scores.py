#!/usr/bin/env python3
"""Post-hoc, saved-score BNM rank diagnosis; no model, pixels, masks or tuning.

Example: python3 scripts/research/diagnose_bnm_scores.py --run-root
research/outputs/bnm_pilot_v1

Writes a fresh analysis_scores directory. Every normal/anomaly pair is retained,
including ties. Normal-side and anomaly-side contributions are two equivalent
decompositions of the same AUROC change: adding them would double count.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import time
from pathlib import Path


ARMS = ("official", "independent_mean", "independent_max", "joint_mean", "bnm")
CONTRASTS = (("official", "independent_max"), ("independent_max", "bnm"),
             ("official", "bnm"))
RANK_NAME = {0: "error", 1: "tie", 2: "correct"}
TOL = 2e-12


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows, compressed=False):
    require(bool(rows), f"Empty output {path}")
    with Path(path).open("xb") as binary:
        if compressed:
            # Stable gzip bytes permit exact content comparisons after reruns.
            with gzip.GzipFile(filename="", fileobj=binary, mode="wb", mtime=0) as gz:
                with io.TextIOWrapper(gz, newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
        else:
            with io.TextIOWrapper(binary, newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def rank2(anomaly, normal):
    return 2 if anomaly > normal else int(anomaly == normal)


def linear_q95(values):
    ordered = sorted(values)
    position = (len(ordered) - 1) * .95
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def describe(values):
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "min": min(values), "max": max(values),
            "positive": sum(x > TOL for x in values),
            "negative": sum(x < -TOL for x in values),
            "zero_within_tolerance": sum(abs(x) <= TOL for x in values)}


def selftest():
    require([rank2(1, 2), rank2(2, 2), rank2(3, 2)] == [0, 1, 2], "Rank ties")
    before = [rank2(a, n) for a in (1, 2) for n in (1, 3)]
    after = [rank2(a, n) for a in (2, 3) for n in (1, 3)]
    require(before == [1, 0, 2, 0] and after == [2, 0, 2, 1], "Pair ordering")
    require(sum(after) / 8 - sum(before) / 8 == .25, "Half-weight tie changes")
    require(abs(linear_q95(range(20)) - 18.05) < TOL, "Linear q95")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    selftest()
    if args.selftest:
        print("PASS: rank/tie and q95 selftests")
        return
    require(args.run_root is not None, "--run-root is required")
    root = args.run_root.resolve()
    output = root / "analysis_scores"
    require(not output.exists(), "Refusing to overwrite analysis_scores")
    start = time.time()
    receipt = read_json(root / "evaluation/receipt.json")
    require(receipt["status"] == "COMPLETE", "Evaluation has not completed")
    expected = {"evaluation/" + name: receipt["outputs"][name]
                for name in ("per_image.csv", "calibration_scores.json", "metrics.json")}
    binding = receipt["input_binding"]
    expected.update({"protocol.json": binding["protocol_sha256"],
                     "prediction_seal.json": binding["seal_sha256"],
                     "cohort.json": binding["sealed_companions_verified"]["cohort.json"],
                     "parity.json": binding["sealed_companions_verified"]["parity.json"]})
    for name, expected_hash in expected.items():
        require(sha256(root / name) == expected_hash, f"Input hash mismatch: {name}")
    inputs = dict(expected)
    inputs["evaluation/receipt.json"] = sha256(root / "evaluation/receipt.json")
    with (root / "evaluation/per_image.csv").open(newline="") as handle:
        query = list(csv.DictReader(handle))
    calibration = read_json(root / "evaluation/calibration_scores.json")
    metrics = read_json(root / "evaluation/metrics.json")
    cohort = read_json(root / "cohort.json")
    samples = {x["id"]: x for x in cohort["samples"]}
    data = {}
    for role, rows in (("query", query), ("cal", calibration)):
        for row in rows:
            row["seed"] = int(row["seed"])
            row["image_score"] = float(row["image_score"])
            row["image_threshold_cal20_q95_linear"] = float(row["image_threshold_cal20_q95_linear"])
            require(math.isfinite(row["image_score"]), "Nonfinite score")
            sample = samples[row["id"]]
            require(sample["class_name"] == row["class_name"] and sample["role"] == role,
                    "Cohort identity mismatch")
            row["label"] = int(row.get("label", sample["label"]))
            require(row["label"] == sample["label"], "Label mismatch")
            key = (row["class_name"], row["seed"], row["id"], row["arm"])
            require(key not in data, "Duplicate score row")
            data[key] = row
    classes, seeds = sorted({x["class_name"] for x in query}), (0, 1, 2)
    require(classes == ["capsules", "cashew"] and len(query) == 1920
            and len(calibration) == 600 and len(metrics) == 30, "Unexpected cohort dimensions")
    metric_index = {(x["class_name"], x["seed"], x["arm"]): x for x in metrics}
    group_pairs, pairs, contributions, shifts, thresholds, aurocs = [], [], [], [], [], {}
    for cls in classes:
        normal = sorted(k for k, s in samples.items() if s["class_name"] == cls
                        and s["role"] == "query" and s["label"] == 0)
        anomaly = sorted(k for k, s in samples.items() if s["class_name"] == cls
                         and s["role"] == "query" and s["label"] == 1)
        cal_ids = sorted(k for k, s in samples.items() if s["class_name"] == cls and s["role"] == "cal")
        require(len(normal) == len(anomaly) == 32 and len(cal_ids) == 20, "Unexpected stratum size")
        for seed in seeds:
            score = lambda ident, arm: data[cls, seed, ident, arm]["image_score"]
            tau = {}
            for arm in ARMS:
                tau[arm] = linear_q95([score(ident, arm) for ident in cal_ids])
                for ident in normal + anomaly + cal_ids:
                    row = data[cls, seed, ident, arm]
                    require(abs(tau[arm] - row["image_threshold_cal20_q95_linear"]) <= TOL,
                            "Saved threshold differs from calibration q95")
                    if ident not in cal_ids:
                        require(row["image_alarm"] == str(score(ident, arm) > tau[arm]), "Alarm mismatch")
                auc = sum(rank2(score(a, arm), score(n, arm)) for a in anomaly for n in normal) / 2048
                require(abs(auc - metric_index[cls, seed, arm]["image_auroc"]) <= TOL, "AUROC mismatch")
                aurocs[cls, seed, arm] = auc
            for arm in ("official", "bnm"):
                ordered = sorted(cal_ids, key=lambda ident: (score(ident, arm), ident))
                thresholds.append({"class_name": cls, "seed": seed, "arm": arm,
                                   "threshold_q95": tau[arm],
                                   "lower_id": ordered[18], "lower_score": score(ordered[18], arm),
                                   "lower_weight": .95,
                                   "upper_id": ordered[19], "upper_score": score(ordered[19], arm),
                                   "upper_weight": .05})
            for ident in normal + anomaly + cal_ids:
                s0, s1, s2 = (score(ident, arm) for arm in ("official", "independent_max", "bnm"))
                require(s1 + TOL >= s0 and s2 + TOL >= s1, "Score ordering violated")
                shifts.append({"class_name": cls, "seed": seed, "id": ident,
                               "role": samples[ident]["role"], "label": samples[ident]["label"],
                               "official_score": s0, "independent_max_score": s1, "bnm_score": s2,
                               "independent_max_minus_official": s1 - s0,
                               "bnm_minus_independent_max": s2 - s1,
                               "bnm_minus_official": s2 - s0,
                               "official_threshold": tau["official"], "bnm_threshold": tau["bnm"],
                               "threshold_delta": tau["bnm"] - tau["official"],
                               "official_margin": s0 - tau["official"], "bnm_margin": s2 - tau["bnm"],
                               "margin_delta": (s2 - tau["bnm"]) - (s0 - tau["official"]),
                               "official_alarm": s0 > tau["official"], "bnm_alarm": s2 > tau["bnm"]})
            contrast_deltas = []
            for old, new in CONTRASTS:
                name = old + "_to_" + new
                counts = {a + "_to_" + b: 0 for a in RANK_NAME.values() for b in RANK_NAME.values()}
                source = {ident: {"gained": 0., "lost": 0., "net": 0.} for ident in normal + anomaly}
                for a in anomaly:
                    for n in normal:
                        old_a, old_n, new_a, new_n = score(a, old), score(n, old), score(a, new), score(n, new)
                        before, after = rank2(old_a, old_n), rank2(new_a, new_n)
                        delta = (after - before) / 2
                        transition = RANK_NAME[before] + "_to_" + RANK_NAME[after]
                        counts[transition] += 1
                        pairs.append({"contrast": name, "class_name": cls, "seed": seed,
                                      "anomaly_id": a, "normal_id": n,
                                      "old_anomaly_score": old_a, "old_normal_score": old_n,
                                      "new_anomaly_score": new_a, "new_normal_score": new_n,
                                      "old_rank_margin": old_a - old_n, "new_rank_margin": new_a - new_n,
                                      "anomaly_score_delta": new_a - old_a,
                                      "normal_score_delta": new_n - old_n,
                                      "transition": transition, "win_delta": delta})
                        for ident in (a, n):
                            source[ident]["gained"] += max(delta, 0)
                            source[ident]["lost"] += max(-delta, 0)
                            source[ident]["net"] += delta
                gained = sum(source[x]["gained"] for x in anomaly)
                lost = sum(source[x]["lost"] for x in anomaly)
                delta = (gained - lost) / 1024
                require(abs(delta - (aurocs[cls, seed, new] - aurocs[cls, seed, old])) <= TOL,
                        "Transition sum differs from AUROC delta")
                contrast_deltas.append(delta)
                group_pairs.append({"contrast": name, "class_name": cls, "seed": seed,
                                    "pairs": 1024, "old_auroc": aurocs[cls, seed, old],
                                    "new_auroc": aurocs[cls, seed, new], "auroc_delta": delta,
                                    "weighted_wins_gained": gained, "weighted_wins_lost": lost,
                                    "net_weighted_wins": gained - lost, "transitions": counts})
                for ident, values in source.items():
                    contributions.append({"contrast": name, "class_name": cls, "seed": seed,
                                          "id": ident, "label": samples[ident]["label"],
                                          "weighted_wins_gained": values["gained"],
                                          "weighted_wins_lost": values["lost"],
                                          "net_weighted_wins": values["net"],
                                          "class_seed_auroc_contribution": values["net"] / 1024})
                require(sum(source[x]["net"] for x in normal) == gained - lost,
                        "Normal-side decomposition differs from anomaly-side")
            require(contrast_deltas[0] + contrast_deltas[1] == contrast_deltas[2], "Chain does not telescope")

    by_source = collections.defaultdict(list)
    for row in contributions:
        by_source[row["contrast"], row["class_name"], row["label"], row["id"]].append(row)
    source_totals = []
    for (contrast, cls, label, ident), rows in sorted(by_source.items()):
        net = sum(r["net_weighted_wins"] for r in rows)
        source_totals.append({"contrast": contrast, "class_name": cls, "label": label, "id": ident,
                              "weighted_wins_gained": sum(r["weighted_wins_gained"] for r in rows),
                              "weighted_wins_lost": sum(r["weighted_wins_lost"] for r in rows),
                              "net_weighted_wins": net,
                              "class_macro_auroc_contribution": net / 3072,
                              "two_class_macro_auroc_contribution": net / 6144,
                              "negative_seeds": sum(r["net_weighted_wins"] < 0 for r in rows),
                              "positive_seeds": sum(r["net_weighted_wins"] > 0 for r in rows),
                              **{"seed_" + str(r["seed"]) + "_net": r["net_weighted_wins"] for r in rows}})
    aggregate = []
    for old, new in CONTRASTS:
        name = old + "_to_" + new
        for cls in ["macro"] + classes:
            rows = [r for r in group_pairs if r["contrast"] == name and (cls == "macro" or r["class_name"] == cls)]
            aggregate.append({"contrast": name, "class_name": cls,
                              "old_auroc": statistics.mean(r["old_auroc"] for r in rows),
                              "new_auroc": statistics.mean(r["new_auroc"] for r in rows),
                              "auroc_delta": statistics.mean(r["auroc_delta"] for r in rows),
                              "pairs_repeated_across_seeds": 1024 * len(rows),
                              "weighted_wins_gained": sum(r["weighted_wins_gained"] for r in rows),
                              "weighted_wins_lost": sum(r["weighted_wins_lost"] for r in rows),
                              "net_weighted_wins": sum(r["net_weighted_wins"] for r in rows),
                              "transitions": {key: sum(r["transitions"][key] for r in rows) for key in rows[0]["transitions"]}})
    shift_stats, leaders = [], []
    fields = ("official_score", "bnm_score", "independent_max_minus_official", "bnm_minus_independent_max",
              "bnm_minus_official", "threshold_delta", "official_margin", "bnm_margin", "margin_delta")
    for cls in classes:
        for role, label in (("query", 0), ("query", 1), ("cal", 0)):
            subset = [r for r in shifts if (r["class_name"], r["role"], r["label"]) == (cls, role, label)]
            source_ids = sorted({r["id"] for r in subset})
            # Describe the mean over reference seeds for each unique source.
            per_source = [{f: statistics.mean(r[f] for r in subset if r["id"] == ident) for f in fields}
                          for ident in source_ids]
            shift_stats.append({"class_name": cls, "role": role, "label": label,
                                "unique_sources": len(source_ids), "repeated_seed_observations": len(subset),
                                "aggregation": "mean across three reference seeds per source, then summarize sources",
                                "fields": {f: describe([r[f] for r in per_source]) for f in fields},
                                "alarms_repeated_seed_counts": {
                                    "official": sum(r["official_alarm"] for r in subset),
                                    "bnm": sum(r["bnm_alarm"] for r in subset),
                                    "new_alarms": sum(r["bnm_alarm"] and not r["official_alarm"] for r in subset),
                                    "removed_alarms": sum(r["official_alarm"] and not r["bnm_alarm"] for r in subset)}})
            if role == "query":
                for old, new in CONTRASTS:
                    name = old + "_to_" + new
                    ranked = sorted((r for r in source_totals if (r["contrast"], r["class_name"], r["label"]) == (name, cls, label)),
                                    key=lambda r: (r["net_weighted_wins"], r["id"]))
                    leaders.append({"contrast": name, "class_name": cls, "label": label,
                                    "largest_losses": [r for r in ranked if r["net_weighted_wins"] < 0][:5],
                                    "largest_gains": [r for r in reversed(ranked) if r["net_weighted_wins"] > 0][:5]})
    parity = read_json(root / "parity.json")
    replay = [r for r in parity if r["kind"] == "official_detector_replay"]
    api = [r for r in parity if r["kind"] == "official_feature_api"]
    require(len(replay) == 504 and len(api) == 4, "Unexpected official parity count")
    require(all(r["grid_error"] == 0 and r["score_error"] == 0 for r in replay)
            and all(r["error"] == 0 for r in api), "Official parity failure")
    for name, expected_hash in inputs.items():
        require(sha256(root / name) == expected_hash, f"Input mutated during analysis: {name}")
    output.mkdir()
    write_json(output / "group_pairs.json", group_pairs)
    write_csv(output / "all_pairs.csv.gz", pairs, compressed=True)
    write_csv(output / "source_rank_contributions.csv", contributions)
    write_csv(output / "source_rank_across_seeds.csv", source_totals)
    write_csv(output / "source_score_shifts.csv", shifts)
    write_json(output / "threshold_order_statistics.json", thresholds)
    summary = {
        "status": "COMPLETE_POSTHOC_SAVED_SCORE_DIAGNOSIS",
        "scope": "Two development classes; K4; same 128 test sources repeated over three reference sets.",
        "rank_decomposition": aggregate, "source_leaders": leaders, "score_shift_statistics": shift_stats,
        "official_reproduction_evidence": {"official_detector_cached_replays": len(replay),
            "max_score_error": max(r["score_error"] for r in replay),
            "max_grid_error": max(r["grid_error"] for r in replay), "feature_api_checks": len(api),
            "meaning": "Our controlled pilot baseline, not an author-published number or the complete course matrix."},
        "interpretation_limits": [
            "AUROC is calculated before calibration and does not depend on alarm thresholds.",
            "Rank changes identify arithmetic sources of the difference, not visual or causal defect mechanisms.",
            "Normal-side and anomaly-side source contributions each sum to the same AUROC difference; do not add both.",
            "Pair counts repeat source images and are not independent trials; no new confidence intervals are inferred.",
            "These are post-hoc development observations, not independent confirmation or parameter selection.",
            "The score-order check uses image scores only; this analysis does not re-audit token matching or pixel metrics."]}
    write_json(output / "summary.json", summary)
    write_json(output / "receipt.json", {"status": summary["status"], "inputs_sha256": inputs,
               "script_sha256": sha256(__file__), "selftest_passed": True,
               "query_rows": len(query), "calibration_rows": len(calibration), "pairs_saved": len(pairs),
               "new_model_forwards": 0, "rgb_files_read": 0, "gt_masks_read": 0,
               "frozen_inputs_unchanged": True, "elapsed_seconds": time.time() - start,
               "outputs_sha256": {p.name: sha256(p) for p in sorted(output.iterdir())}})
    print(json.dumps({"status": summary["status"], "rank_decomposition": aggregate}, indent=2))


if __name__ == "__main__":
    main()
