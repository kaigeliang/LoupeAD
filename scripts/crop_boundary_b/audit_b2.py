#!/usr/bin/env python3
"""Audit frozen B2 CSVs and add conditional geometry reporting, without rerunning it.

All-case gates remain unchanged. A whole-only fallback produces no location;
its center error is undefined, never zero. Fresh output paths are required.
"""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HANDOFF = ROOT / "research/outputs/p3_crop_boundary_v1"
MEMBER = HANDOFF / "member_b"
RUN_COMMIT = "6c9f99d33c9728897f257f3aa1b543305fc1f11b"
SOURCE_SHA = "e0880e5457560da867d57e9f198b61c50f7a275b788081d3ac68b9df5194ae3f"
PROTOCOL_SHA = "4fc11f680362ffff667280749380866b63e25efb223cf2a9fdcec7586494c8a6"
TOLERANCE = 1e-12


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def boolean(value):
    assert value in ("True", "False"), value
    return value == "True"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=MEMBER / "b2_results")
    parser.add_argument("--receipt", type=Path, default=MEMBER / "b2_validation_review.json")
    parser.add_argument("--table", type=Path, default=MEMBER / "b2_validation_accepted.csv")
    args = parser.parse_args()
    results = args.results.resolve()
    for output in (args.receipt.resolve(), args.table.resolve()):
        if output.exists() or output.is_symlink():
            parser.error("outputs must be new paths; frozen outputs are never overwritten")
        if results == output or results in output.parents or HANDOFF / "evidence" in output.parents:
            parser.error("new outputs must be outside frozen result/evidence directories")
    if args.receipt.resolve() == args.table.resolve():
        parser.error("receipt and table must be separate paths")

    inputs = {}

    def verify(path, expected=None):
        path = Path(path).resolve()
        actual = sha(path)
        if expected is not None:
            assert actual == expected, str(path)
        inputs[str(path.relative_to(ROOT))] = actual
        return path

    producer = verify(ROOT / "scripts/crop_boundary_b/study_b2.py", SOURCE_SHA)
    protocol_path = verify(MEMBER / "b2_protocol.json", PROTOCOL_SHA)
    protocol = json.loads(protocol_path.read_text())
    run = json.loads(verify(results / "receipt.json").read_text())
    assert run["source_commit"] == RUN_COMMIT
    assert run["source_sha256"] == SOURCE_SHA and run["protocol_sha256"] == PROTOCOL_SHA
    assert run["status"] == "COMPLETE_NORMAL_GEOMETRY_ONLY"
    for rel, expected in protocol["source_pins"].items():
        verify(HANDOFF / rel, expected)
    for name, expected in run["outputs"].items():
        verify(results / name, expected)
    raw = {Path(path).name: verify(path, expected) for path, expected in run["raw_outputs"].items()}
    assert set(raw) == {"normal_geometry.csv", "normal_quality_rows.csv"}

    manifest = json.loads((HANDOFF / "evidence/crop6_shift_cpu_preflight_v1/data/manifest.json").read_text())["classes"]["chewinggum"]
    fit, validation = protocol["fit_ids"], protocol["validation_ids"]
    reference = {image for values in protocol["references"].values() for image in values}
    assert fit == sorted(manifest["normal_fit"])[:25]
    assert validation == sorted(manifest["normal_fit"])[25:]
    assert protocol["references"] == manifest["references"]
    assert len(fit) == len(set(fit)) == len(validation) == len(set(validation)) == 25
    assert len(reference) == 12 and not (set(fit) & set(validation))
    assert not (reference & (set(fit) | set(validation)))
    all_ids = set(fit) | set(validation) | reference
    assert not (all_ids & (set(manifest["normal_threshold"]) | set(manifest["test"])))

    geometry = read_csv(raw["normal_geometry.csv"])
    rows = read_csv(raw["normal_quality_rows.csv"])
    summary = read_csv(results / "geometry_by_seed_cell.csv")
    params = json.loads((results / "parameters.json").read_text())
    assert len(geometry) == 1350 and len(rows) == 8100 and len(summary) == 324
    geo = {(r["subset"], r["image"], r["cell"]): r for r in geometry}
    assert len(geo) == len(geometry)
    cells = {f"b{b:g}_dx{dx}_dy{dy}" for b in protocol["normal_stress_grid"]["brightness"]
             for dx in protocol["normal_stress_grid"]["dx"] for dy in protocol["normal_stress_grid"]["dy"]}
    assert len(cells) == 27
    assert set(geo) == {(subset, image, cell) for subset, ids in [("fit", fit), ("validation", validation)] for image in ids for cell in cells}
    finite_fields = ["brightness", "dx", "dy", "effective_dx", "effective_dy", "error", "center_x", "center_y", "area", "contrast", "normalized_contrast", "intensity_range", "support_proxy_recall", "bbox_proxy_coverage", "padded_bbox_proxy_coverage"]
    for row in geometry:
        assert all(math.isfinite(float(row[key])) for key in finite_fields)
        assert 0 < float(row["area"]) < 1
        for key in ["support_proxy_recall", "bbox_proxy_coverage", "padded_bbox_proxy_coverage"]:
            assert 0 <= float(row[key]) <= 1
    clean_fit = [row for row in geometry if row["subset"] == "fit" and row["cell"] == "b1_dx0_dy0"]
    assert len(clean_fit) == 25
    bounds = [.8 * min(float(r["area"]) for r in clean_fit), 1.2 * max(float(r["area"]) for r in clean_fit)]
    absolute = .8 * min(float(r["contrast"]) for r in clean_fit)
    relative = .8 * min(float(r["normalized_contrast"]) for r in clean_fit)
    assert bounds == params["area_bounds"] and absolute == params["absolute_contrast_min"] and relative == params["normalized_contrast_min"]

    groups = defaultdict(list)
    unique_rows = set()
    max_relative_delta = 0.0
    for row in rows:
        base = geo[row["subset"], row["image"], row["cell"]]
        assert all(row[key] == value for key, value in base.items())
        identity = tuple(row[key] for key in ["subset", "image", "cell", "arm", "seed"])
        assert identity not in unique_rows
        unique_rows.add(identity)
        reasons = []
        if boolean(row["touch"]):
            reasons.append("touch")
        if not bounds[0] <= float(row["area"]) <= bounds[1]:
            reasons.append("area")
        if row["arm"] == "original_absolute_contrast" and float(row["contrast"]) < absolute:
            reasons.append("absolute_contrast")
        if row["arm"] == "normalized_contrast" and (float(row["intensity_range"]) <= 1 or float(row["normalized_contrast"]) < relative):
            reasons.append("normalized_contrast_or_range")
        assert boolean(row["reject"]) == bool(reasons) and row["reject_reason"] == ";".join(reasons)
        assert row["arm"] in protocol["arms"] and int(row["seed"]) in protocol["seeds"]
        expected_effective = 1. if reasons else float(row["padded_bbox_proxy_coverage"])
        assert float(row["effective_bbox_proxy_coverage"]) == expected_effective
        delta = abs(float(row["reference_relative_error"]) - float(row["error"]))
        assert math.isfinite(delta) and delta <= TOLERANCE
        max_relative_delta = max(max_relative_delta, delta)
        groups[tuple(row[key] for key in ["subset", "arm", "seed", "cell"])].append(row)
    expected_groups = {(subset, arm, str(seed), cell) for subset in ["fit", "validation"] for arm in protocol["arms"] for seed in protocol["seeds"] for cell in cells}
    assert set(groups) == expected_groups

    supplement, checks, max_delta, seen = [], 0, 0., set()
    for row in summary:
        key = tuple(row[k] for k in ["subset", "arm", "seed", "cell"])
        assert key not in seen
        seen.add(key)
        group = groups[key]
        assert len(group) == 25 and {r["condition"] for r in group} == {row["condition"]}
        errors = [float(r["error"]) for r in group]
        accepted = [float(r["error"]) for r in group if not boolean(r["reject"])]
        rejected = len(group) - len(accepted)
        expected = {"n": len(group), "error_p95": float(np.quantile(errors, .95)),
                    "error_max": max(errors), "reject_count": rejected, "reject_rate": rejected / len(group),
                    "support_proxy_recall_min": min(float(r["support_proxy_recall"]) for r in group),
                    "bbox_proxy_coverage_min": min(float(r["bbox_proxy_coverage"]) for r in group),
                    "padded_bbox_proxy_coverage_min": min(float(r["padded_bbox_proxy_coverage"]) for r in group),
                    "effective_coverage_mean": float(np.mean([float(r["effective_bbox_proxy_coverage"]) for r in group]))}
        for metric, value in expected.items():
            delta = abs(float(row[metric]) - value)
            assert delta <= TOLERANCE, (key, metric)
            max_delta = max(max_delta, delta)
            checks += 1
        passed = expected["error_p95"] <= 1 and expected["reject_rate"] <= .05 and expected["padded_bbox_proxy_coverage_min"] >= .99
        assert passed == boolean(row["PASS"])
        checks += 1
        supplement.append(dict(zip(["subset", "arm", "seed", "cell"], key), condition=row["condition"],
                               n=len(group), accepted_count=len(accepted), fallback_count=rejected,
                               accepted_only_error_p95=float(np.quantile(accepted, .95)) if accepted else None,
                               accepted_only_error_max=max(accepted) if accepted else None,
                               accepted_error_status="DEFINED" if accepted else "NO_ACCEPTED_SAMPLES",
                               fallback_center_error=None, fallback_center_error_status="NOT_DEFINED",
                               all_case_error_p95=expected["error_p95"], all_case_error_max=expected["error_max"],
                               all_case_reject_rate=expected["reject_rate"], all_case_gate_unchanged=passed))
    assert seen == expected_groups and checks == 3240
    gates = {}
    for arm in protocol["arms"]:
        selected = [row for row in supplement if row["subset"] == "validation" and row["seed"] == "17" and row["arm"] == arm]
        gates[arm] = {"main_conditions_pass": all(row["all_case_gate_unchanged"] for row in selected if row["condition"] != "stress_only"),
                      "all_stress_cells_pass": all(row["all_case_gate_unchanged"] for row in selected),
                      "failed_cells": [row["cell"] for row in selected if not row["all_case_gate_unchanged"]]}
    assert gates == run["rule_gates"]
    for rel, expected in inputs.items():
        assert sha(ROOT / rel) == expected

    args.table.parent.mkdir(parents=True, exist_ok=True)
    with args.table.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(supplement[0]))
        writer.writeheader()
        writer.writerows(supplement)
    review = {
        "evidence_id": "CBB-B2-REVIEW-002", "evidence_type": "OUR_EXPERIMENT", "verification_status": "VERIFIED",
        "status": "PASS_FROZEN_RESULT_AUDIT_WITH_REPORTING_LIMITATIONS", "created_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_run_commit": RUN_COMMIT, "audit_source_sha256": sha(__file__),
        "runtime": {"python": platform.python_version(), "numpy": np.__version__}, "command": [sys.executable, *sys.argv],
        "inputs_sha256": inputs, "cohort_audit": {"fit": 25, "validation": 25, "unique_references": 12, "total_normal": 62,
            "exact_manifest_membership": True, "mutually_disjoint": True, "no_overlap_threshold_or_test": True, "fit_parameters_recomputed_from_clean_fit_only": True},
        "raw_geometry": {"distinct_observations": len(geometry), "finite_fields_checked_per_observation": len(finite_fields),
            "nonfinite_observations": 0, "empty_or_all_foreground_observed": 0,
            "observation_basis": "All stored areas strictly between 0 and 1; all geometry values finite; completed pinned producer also asserted nonempty foreground and background. Raw masks were not independently rerun."},
        "summary_audit": {"raw_seed_arm_rows": len(rows), "cells": len(summary), "checks": checks, "absolute_tolerance": TOLERANCE,
            "max_absolute_difference": max_delta, "max_reference_relative_error_difference": max_relative_delta,
            "reject_reasons_and_fallback_coverage_recomputed_rows": len(rows), "all_case_gates_unchanged": True, "rule_gates": gates},
        "accepted_only_supplement": {"path": str(args.table.resolve().relative_to(ROOT)), "sha256": sha(args.table), "cells": len(supplement),
            "CSV_null_encoding": "empty field with explicit status column", "fallback_center_error": None,
            "fallback_center_error_status": "NOT_DEFINED", "semantics": "Whole-only fallback produces no localization output. Accepted-only error is conditional reporting and never replaces all-case raw-error or rejection gates."},
        "code_review": {"evidence_id": "CBB-B2-REVIEW-001", "evidence_type": "CODE_OBSERVATION", "verification_status": "VERIFIED",
            "source": str(producer.relative_to(ROOT)), "source_sha256": SOURCE_SHA,
            "findings": [
                {"lines": "61-103,117-123", "finding": "Fit/validation membership and clean-fit-only rules agree with the frozen protocol; no test samples or validation refit observed."},
                {"lines": "102-123", "finding": "Original reporting omitted accepted-only error/count and did not define after-fallback center error. Companion table supplies conditional statistics without changing the run or gates."},
                {"lines": "19-26,88-89", "finding": "Empty/all-foreground is fail-closed via nonfinite/assertion/exception, not an explicitly counted reject as the protocol text requests. No such case was observed in these 1350 rows; future degenerate-input robustness remains unverified."},
                {"lines": "34-41", "finding": "Coverage denominator contains only visible transported clean Otsu support after zero padding. It is not product GT and cannot prove true target coverage or absence of clipping."}]},
        "limitations": ["No raw image, mask or geometry rerun; this audits frozen CSV outputs and code.",
            "Accepted-only errors are conditional and omit fallback cases; fallback is not a zero-error success.",
            "All three seeds repeat the same geometry and are not independent observations.",
            "Normal development images only; no detection effectiveness or independent confirmation claim.",
            "Empty/all-foreground explicit rejection accounting is not implemented in the frozen producer; this review does not certify future robustness."],
        "GPU_used": False, "model_inference": "NOT_RUN", "original_matrix_rerun": False, "frozen_inputs_unchanged": True,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt.open("x") as stream:
        stream.write(json.dumps(review, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"status": review["status"], "summary_checks": checks, "max_difference": max_delta, "supplement_cells": len(supplement)}))


if __name__ == "__main__":
    main()
