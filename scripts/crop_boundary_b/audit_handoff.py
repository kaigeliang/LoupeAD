#!/usr/bin/env python3
"""Replay the frozen compact-score CPU checks in a new ignored workspace.

Never executes a model or changes the handoff evidence. Numeric tolerance only
accepts floating-point runtime differences; IDs, shape and categorical fields
must agree exactly. Re-running requires a fresh workspace and receipt path.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
HANDOFF = ROOT / "research/outputs/p3_crop_boundary_v1"
EVIDENCE = HANDOFF / "evidence"
TOLERANCE = 1e-12


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def compare(original, replay):
    result = {"path": str(original.relative_to(EVIDENCE)),
              "original_sha256": sha(original), "replay_sha256": sha(replay),
              "fields_compared": 0, "numeric_fields": 0,
              "nonidentical_numeric_values": 0, "max_abs_numeric_difference": 0.0,
              "differences_outside_tolerance": []}
    result["byte_identical"] = result["original_sha256"] == result["replay_sha256"]

    def visit(a, b, location):
        if isinstance(a, dict) and isinstance(b, dict):
            if a.keys() != b.keys():
                result["differences_outside_tolerance"].append(location + ": keys")
                return
            for key in a:
                visit(a[key], b[key], location + "/" + key)
            return
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                result["differences_outside_tolerance"].append(location + ": length")
                return
            for i, (aa, bb) in enumerate(zip(a, b)):
                visit(aa, bb, location + "/" + str(i))
            return
        result["fields_compared"] += 1
        # IDs/labels remain exact even when CSV represents them as numeric text.
        category = location.rsplit("/", 1)[-1] in {
            "seed", "image", "image_id", "sample_id", "label", "class_name",
            "condition", "method", "arm", "baseline", "metric", "scope",
        }
        numeric = not category and not any(isinstance(x, bool) or x is None for x in (a, b))
        if numeric:
            try:
                aa, bb = float(a), float(b)
            except (ValueError, TypeError):
                numeric = False
        if numeric:
            result["numeric_fields"] += 1
            if not (math.isfinite(aa) and math.isfinite(bb)):
                if aa != bb:
                    result["differences_outside_tolerance"].append(location + ": nonfinite")
                return
            delta = abs(aa - bb)
            result["max_abs_numeric_difference"] = max(result["max_abs_numeric_difference"], delta)
            if a != b:
                result["nonidentical_numeric_values"] += 1
            if delta > TOLERANCE:
                result["differences_outside_tolerance"].append(location + ": numeric")
        elif type(a) is not type(b) or a != b:
            result["differences_outside_tolerance"].append(location + ": categorical")

    if original.suffix == ".csv":
        with original.open(newline="") as left, replay.open(newline="") as right:
            ar, br = csv.DictReader(left), csv.DictReader(right)
            if ar.fieldnames != br.fieldnames:
                result["differences_outside_tolerance"].append("CSV fieldnames/order")
            visit(list(ar), list(br), "rows")
    else:
        visit(read(original), read(replay), "json")
    result["status"] = "PASS" if not result["differences_outside_tolerance"] else "FAIL"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT / "cache/crop_replay_b")
    parser.add_argument("--receipt", type=Path,
                        default=HANDOFF / "member_b/cpu_audit.json")
    args = parser.parse_args()
    work, receipt = args.workspace.resolve(), args.receipt.resolve()
    if work.exists() or work.is_symlink() or receipt.exists():
        parser.error("workspace and receipt must both be new paths")
    if HANDOFF == work or HANDOFF in work.parents:
        parser.error("workspace cannot be inside the published handoff")
    if EVIDENCE == receipt or EVIDENCE in receipt.parents:
        parser.error("receipt cannot overwrite frozen evidence")
    if subprocess.run(["git", "check-ignore", "-q", str(work)], cwd=ROOT).returncode != 0:
        parser.error("workspace must be git-ignored")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    started = time.perf_counter()
    record = {
        "evidence_id": "CBB-CPU-001", "type": "OUR_EXPERIMENT",
        "verification": "UNVERIFIED", "status": "RUNNING",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": sha(__file__), "publication_manifest_sha256": sha(HANDOFF / "publication_manifest.json"),
        "handoff_script_sha256": sha(HANDOFF / "handoff.py"),
        "runtime": {"python": sys.version, "executable": sys.executable,
                    "platform": platform.platform(), "packages": {}},
        "environment": {k: env[k] for k in ["CUDA_VISIBLE_DEVICES", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"]},
        "workspace": str(work), "GPU_used": False, "model_inference": "NOT_RUN",
        "tolerance": {"absolute": TOLERANCE, "relative": 0,
                      "purpose": "CPU floating-point replay only; no thresholds or algorithms changed"},
        "commands": [], "comparisons": [],
        "limitations": ["Compact scores and frozen derived counts only; raw maps, GT pixels and original RGB were not independently recomputed.",
                        "Boundary audit's 7728 is the historical script counter; additional uncounted hash/shape assertions also execute.",
                        "Equal-FPR thresholds use test labels for retrospective ROC diagnosis and are not deployable thresholds.",
                        "The same 960 development test images recur across seeds and conditions; this is not new confirmation.",
                        "No new B1/B2 result or cache reconstruction is certified by this receipt."],
    }
    for package in ["numpy", "scipy", "Pillow", "scikit-learn"]:
        try:
            record["runtime"]["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            record["runtime"]["packages"][package] = "MISSING"

    def run(name, command):
        begin = time.perf_counter()
        completed = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
        entry = {"name": name, "argv": command, "returncode": completed.returncode,
                 "elapsed_seconds": time.perf_counter() - begin,
                 "stdout": completed.stdout, "stderr": completed.stderr}
        record["commands"].append(entry)
        if completed.returncode:
            raise RuntimeError(name + " failed; see commands in receipt")
        return completed.stdout

    try:
        record["integrity_before"] = json.loads(run("verify_before", [sys.executable, str(HANDOFF / "handoff.py"), "verify"]))
        run("prepare", [sys.executable, str(HANDOFF / "handoff.py"), "prepare", "--workspace", str(work)])
        run("boundary_audit", [sys.executable, str(work / "crop6_boundary_foreground_v1/audit.py")])
        record["boundary_audit"] = read(work / "crop6_boundary_foreground_v1/audit_receipt.json")
        if record["boundary_audit"]["checks"] != 7728:
            raise RuntimeError("unexpected boundary audit count")
        record["FPR_selftest"] = json.loads(run("FPR_selftest", [sys.executable, str(work / "crop6_fpr_analysis_v1/analyze.py"), "--self-test"]))
        if record["FPR_selftest"]["brute_force_and_explicit_bootstrap_checks"] != 1260:
            raise RuntimeError("unexpected FPR self-test count")
        run("FPR_full_replay", [sys.executable, str(work / "crop6_fpr_analysis_v1/analyze.py")])
        analysis = read(work / "crop6_fpr_analysis_v1/analysis_receipt.json")
        record["FPR_replay"] = {k: analysis[k] for k in ["status", "original_operating_points_reproduced", "unique_test_images", "cells", "fixed_fpr_rows", "normal_only_rows", "tightening_rows", "bootstrap", "CPU_seconds"]}
        record["FPR_replay"]["source_inputs"] = analysis["source_inputs"]
        selected = [EVIDENCE / "crop6_boundary_foreground_v1" / name for name in ["audit_receipt.json", "decision_changes.csv"]]
        selected += sorted((EVIDENCE / "crop6_fpr_analysis_v1/results").glob("*"))
        if len(selected) != 17 or not all(p.is_file() and p.suffix in [".csv", ".json"] for p in selected):
            raise RuntimeError("unexpected frozen comparison file set")
        record["comparisons"] = [compare(p, work / p.relative_to(EVIDENCE)) for p in selected]
        if any(c["status"] != "PASS" for c in record["comparisons"]):
            raise RuntimeError("replay differs from frozen results outside tolerance")
        record["integrity_after"] = json.loads(run("verify_after", [sys.executable, str(HANDOFF / "handoff.py"), "verify"]))
        record["frozen_evidence_unchanged"] = record["integrity_before"] == record["integrity_after"]
        record["status"], record["verification"] = "PASS", "VERIFIED"
    except Exception as error:
        record["status"], record["verification"] = "BLOCKED", "BLOCKED"
        record["error"] = str(error)
    finally:
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        record["wall_seconds"] = time.perf_counter() - started
        receipt.parent.mkdir(parents=True, exist_ok=True)
        receipt.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps({k: record[k] for k in ["evidence_id", "status", "verification", "wall_seconds"]}))
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
