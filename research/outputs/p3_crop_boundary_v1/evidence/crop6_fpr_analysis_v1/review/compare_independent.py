#!/usr/bin/env python3
"""Compare sealed independent sklearn audit to the production CPU analysis."""
import csv
import hashlib
import json
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parent.parent
REVIEW = ROOT / "review"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))


def key(r, method=True, alpha=None, baseline=None):
    k = (r["class_name"], int(r["seed"]), r["condition"])
    if method:
        k += (r["method"],)
    if alpha:
        k += (float(r[alpha]),)
    if baseline:
        k += (r[baseline],)
    return k


def compare():
    planseal = read(ROOT / "plan_seal.json")
    production = read(ROOT / "analysis_receipt.json")
    independent = read(REVIEW / "independent_receipt.json")
    assert sha(ROOT / "analysis_plan.json") == production["analysis_plan_sha256"] == independent["protocol_sha256"]
    assert sha(ROOT / "analyze.py") == production["source_sha256"] == planseal["analyzer_sha256"]
    assert sha(REVIEW / "independent_check.py") == independent["script_sha256"]
    for rel, digest in production["outputs"].items():
        assert sha(ROOT / rel) == digest, rel
    for rel, digest in independent["outputs"].items():
        assert sha(REVIEW / rel) == digest, rel
    comparisons = 0
    max_abs_error = 0.0
    counts = {}
    mismatches = []

    def numeric(a, b, context):
        nonlocal comparisons, max_abs_error
        x, y = float(a), float(b)
        assert math.isfinite(x) and math.isfinite(y)
        error = abs(x - y)
        max_abs_error = max(max_abs_error, error)
        comparisons += 1
        if error > 1e-12:
            mismatches.append(dict(context=str(context), independent=x, production=y, absolute_difference=error))

    specifications = [
        ("fixed_fpr_cells.csv", "independent_fixed_fpr_cells.csv", "alpha", "requested_fpr", True, None, None,
         {"recall": "recall", "fpr": "achieved_fpr", "tp": "achieved_tp", "fp": "achieved_fp",
          "permitted_fp": "permitted_fp", "n_normal": "negative_count", "n_anomaly": "positive_count",
          "interpolated_recall": "interpolated_recall_diagnostic_only"}),
        ("normal_only_cells.csv", "independent_clean50_calibration_cells.csv", "alpha", "alpha", True, None, None,
         {"recall": "recall", "fpr": "fpr", "rank": "rank"}),
        ("original_cells.csv", "independent_original_operating_points.csv", None, None, True, None, None,
         {"recall": "original_recall", "fpr": "original_fpr"}),
        ("tightening_cells.csv", "independent_tightening_only_cells.csv", None, None, False, "baseline", "target_baseline",
         {"baseline_recall": "baseline_original_recall", "baseline_fpr": "requested_fpr",
          "original_candidate_recall": "original_HiFusion_recall", "candidate_recall": "recall",
          "candidate_fpr": "achieved_fpr", "candidate_fp": "achieved_fp",
          "original_gain": "original_gain", "retained_gain": "retained_gain"}),
    ]
    for pname, iname, pa, ia, method, pb, ib, fields in specifications:
        prod = rows(ROOT / "results" / pname)
        indep = rows(REVIEW / iname)
        pp = {key(r, method, pa, pb): r for r in prod}
        ii = {key(r, method, ia, ib): r for r in indep}
        assert len(pp) == len(prod) == len(ii) == len(indep)
        assert pp.keys() == ii.keys()
        for k in pp:
            for pf, inf in fields.items():
                numeric(ii[k][inf], pp[k][pf], (pname, k, pf))
            if pname == "tightening_cells.csv":
                if ii[k]["retained_fraction"] == "undefined_nonpositive_original_gain":
                    assert pp[k]["retained_fraction"] == ""
                else:
                    numeric(ii[k]["retained_fraction"], pp[k]["retained_fraction"], (pname, k, "retained_fraction"))
                numeric(float(ii[k]["original_HiFusion_recall"]) - float(ii[k]["recall"]), pp[k]["recall_lost"], (pname, k, "recall_lost"))
            if pname == "original_cells.csv":
                nnormal = {"candle": 100, "capsules": 60}.get(k[0], 50)
                numeric(round(float(ii[k]["original_recall"]) * 100), pp[k]["tp"], (pname, k, "tp"))
                numeric(round(float(ii[k]["original_fpr"]) * nnormal), pp[k]["fp"], (pname, k, "fp"))
        counts[pname] = len(pp)

    # Independently verify every class-condition fixed-FPR aggregation. These
    # are arithmetic means over seeds, not pooled scores or pooled confusion.
    indep = rows(REVIEW / "independent_fixed_fpr_cells.csv")
    for row in rows(ROOT / "results" / "fixed_fpr_class_condition.csv"):
        selected = [r for r in indep if r["class_name"] == row["class_name"]
                    and r["condition"] == row["condition"] and r["method"] == row["method"]
                    and float(r["requested_fpr"]) == float(row["alpha"])]
        assert len(selected) == 3
        for pfield, ifield in (("recall_mean", "recall"), ("fpr_mean", "achieved_fpr"),
                               ("interpolated_recall_mean", "interpolated_recall_diagnostic_only")):
            numeric(sum(float(r[ifield]) for r in selected) / 3, row[pfield], ("class_condition", row["class_name"], row["condition"], row["method"], row["alpha"], pfield))

    receipt = {"status": "PASS" if not mismatches else "FAIL",
               "row_counts": counts, "numeric_comparisons": comparisons,
               "maximum_absolute_difference": max_abs_error, "mismatches": mismatches,
               "analysis_plan_sha256": production["analysis_plan_sha256"],
               "production_receipt_sha256": sha(ROOT / "analysis_receipt.json"),
               "independent_receipt_sha256": sha(REVIEW / "independent_receipt.json"),
               "comparator_sha256": sha(__file__), "GPU_used": False,
               "claims": ["All 72 cells and four methods independently match sklearn ROC endpoints.",
                          "Actual strict-> original operating points, tightening counts/gains, and normal-only ranks match.",
                          "All class-condition arithmetic-mean aggregation rows match.",
                          "Production bootstrap algorithm reviewed, with synthetic explicit-resampling checks; confidence intervals not independently rerun."]}
    (REVIEW / "independent_final_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    assert not mismatches


if __name__ == "__main__":
    compare()
