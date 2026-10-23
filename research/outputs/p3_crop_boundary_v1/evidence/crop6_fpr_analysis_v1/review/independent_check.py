#!/usr/bin/env python3
"""Independent CPU ROC audit; deliberately does not import the analysis code.

Real-data mode requires the path and exact hash of the root's frozen protocol.
Thresholds using test labels are descriptive ROC coordinates, not deployment
recommendations. No heatmaps, model, CUDA, training, or parameter search.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import sklearn
from sklearn.metrics import roc_curve

METHODS = ("AD_P", "W_same_readout", "HiFusion", "LoFusion")
BUDGETS = (0.01, 0.02, 0.05, 0.10)
SEEDS = (17, 29, 43)
CONDITIONS = ("clean", "dim_070", "bright_130", "shift_12_m8")
CLASSES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    with Path(path).open() as f:
        return json.load(f)


def roc_coordinates(y, scores):
    y = np.asarray(y, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    assert set(y.tolist()) == {0, 1}
    assert np.isfinite(scores).all()
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    fp = np.rint(fpr * np.sum(y == 0)).astype(np.int64)
    tp = np.rint(tpr * np.sum(y == 1)).astype(np.int64)
    # Duplicate FPR values are vertical segments. Right-envelope means the
    # upper endpoint at each x; connecting these is a randomized diagnostic.
    xx = np.unique(fpr)
    yy = np.asarray([np.max(tpr[fpr == x]) for x in xx])
    return fpr, tpr, thresholds, fp, tp, xx, yy


def at_budget(y, scores, budget):
    fpr, tpr, threshold, fp, tp, xx, yy = roc_coordinates(y, scores)
    nneg, npos = int(np.sum(np.asarray(y) == 0)), int(np.sum(np.asarray(y) == 1))
    permitted_fp = int(math.floor(float(budget) * nneg + 1e-10))
    allowed = np.flatnonzero(fp <= permitted_fp)
    # First maximum makes tie breaking deterministic: minimum FPR, then the
    # highest threshold among coordinates with equally good recall.
    j = int(allowed[np.argmax(tpr[allowed])])
    selected = float(threshold[j])
    return {
        "requested_fpr": float(budget), "negative_count": nneg,
        "positive_count": npos, "permitted_fp": permitted_fp,
        "achieved_fp": int(fp[j]), "achieved_tp": int(tp[j]),
        "achieved_fpr": float(fpr[j]), "recall": float(tpr[j]),
        "sklearn_ge_threshold": selected if math.isfinite(selected) else "inf",
        "equivalent_strict_gt_threshold": float(np.nextafter(selected, -np.inf)) if math.isfinite(selected) else "inf",
        "interpolated_recall_diagnostic_only": float(np.interp(budget, xx, yy)),
    }


def tightened_at_budget(y, scores, budget, original_threshold):
    fpr, tpr, threshold, fp, tp, _, _ = roc_coordinates(y, scores)
    nneg = int(np.sum(np.asarray(y) == 0))
    permitted_fp = int(math.floor(float(budget) * nneg + 1e-10))
    # sklearn predicts >= threshold. A strict > original_threshold classifier
    # can only be tightened by choosing a sklearn threshold strictly above it.
    allowed = np.flatnonzero((fp <= permitted_fp) & (threshold > original_threshold))
    # Preserve as many of the original positive decisions as the FP cap permits;
    # this is the smallest necessary threshold increase, including recall-flat
    # intervals with additional normal positives.
    j = int(allowed[-1])
    threshold_gt = max(original_threshold, np.nextafter(float(threshold[j]), -np.inf))
    pred = np.asarray(scores) > threshold_gt
    assert np.all(~pred | (np.asarray(scores) > original_threshold))
    assert int(np.sum(pred & (np.asarray(y) == 0))) == int(fp[j])
    assert int(np.sum(pred & (np.asarray(y) == 1))) == int(tp[j])
    return {"requested_fpr": float(budget), "permitted_fp": permitted_fp,
            "achieved_fp": int(fp[j]), "achieved_tp": int(tp[j]),
            "achieved_fpr": float(fpr[j]), "recall": float(tpr[j]),
            "threshold_strict_gt": float(threshold_gt) if math.isfinite(threshold_gt) else "inf"}


def calibration_threshold(normal_scores, alpha):
    scores = np.sort(np.asarray(normal_scores, dtype=np.float64))
    rank = int(math.ceil((len(scores) + 1) * (1 - alpha)))
    return (float(scores[rank - 1]) if rank <= len(scores) else np.inf), rank


def self_test():
    count = 0
    cases = [
        ([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]),
        ([0, 0, 1, 1], [0.8, 0.6, 0.4, 0.2]),
        ([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]),
        ([0, 0, 1, 1], [0.8, 0.2, 0.8, 0.2]),
        ([0, 0, 0, 1, 1], [0.5, 0.2, 0.2, 0.8, 0.2]),
    ]
    rng = np.random.default_rng(32421)
    for _ in range(50):
        cases.append((np.array([0] * 10 + [1] * 13), rng.integers(0, 8, 23)))
    for y, scores in cases:
        y, scores = np.asarray(y), np.asarray(scores, dtype=np.float64)
        for alpha in (0, .01, .02, .05, .1, .25, .5, 1):
            got = at_budget(y, scores, alpha)
            direct = []
            for threshold in [-np.inf] + list(np.unique(scores)) + [np.inf]:
                pred = scores > threshold
                fp = int(np.sum(pred & (y == 0)))
                if fp <= got["permitted_fp"]:
                    direct.append((float(np.mean(pred[y == 1])), float(np.mean(pred[y == 0]))))
            best_recall = max(v[0] for v in direct)
            best_fpr = min(v[1] for v in direct if v[0] == best_recall)
            assert got["recall"] == best_recall
            assert got["achieved_fpr"] == best_fpr
            assert got["recall"] <= got["interpolated_recall_diagnostic_only"] + 1e-15
            count += 1
    # Mixed tie at 50% FPR cannot be split at 25% by a deterministic threshold.
    tied = at_budget([0, 0, 1, 1], [.8, .2, .8, .2], .25)
    assert tied["recall"] == 0 and tied["interpolated_recall_diagnostic_only"] == .25
    # In a 10-normal cell, 1%, 2%, and 5% are the same zero-FP allowance.
    for alpha in (.01, .02, .05):
        assert at_budget([0] * 10 + [1], list(range(11)), alpha)["permitted_fp"] == 0
    assert [calibration_threshold(range(50), a)[1] for a in BUDGETS] == [51, 50, 49, 46]
    assert math.isinf(calibration_threshold(range(50), .01)[0])
    for y, scores in cases:
        y, scores = np.asarray(y), np.asarray(scores, dtype=float)
        original_threshold = float(np.median(scores))
        for alpha in (.01, .05, .1, 1):
            got = tightened_at_budget(y, scores, alpha, original_threshold)
            direct = []
            for threshold in [original_threshold] + list(np.unique(scores[scores >= original_threshold])) + [np.inf]:
                pred = scores > threshold
                fp = int(np.sum(pred & (y == 0)))
                if fp <= got["permitted_fp"]:
                    direct.append(float(np.mean(pred[y == 1])))
            assert got["recall"] == max(direct)
            count += 1
    return {"status": "PASS", "brute_force_comparisons": count,
            "edge_checks": ["all tied", "mixed ties", "vertical ROC", "strict > vs >=", "discrete FP allowance", "right-envelope interpolation", "tightening only", "conformal rank"]}


def audit_inputs(source):
    receipt = read(source / "score_receipt.json")
    assert receipt["status"] == "SCORES_SEALED"
    hashes = {"score_receipt.json": sha(source / "score_receipt.json")}
    completion = read(source / "completion_receipt.json")
    assert hashes["score_receipt.json"] == completion["artifacts"]["score_receipt.json"]
    hashes["completion_receipt.json"] = sha(source / "completion_receipt.json")
    for name in ("protocol.json", "evaluationinput_seal.json"):
        assert sha(source / name) == receipt["artifacts"][name]
        hashes[name] = sha(source / name)
    inputseal = read(source / "evaluationinput_seal.json")
    hashes["evaluation/index.json"] = sha(source / "evaluation/index.json")
    assert hashes["evaluation/index.json"] == inputseal["artifacts"]["evaluation/index.json"]
    labels = {}
    for r in read(source / "evaluation/index.json"):
        k = (r["class_name"], r["image"], r["condition"])
        assert k not in labels
        labels[k] = int(r["label"])
    assert len(labels) == 3840
    groups = {}
    for cls in CLASSES:
        for seed in SEEDS:
            group = f"{cls}_s{seed}"
            gr = receipt["groups"][group]
            path = source / gr["receipt"]
            assert sha(path) == gr["sha256"]
            hashes[gr["receipt"]] = sha(path)
            sealed = read(path)
            assert sealed["protocol_sha256"] == hashes["protocol.json"]
            for name in ("index.json", "scores.json", "parameters.json"):
                rel = f"groups/{group}/{name}"
                hashes[rel] = sha(source / rel)
                assert hashes[rel] == sealed["artifacts"][name]
            index = read(path.parent / "index.json")
            scores = read(path.parent / "scores.json")
            params = read(path.parent / "parameters.json")
            assert len(index) == len(scores) == sealed["records"]
            assert sum(r["group"] == "normal_fit" for r in index) == 50
            assert sum(r["group"] == "normal_threshold" for r in index) == 50
            for i, (a, b) in enumerate(zip(index, scores)):
                assert b["index"] == i
                assert all(b[key] == val for key, val in a.items())
                assert b["class_name"] == cls and b["seed"] == seed
            groups[group] = (scores, params)
    assert len(groups) == 18
    return groups, labels, hashes


def run(source, output, protocol, expected_protocol_sha):
    start = time.perf_counter()
    assert sha(protocol) == expected_protocol_sha
    checks = self_test()
    groups, labels, inputs = audit_inputs(source)
    rows, baseline_matched, original, tightening, calibrated = [], [], [], [], []
    seen = set()
    for group, (records, params) in groups.items():
        cls, seedstring = group.rsplit("_s", 1)
        seed = int(seedstring)
        for condition in CONDITIONS:
            rr = [r for r in records if r["group"] == "test" and r["condition"] == condition]
            assert rr
            yy = np.array([labels[(cls, r["image"], condition)] for r in rr], dtype=np.int8)
            for r in rr:
                seen.add((cls, r["image"], condition))
            arrays = {m: np.array([r["scores"][m] for r in rr], dtype=float) for m in METHODS}
            threshold_records = [r for r in records if r["group"] == "normal_threshold"]
            assert len(threshold_records) == 50
            orig = {}
            for method in METHODS:
                pred = arrays[method] > params["arms"][method]["threshold"]
                orig[method] = {"original_recall": float(np.mean(pred[yy == 1])),
                                "original_fpr": float(np.mean(pred[yy == 0]))}
                original.append({"class_name": cls, "seed": seed, "condition": condition,
                                 "method": method, **orig[method]})
                for budget in BUDGETS:
                    rows.append({"class_name": cls, "seed": seed, "condition": condition,
                                 "method": method, **at_budget(yy, arrays[method], budget)})
                    threshold, rank = calibration_threshold([r["scores"][method] for r in threshold_records], budget)
                    pred = arrays[method] > threshold
                    calibrated.append({"class_name": cls, "seed": seed, "condition": condition,
                                       "method": method, "alpha": budget, "rank": rank,
                                       "threshold_strict_gt": threshold if math.isfinite(threshold) else "inf",
                                       "recall": float(np.mean(pred[yy == 1])),
                                       "fpr": float(np.mean(pred[yy == 0]))})
            for baseline in ("AD_P", "W_same_readout"):
                tighten = tightened_at_budget(yy, arrays["HiFusion"], orig[baseline]["original_fpr"], params["arms"]["HiFusion"]["threshold"])
                orig_gain = orig["HiFusion"]["original_recall"] - orig[baseline]["original_recall"]
                remaining = tighten["recall"] - orig[baseline]["original_recall"]
                tightening.append({"class_name": cls, "seed": seed, "condition": condition,
                                   "target_baseline": baseline, "original_HiFusion_recall": orig["HiFusion"]["original_recall"],
                                   "baseline_original_recall": orig[baseline]["original_recall"],
                                   "original_gain": orig_gain, "retained_gain": remaining,
                                   "retained_fraction": remaining / orig_gain if orig_gain > 1e-12 else "undefined_nonpositive_original_gain",
                                   **tighten})
                for method in METHODS:
                    baseline_matched.append({"class_name": cls, "seed": seed, "condition": condition,
                                             "method": method, "target_baseline": baseline,
                                             "baseline_original_recall": orig[baseline]["original_recall"],
                                             **at_budget(yy, arrays[method], orig[baseline]["original_fpr"])})
    assert len(seen) == 3840 and len(rows) == 72 * 4 * 4
    assert len(baseline_matched) == 72 * 4 * 2 and len(original) == 72 * 4
    assert len(tightening) == 72 * 2 and len(calibrated) == 72 * 4 * 4
    output.mkdir(parents=True, exist_ok=True)
    output_hashes = {}
    for name, data in (("independent_fixed_fpr_cells.csv", rows),
                       ("independent_baseline_fpr_cells.csv", baseline_matched),
                       ("independent_original_operating_points.csv", original),
                       ("independent_tightening_only_cells.csv", tightening),
                       ("independent_clean50_calibration_cells.csv", calibrated)):
        path = output / name
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader(); w.writerows(data)
        output_hashes[name] = sha(path)
    receipt = {"status": "INDEPENDENT_ROC_COMPLETE", "source": str(source),
               "script_sha256": sha(__file__), "protocol_sha256": expected_protocol_sha,
               "inputs": inputs, "outputs": output_hashes, "self_test": checks,
               "fixed_fpr_rows": len(rows), "baseline_fpr_rows": len(baseline_matched),
               "runtime": {"python": sys.executable, "version": platform.python_version(),
                           "numpy": np.__version__, "sklearn": sklearn.__version__},
               "CPU_seconds": time.perf_counter() - start, "GPU_used": False,
               "limitations": ["Test-label ROC diagnostics do not select deployable thresholds.",
                               "Interpolation is an exact-FPR randomized diagnostic, not an attainable deterministic threshold.",
                               "Seeds and conditions reuse the same original images.",
                               "Only compact sealed score/index/parameter artifacts needed; raw heatmaps intentionally not read."]}
    (output / "independent_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--source", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--protocol", type=Path)
    p.add_argument("--protocol-sha256")
    args = p.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    else:
        if any(x is None for x in (args.source, args.output, args.protocol, args.protocol_sha256)):
            p.error("real-data analysis requires source, output, protocol, and protocol-sha256")
        result = run(args.source.resolve(), args.output.resolve(), args.protocol.resolve(), args.protocol_sha256)
        print(json.dumps({k: result[k] for k in ("status", "fixed_fpr_rows", "baseline_fpr_rows", "CPU_seconds")}, indent=2))
