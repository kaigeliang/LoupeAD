"""Verify all replay receipts and compute the paired class bootstrap."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("q0r0", "q0r1", "q1r0", "q1r1")
SEEDS = (0, 1, 2)
METRICS = ("pixel_ap", "image_auroc")
CONTRASTS = ("whole_effect", "window_effect", "interaction")
EPS = 1e-12


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, o):
    path.write_text(json.dumps(o, indent=2, allow_nan=False) + "\n")


def csvfile(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def direction(a, b):
    if abs(a) <= EPS or abs(b) <= EPS:
        return "zero_in_at_least_one"
    if a > 0 and b > 0:
        return "both_positive"
    if a < 0 and b < 0:
        return "both_negative"
    return "expected_reversal" if a < 0 else "opposite_reversal"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cells", type=Path)
    args = parser.parse_args()
    cell_dir = args.cells
    proto, code = sha(HERE/"PROTOCOL.md"), sha(HERE/"replay.py")
    receipt = read(cell_dir/"production_receipt.json")
    assert receipt["status"] == "REPLAY_COMPLETE" and receipt["new_encoder_forwards"] == 0
    assert (receipt["protocol_sha256"], receipt["script_sha256"]) == (proto, code)
    src = receipt["inputs"]
    frozen = HERE.parent / "mvtec_course_20261118"
    orig_fused = HERE.parent / "hifusion_compute_mvtec_20261118/mvtec_results.json"
    whole = HERE.parent / "mvtec_crop_retrieval_20261118/dino_cached_metrics/results.json"
    manifest = read(frozen/"manifest.json")
    assert src["manifest"] == sha(frozen/"manifest.json") == read(frozen/"frozen_receipt.json")["manifest_sha256"]
    assert src["ground_truth"] == read(frozen/"frozen_receipt.json")["ground_truth_sha256"]
    assert (src["fused_results"], src["whole_results"]) == (sha(orig_fused), sha(whole))
    assert src["source_factorial_seal"] == read(orig_fused)["producer_seal_sha256"]
    assert src["source_seal"] == read(whole)["source_seal_sha256"]
    classes = receipt["classes"]
    assert classes == list(manifest["classes"]) and len(classes) == 15
    availability = cell_dir/"input_availability.json"
    assert receipt["input_availability_sha256"] == sha(availability)
    assert read(availability) == {"missing_npz": [], "classes": 15, "queries_expected": 2025}
    table, fused, wholeonly = [], [], []
    for c in classes:
        path = cell_dir/(c+".json")
        assert receipt["class_files_sha256"][c] == sha(path)
        r = read(path)
        assert r["inputs"] == src and r["category"] == c
        assert (r["protocol_sha256"],r["script_sha256"]) == (proto,code)
        cdata = manifest["classes"][c]
        assert [x[0] for x in r["grid_sha256_per_query"]] == cdata["seeds"]["0"]["4"]["calibration"] + cdata["test"]
        assert {(v["seed"],v["arm"]) for v in r["records"]} == {(s,a) for s in SEEDS for a in ARMS}
        assert len(r["records"]) == 12 and all(v["class"]==c and v["k"]==4 for v in r["records"])
        assert len(r["fused_checks"]) == 12 and len(r["whole_checks"]) == 3
        table.extend(r["records"])
        fused.extend({"class":c, **v} for v in r["fused_checks"])
        wholeonly.extend({"class":c, **v} for v in r["whole_checks"])
    assert len(table) == len(fused) == 180 and len(wholeonly) == 45
    metric_index = {(v["class"],v["seed"],v["arm"]): v for v in table}
    boot = np.random.default_rng(20261118).integers(0,15,size=(10000,15))
    summary, class_rows, signs = [], [], {}
    for metric in METRICS:
        values = np.array([[[metric_index[c,s,a][metric] for a in ARMS] for s in SEEDS] for c in classes])
        assert values.shape == (15,3,4) and np.isfinite(values).all()
        data = values.mean(axis=1)
        e_whole = data[:,1] - data[:,0]
        e_window = data[:,3] - data[:,2]
        d = e_window - e_whole
        labels = [direction(a,b) for a,b in zip(e_whole,e_window)]
        names = ("both_positive","both_negative","expected_reversal","opposite_reversal","zero_in_at_least_one")
        signs[metric] = {x:labels.count(x) for x in names}
        signs[metric]["same_sign"] = signs[metric]["both_positive"] + signs[metric]["both_negative"]
        signs[metric]["reversals_total"] = signs[metric]["expected_reversal"] + signs[metric]["opposite_reversal"]
        assert sum(signs[metric][x] for x in names) == 15
        by_category = np.column_stack([data, e_whole, e_window, d])
        for metric_name, v in zip(ARMS + CONTRASTS, by_category.T):
            lo, hi = np.quantile(v[boot].mean(axis=1), [.025,.975])
            summary.append({"k":4, "metric":metric, "contrast":metric_name, "mean":float(v.mean()),
                            "ci95_low":float(lo), "ci95_high":float(hi), "positive_classes":int((v>EPS).sum()),
                            "negative_classes":int((v<-EPS).sum()), "near_zero_classes":int((abs(v)<=EPS).sum())})
        for c, values, label in zip(classes, by_category, labels):
            class_rows.append({"class":c,"k":4,"metric":metric, **dict(zip(ARMS + CONTRASTS, map(float, values))),
                               "direction":label})
    max_fused = {m:max(v["absolute_difference"][m] for v in fused) for m in METRICS}
    max_whole = {m:max(v["absolute_difference"][m] for v in wholeonly) for m in METRICS}
    assert max(max_fused.values()) <= 1e-9 and max(max_whole.values()) <= 1e-9
    delta = [abs(v["pixel_ap"] - v["pixel_ap_131072"]) for v in table]
    csvfile(HERE/"class_seed.csv", table)
    csvfile(HERE/"paired_classes.csv",class_rows)
    csvfile(HERE/"paired_results.csv",summary)
    save(HERE/"summary.json", {"status":"COMPLETE", "k":4,"categories":15,"seed_order":SEEDS,
                              "unit":"fractions; contrasts are absolute differences",
                              "class_bootstrap":{"resamples":10000,"rng":20261118,"unit":"class, after averaging 3 seeds"},
                              "macro":summary,"class_directions":signs})
    save(HERE/"receipt.json", {"status":"COMPLETE", "categories":15,"seed_arm_rows":len(table),
                               "max_ap_bin_difference":max(delta),"count_over_0_001":sum(d>.001 for d in delta),
                               "fused_anchor_cells":len(fused), "whole_anchor_cells":len(wholeonly),
                               "fused_anchor_max_abs_difference":max_fused,"whole_anchor_max_abs_difference":max_whole,
                               "production_receipt_sha256":sha(cell_dir/"production_receipt.json"),
                               "protocol_sha256":proto, "replay_sha256":code,"summarizer_sha256":sha(Path(__file__)),
                               "source":src, "new_encoder_forwards":0})


if __name__ == "__main__":
    main()
