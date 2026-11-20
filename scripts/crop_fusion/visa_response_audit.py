"""Attribute VisA alarm changes and local score contributions on sealed crop maps."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ARMS = ("W_map_top1", "LoFusion_K", "CropFusion_K")
MAP_KEYS = ("AD_official", "LoFusion_K", "CropFusion_K")
PAIRS = ((0, 2), (0, 1), (1, 2))
OLD_ARMS = ("W_same_readout", "LoFusion", "HiFusion")
CONDITIONS = ("clean", "dim_070", "bright_130", "shift_12_m8")
CLASSES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
N_NORMAL = {"candle": 100, "capsules": 60}
HOME = Path("/data/disk1/home/kgliang033")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, expected=None):
    if expected is not None and sha(path) != expected:
        raise ValueError(f"SHA mismatch: {path}")
    return json.loads(path.read_text())


def key(row):
    return row["class_name"], row["image"]


def unique_index(rows, identity):
    result = {identity(row): row for row in rows}
    assert len(rows) == len(result)
    return result


def state(s0, s1, t0, t1):
    """Four strict comparisons; buckets apply to final TN-to-FP switches."""
    old, new = s0 > t0, s1 > t1
    score, threshold = s1 > t0, s0 > t1
    if old or not new:
        bucket = ""
    elif score and threshold:
        bucket = "either"
    elif score:
        bucket = "score_only_sufficient"
    elif threshold:
        bucket = "threshold_only_sufficient"
    else:
        bucket = "both_needed"
    return old, new, score, threshold, bucket


def roi_transfer(m0, m1, roi0, roi1, s0, s1):
    """Measure the response delta at fixed coordinates on each arm's top support."""
    old_roi_delta = float((m1[roi0] - m0[roi0]).mean())
    new_roi_delta = float((m1[roi1] - m0[roi1]).mean())
    old_displacement_gain = s1 - float(m1[roi0].mean())
    new_displacement_cost = s0 - float(m0[roi1].mean())
    assert old_displacement_gain >= -1e-12 and new_displacement_cost >= -1e-12
    assert abs(s1 - s0 - (old_roi_delta + old_displacement_gain)) < 1e-12
    assert abs(s1 - s0 - (new_roi_delta - new_displacement_cost)) < 1e-12
    return dict(old_roi_delta=old_roi_delta, new_roi_delta=new_roi_delta,
                new_displacement_cost=new_displacement_cost, old_displacement_gain=old_displacement_gain,
                roi_overlap_fraction=np.intersect1d(roi0, roi1, assume_unique=True).size / roi0.size)


def pilot(evidence, raw_maps, contract):
    score_seal = read(evidence / "score_seal.json", contract["pilot_score_seal"])
    eval_seal = read(evidence / "evaluation_seal.json", contract["pilot_evaluation_seal"])
    scores = read(evidence / "scores.json", score_seal["files"]["scores.json"])
    thresholds = read(evidence / "thresholds.json", score_seal["files"]["thresholds.json"])
    map_index = read(evidence / "maps.json", score_seal["files"]["maps.json"])
    results = read(evidence / "image_evaluation.json", eval_seal["image_evaluation.json"])
    eval_index = unique_index([r for r in results if r["dataset"] == "visa"],
                              lambda r: (key(r), r["arm"]))
    maps = unique_index([r for r in map_index if r["dataset"] == "visa"], key)
    test = unique_index([r for r in scores if r["dataset"] == "visa" and r["role"] == "test"], key)
    assert len(test) == 264 and test.keys() == maps.keys()
    for cls in ("candle", "pcb1"):
        calibration = [r for r in scores if r["dataset"] == "visa" and r["class_name"] == cls
                       and r["role"] == "calibration"]
        assert len(calibration) == len({key(r) for r in calibration}) == 20
        assert not test.keys() & {key(r) for r in calibration}
        for arm in ARMS:
            values = [r["scores"][arm] for r in calibration]
            assert abs(np.quantile(values, .95, method="linear") - thresholds["visa/" + cls][arm]) < 1e-12

    details, labels, flags = [], Counter(), defaultdict(Counter)
    maps_verified = 0
    for (cls, image), row in sorted(test.items()):
        s = [row["scores"][arm] for arm in ARMS]
        t = [thresholds["visa/" + cls][arm] for arm in ARMS]
        evaluation = [eval_index[(cls, image), arm] for arm in ARMS]
        label = evaluation[0]["label"]
        labels[cls, label] += 1
        assert all((score, threshold, label, int(score > threshold)) ==
                   (e["score"], e["threshold"], e["label"], e["pred"])
                   for score, threshold, e in zip(s, t, evaluation, strict=True))
        for i, j in PAIRS:
            old, new, *_ = state(s[i], s[j], t[i], t[j])
            flags[cls, i, j][label, old, new] += 1
        if label != 0:
            continue

        entry = maps[cls, image]
        path = raw_maps / entry["path"]
        assert sha(path) == entry["sha256"]
        maps_verified += 1
        with np.load(path, allow_pickle=False) as archive:
            arrays = [archive[k] for k in MAP_KEYS]
        shape = arrays[0].shape
        assert len(shape) == 2 and all(a.shape == shape and a.dtype == np.float64
                                      and np.isfinite(a).all() for a in arrays)
        flat = [a.ravel() for a in arrays]
        n = max(1, flat[0].size // 100)
        rois = [np.argpartition(a, a.size - n)[-n:] for a in flat]
        assert all(abs(float(a[roi].mean()) - v) < 1e-12 for a, roi, v in zip(flat, rois, s, strict=True))
        for i, j in PAIRS:
            old, new, score, threshold, bucket = state(s[i], s[j], t[i], t[j])
            spatial = roi_transfer(flat[i], flat[j], rois[i], rois[j], s[i], s[j])
            details.append(dict(class_name=cls, image=image, baseline=ARMS[i], candidate=ARMS[j],
                                s0=s[i], s1=s[j], t0=t[i], t1=t[j], d00=int(old), d11=int(new),
                                d10=int(score), d01=int(threshold), new_fp_bucket=bucket, **spatial))
    assert labels == Counter({("candle", 0): 100, ("candle", 1): 32, ("pcb1", 0): 100, ("pcb1", 1): 32})
    assert maps_verified == 200
    rows = []
    for i, j in PAIRS:
        for name in ("candle", "pcb1", "visa_total"):
            picked = [d for d in details if d["baseline"] == ARMS[i] and d["candidate"] == ARMS[j]
                      and (d["class_name"] == name or name == "visa_total")]
            new_fp = [d for d in picked if d["new_fp_bucket"]]
            stable_tn = [d for d in picked if d["d00"] == d["d11"] == 0]
            counts = Counter()
            for cls in (("candle", "pcb1") if name == "visa_total" else (name,)):
                counts.update(flags[cls, i, j])
            rows.append(dict(class_name=name, baseline=ARMS[i], candidate=ARMS[j], new_fp=len(new_fp),
                             removed_fp=counts[0, True, False], rescued=counts[1, False, True],
                             lost_tp=counts[1, True, False], buckets=dict(Counter(d["new_fp_bucket"] for d in new_fp)),
                             nonincrease=sum(d["s1"] <= d["s0"] for d in new_fp),
                             spatial={g: spatial_summary(rr, contract["spatial_epsilon"])
                                      for g, rr in (("new_fp", new_fp), ("stable_tn", stable_tn))}))
    return {"verified_normal_maps": maps_verified, "comparisons": rows}, details


def spatial_summary(rows, eps):
    return {"n": len(rows),
            **{k: {"positive": sum(r[k] > eps for r in rows),
                   "median": statistics.median(r[k] for r in rows) if rows else None}
               for k in ("old_roi_delta", "new_roi_delta", "roi_overlap_fraction")}}


def old_six(source, contract):
    root = read(source / "score_receipt.json", contract["old_score_receipt"])
    frozen_input = read(source / "evaluationinput_seal.json", root["artifacts"]["evaluationinput_seal.json"])
    eval_index = read(source / "evaluation/index.json", frozen_input["artifacts"]["evaluation/index.json"])
    eval_keys = unique_index(eval_index, lambda r: (key(r), r["condition"]))
    assert len(eval_keys) == 3840
    metrics_path = source / "evaluation/results/image_metrics.csv"
    assert sha(metrics_path) == contract["old_image_metrics"]
    with metrics_path.open(newline="") as f:
        prior = unique_index(list(csv.DictReader(f)), lambda r: (r["class_name"], int(r["seed"]), r["condition"], r["arm"]))
    cells = []
    for cls in CLASSES:
        for seed in (17, 29, 43):
            group = f"{cls}_s{seed}"
            bound = root["groups"][group]
            receipt = read(source / bound["receipt"], bound["sha256"])
            folder = source / "groups" / group
            scores = read(folder / "scores.json", receipt["artifacts"]["scores.json"])
            index = read(folder / "index.json", receipt["artifacts"]["index.json"])
            parameters = read(folder / "parameters.json", receipt["artifacts"]["parameters.json"])
            assert len(scores) == len(index) == receipt["records"]
            assert all(row["index"] == j and all(row[k] == v for k, v in ix.items())
                       for j, (row, ix) in enumerate(zip(scores, index, strict=True)))
            calibration = [r for r in scores if r["group"] == "normal_threshold"]
            assert len(calibration) == len({r["image"] for r in calibration}) == 50
            tests = unique_index([r for r in scores if r["group"] == "test"],
                                 lambda r: (key(r), r["condition"]))
            assert tests.keys() == {k for k in eval_keys if k[0][0] == cls}
            for arm in OLD_ARMS:
                threshold = parameters["arms"][arm]["threshold"]
                assert sorted(r["scores"][arm] for r in calibration)[48] == threshold
                clean = {k: r["scores"][arm] > threshold for (k, c), r in tests.items() if c == "clean"}
                for condition in CONDITIONS:
                    by_label = Counter()
                    for (k, c), row in tests.items():
                        if c != condition:
                            continue
                        value = row["scores"][arm]
                        assert math.isfinite(value)
                        label = int(eval_keys[k, c]["label"])
                        assert label == int(eval_keys[k, "clean"]["label"])
                        by_label[label, clean[k], value > threshold] += 1
                    normal = sum(n for (y, _, _), n in by_label.items() if y == 0)
                    assert normal == N_NORMAL.get(cls, 50)
                    fp = by_label[0, False, True] + by_label[0, True, True]
                    tp = by_label[1, False, True] + by_label[1, True, True]
                    old = prior[cls, seed, condition, arm]
                    assert fp == int(old["FP"]) and tp == int(old["TP"])
                    cells.append(dict(class_name=cls, seed=seed, arm=arm, condition=condition,
                                      normal=normal, fp=fp, new_fp=by_label[0, False, True],
                                      removed_fp=by_label[0, True, False], rescued=by_label[1, False, True],
                                      lost_tp=by_label[1, True, False]))
    return cells


def main():
    p = argparse.ArgumentParser()
    for name in ("contract", "output", "pilot-evidence", "pilot-maps", "old-six"):
        p.add_argument("--" + name, type=Path)
    args = p.parse_args()
    contract = read(args.contract)
    assert sha(Path(__file__)) == contract["source_sha256"]
    args.output.mkdir(exist_ok=False)
    if args.pilot_evidence:
        assert args.pilot_maps
        summary, details = pilot(args.pilot_evidence, args.pilot_maps, contract)
        with (args.output / "pilot_normal_rows.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(details[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(details)
        summary["details_sha256"] = sha(args.output / "pilot_normal_rows.csv")
        (args.output / "pilot.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if args.old_six:
        cells = old_six(args.old_six, contract)
        (args.output / "old_six.json").write_text(json.dumps(cells, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
