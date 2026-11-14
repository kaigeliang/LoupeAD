"""Summarize paired clean VisA12 HiFusion, Whole and LoFusion comparisons."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from evaluate_visa12_hifusion import PIXEL_METRICS, fixed_budget
from run_visa12_hifusion import ARMS, MANIFEST_SHA, SEEDS, load_protocol

PAIRS = (("HiFusion", "W_same_readout"), ("LoFusion", "W_same_readout"), ("HiFusion", "LoFusion"))
REGION_METRICS = ("component_any_hit", "component_mean_coverage", "gated_component_any_hit",
                  "small_component_any_hit", "normal_image_pixel_fpr")


def mean(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def sum_dicts(inputs):
    values = list(inputs)
    return {k: sum(d[k] for d in values) for k in values[0]}


def arm_summary(rows, arm):
    image = {op: {k: mean([r["image"][arm][op][k] for r in rows])
                  for k in ("recall", "fpr", "auroc", "ap")} for op in ("fixed_fp", "rank49")}
    for op, metrics in image.items():
        metrics["counts_by_seed"] = {
            str(seed): {key: sum(r["image"][arm][op][key] for r in rows if r["seed"] == seed)
                        for key in ("TP", "FN", "FP", "TN")} for seed in SEEDS}
    pixel = {k: mean([r["pixel"][arm][k] for r in rows]) for k in PIXEL_METRICS + REGION_METRICS}
    return dict(image=image, pixel=pixel)


def paired_audit(rows, samples, scores):
    per_category = {}
    for r in rows:
        category, seed = r["category"], r["seed"]
        block = scores[category]
        y = np.array([samples[im]["label"] for im in block["images"]], dtype=bool)
        assert int(y.sum()) == r["positive"] and int((~y).sum()) == r["normal"]
        detections = {}
        for arm in ARMS:
            v = np.asarray(block["seeds"][str(seed)][arm])
            assert v.shape == y.shape and np.isfinite(v).all()
            threshold, tie = fixed_budget(y, v)
            key = r["image"][arm]["fixed_fp"]
            assert r["image"][arm]["fixed_fp_boundary_tie"] == tie and key["threshold"] == threshold
            hits = v > threshold
            assert int(hits[y].sum()) == key["TP"] and int(hits[~y].sum()) == key["FP"]
            detections[arm] = hits[y].astype(np.int8)
        per_category.setdefault(category, {})[seed] = detections
    return per_category


def conditional_intervals(categories, detections, reps=10000):
    """Paired image bootstrap with the realized normal-pool thresholds held fixed."""
    rng = np.random.default_rng(20261114)
    deltas = np.zeros((reps, len(PAIRS)), dtype=np.float64)
    for choices in (detections[c] for c in sorted(categories)):
        paired = np.stack(
            [np.mean([choices[seed][a] - choices[seed][b] for seed in SEEDS], axis=0)
             for a, b in PAIRS], axis=1)
        indices = rng.integers(len(paired), size=(reps, len(paired)))
        deltas += paired[indices].mean(axis=1) / len(categories)
    return {f"{a}_vs_{b}": np.quantile(deltas[:, i], [.025, .975]).tolist()
            for i, (a, b) in enumerate(PAIRS)}


def summarize(rows, detections):
    classes = sorted({r["category"] for r in rows})
    assert len(rows) == len(classes) * len(SEEDS)
    comparisons = {}
    for a, b in PAIRS:
        key = f"{a}_vs_{b}"
        comparisons[key] = {
            "by_seed": {str(seed): sum_dicts(r["transitions"][key] for r in rows if r["seed"] == seed)
                        for seed in SEEDS},
            "joint_by_seed": {str(seed): sum_dicts(r["region_transitions"][key] for r in rows if r["seed"] == seed)
                              for seed in SEEDS},
            "cell_wins": {
                "TP": sum(r["image"][a]["fixed_fp"]["TP"] > r["image"][b]["fixed_fp"]["TP"] for r in rows),
                **{k: sum(r["pixel"][a][k] > r["pixel"][b][k] for r in rows) for k in PIXEL_METRICS}},
        }
    return dict(classes=classes, test_positive=sum(r["positive"] for r in rows if r["seed"] == SEEDS[0]),
                test_normal=sum(r["normal"] for r in rows if r["seed"] == SEEDS[0]),
                arms={a: arm_summary(rows, a) for a in ARMS}, comparisons=comparisons,
                conditional_fixed_fp_recall_delta_95=conditional_intervals(classes, detections))


def main(args):
    core, full, archive, specs = load_protocol(args.frozen, args.manifest, args.archive_manifest)
    payloads, scores = [], {}
    for expected in ("original", "added"):
        directory = getattr(args, expected)
        payload = core.read(directory / "metrics.json")
        scorefile = directory / "test_scores.json.gz"
        assert payload["cohort"] == expected and core.sha(scorefile) == payload["test_scores_sha256"]
        assert payload["evaluator_sha256"] == core.sha(Path(__file__).with_name("evaluate_visa12_hifusion.py"))
        payloads.append(payload)
        with gzip.open(scorefile, "rt") as f:
            new_scores = json.load(f)
        assert not (new_scores.keys() & scores.keys())
        assert all(v["images"] == specs[k]["test"] and set(v["seeds"]) == set(map(str, SEEDS))
                   for k, v in new_scores.items())
        scores.update(new_scores)
    rows = [r for payload in payloads for r in payload["rows"]]
    assert len(rows) == len({(r["category"], r["seed"]) for r in rows}) == 36
    assert set(scores) == set(specs)
    samples = {s["image"]: s for s in full["samples"] if s["role"] == "test"}
    detections = paired_audit(rows, samples, scores)
    groups = {"original": set(archive["classes"]), "added": set(specs) - set(archive["classes"]), "all": set(specs)}
    body = {name: summarize([r for r in rows if r["category"] in group], detections) for name, group in groups.items()}
    by_class = {c: summarize([r for r in rows if r["category"] == c], detections) for c in specs}
    ties = [[r["category"], r["seed"], a] for r in rows for a in ARMS if r["image"][a]["fixed_fp_boundary_tie"]]
    core.save(args.output, dict(scope="clean historical category extension", manifest_sha256=MANIFEST_SHA,
              cohorts=body, by_class=by_class, fixed_fp_boundary_ties=ties,
              bootstrap="10000 draws; class-stratified paired anomaly image bootstrap; fixed realized thresholds and fixed seeds",
              missing_448_mask=[i for r in rows if r["seed"] == SEEDS[0] for i in r["missing_gt"]],
              max_histogram_difference=max(r["pixel"][a]["histogram_max_abs_delta"] for r in rows for a in ARMS),
              max_independent_score_replay_error=max(r["score_max_abs_error"][a] for r in rows for a in ARMS),
              summary_source_sha256=core.sha(Path(__file__)),
              input_sha256={c: core.sha(getattr(args, c) / "metrics.json") for c in ("original", "added")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "manifest", "archive-manifest", "original", "added", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
