"""Summarize VisA12 fixed calibration-only pixel thresholds and test transfer."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

ARMS = ("HiFusion", "LoFusion")
GATES = ("ungated", "image5fp", "image_calibrated")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_gate(rows, gate):
    n = sum(v["regions"] for v in rows)
    small = sum(v["small_regions"] for v in rows)
    counts = {"all": n, "small": small}
    for arm in ARMS:
        counts[arm] = {
            "hits": sum(v["measures"][gate]["hits"][arm] for v in rows),
            "small_hits": sum(v["measures"][gate]["small_hits"][arm] for v in rows),
            "hit_images": sum(v["measures"][gate]["hits"][arm] > 0 for v in rows),
        }
    h, l = (sum(v["measures"][gate][f"{a}_only_regions"] for v in rows) for a in ("hi", "lo"))
    assert h - l == counts["HiFusion"]["hits"] - counts["LoFusion"]["hits"]
    return dict(**counts, hi_only_regions=h, lo_only_regions=l)


def summary(cells):
    anomalies = [v for c in cells for v in c["anomalies"]]
    denoms = [len(c["normal_ids"]) * c["pixels_per_normal"] for c in cells]
    test_fp = {}
    for arm in ARMS:
        flags = [sum(c["normal_fp_pixels"][arm]) for c in cells]
        assert all(len(c["normal_ids"]) == len(c["normal_fp_pixels"][arm]) for c in cells)
        test_fp[arm] = dict(fp=sum(flags), pixels=sum(denoms), pooled=sum(flags) / sum(denoms),
                            macro=mean(n / d for n, d in zip(flags, denoms, strict=True)),
                            per_image_fp={key: sum(op(v) for c in cells for v in c["normal_fp_pixels"][arm])
                                          for key, op in (("nonzero", lambda v: v > 0), ("total", lambda _: 1))})
    outputs = dict(anomaly_image_seed_rows=len(anomalies), regions=sum(v["regions"] for v in anomalies),
                   test_normal_pixel_false_positives=test_fp, gates={})
    for gate in GATES:
        pooled = score_gate(anomalies, gate)
        parts = [score_gate(c["anomalies"], gate) for c in cells]
        macro = {a: mean(p[a]["hits"] / p["all"] for p in parts) for a in ARMS}
        macro_small = {a: mean(p[a]["small_hits"] / p["small"] for p in parts if p["small"]) for a in ARMS}
        extra = {}
        if gate != "ungated":
            hi_only = [v for v in anomalies if v["image_alarm"][gate]["HiFusion"]
                       and not v["image_alarm"][gate]["LoFusion"]]
            extra = dict(hi_only_image_alarm=dict(count=len(hi_only), hits=sum(
                v["measures"][gate]["hits"]["HiFusion"] > 0 for v in hi_only)),
                         image_FP_TP={a: dict(FP=sum(c["image_FP"][gate][a] for c in cells),
                                              TP=sum(v["image_alarm"][gate][a] for v in anomalies)) for a in ARMS})
        outputs["gates"][gate] = dict(pooled=pooled, macro=macro, macro_small=macro_small,
                                      cell_wins=sum(p["HiFusion"]["hits"] > p["LoFusion"]["hits"] for p in parts),
                                      cell_ties=sum(p["HiFusion"]["hits"] == p["LoFusion"]["hits"] for p in parts),
                                      **extra)
    return outputs


def main(args):
    all_rows, receipts, cal_rows = [], {}, []
    for cohort in ("original", "added"):
        directory = args.input / cohort
        path = directory / "test.json.gz"
        with gzip.open(path, "rt") as f:
            test = json.load(f)
        threshold = directory / "thresholds.json"
        cutoffs = json.loads(threshold.read_text())
        assert cutoffs["cohort"] == test["cohort"] == cohort
        assert test["threshold_sha256"] == sha(threshold)
        assert test["source_sha256"] == sha(Path(__file__).with_name("evaluate_visa12_calibrated_pixels.py"))
        receipts[cohort] = dict(threshold_sha256=sha(threshold), test_sha256=sha(path))
        cal_rows.extend(cutoffs["rows"])
        prior_path = args.prior / cohort / "metrics.json"
        assert test["metrics_sha256"] == cutoffs["metrics_sha256"] == sha(prior_path)
        prior = json.loads(prior_path.read_text())
        prior_cells = {(r["category"], r["seed"]): r for r in prior["rows"]}
        assert len(test["rows"]) == len(prior_cells) == 18
        for row in test["rows"]:
            row["cohort"] = cohort
            original = prior_cells[row["category"], row["seed"]]
            row["image_FP"] = {
                gate: {arm: original["image"][arm][old]["FP"] for arm in ARMS}
                for gate, old in (("image5fp", "fixed_fp"), ("image_calibrated", "rank49"))}
            all_rows.append(row)
    assert len({(r["category"], r["seed"]) for r in all_rows}) == len(cal_rows) == 36
    assert sum(len(r["anomalies"]) for r in all_rows) == 3600
    cohorts = {"all": all_rows, **{c: [r for r in all_rows if r["cohort"] == c] for c in ("original", "added")}}
    by_category = defaultdict(list)
    for row in all_rows:
        by_category[row["category"]].append(row)
    shortfalls = [[r["category"], r["seed"], a, v] for r in cal_rows
                  for a, v in r["realized_fp"].items() if v != r["budget"]]
    result = dict(cohorts={c: summary(rows) for c, rows in cohorts.items()},
                  by_seed={g: {s: summary([r for r in group if r["seed"] == s])
                               for s in (17, 29, 43)} for g, group in cohorts.items()},
                  by_category={c: summary(rows) for c, rows in sorted(by_category.items())},
                  by_cell={f"{c['category']}_s{c['seed']}": summary([c]) for c in all_rows},
                  calibration_exact_arm_cells=72-len(shortfalls), calibration_shortfalls=shortfalls,
                  provenance=receipts, source_sha256=sha(Path(__file__)))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "prior", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    main(p.parse_args())
