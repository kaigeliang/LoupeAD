"""Aggregate the frozen VisA12 Hi-versus-Lo spatial and region diagnostics."""
import argparse
from collections import Counter
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
from statistics import median

HI, LO = "HiFusion", "LoFusion"
STATES = ("Hi_only", "Lo_only", "both", "neither")
SEEDS = (17, 29, 43)


def attribution(rows, key):
    reports = [r[key] for r in rows]
    parts = tuple(reports[0]["shapley"])
    return dict(
        positive={part: sum(r["shapley"][part] > 1e-8 for r in reports) for part in parts},
        largest={part: sum(max(parts, key=r["shapley"].get) == part for r in reports) for part in parts},
        median={part: median(r["shapley"][part] for r in reports) for part in parts},
        gt_gt_outside=sum(r["shapley"]["gt"] > max(r["shapley"]["outside"], 1e-8) for r in reports),
        gt_only_cross_Lo_recipe=sum(r["hybrid_lo_recipe"]["gt_only"] > 0 for r in reports),
        outside_only_cross_Lo_recipe=sum(r["hybrid_lo_recipe"]["outside_only"] > 0 for r in reports),
        Hi_map_cross_Lo_recipe=sum(r["hybrid_lo_recipe"]["whole_Hi_map"] > 0 for r in reports),
        Lo_map_cross_Hi_recipe=sum(r["hybrid_hi_recipe"]["Lo_map"] > 0 for r in reports),
        gt_only_cross_Hi_recipe=sum(r["hybrid_hi_recipe"]["gt_only"] > 0 for r in reports),
        outside_only_cross_Hi_recipe=sum(r["hybrid_hi_recipe"]["outside_only"] > 0 for r in reports),
        margin_delta_median=median(r["hi_margin"] - r["lo_margin"] for r in reports))


def aggregate_regions(rows, kind):
    g = [r["region"][kind] for r in rows]
    output = dict(regions=sum(r["regions"] for r in rows), images=len(rows),
                  small_regions=sum(r["small_regions"] for r in rows))
    for k in ("hit", "joint", "small"):
        output[k] = {a: sum(r[k][a] for r in g) for a in (HI, LO)}
    for k in ("gained", "lost", "joint_gained", "joint_lost"):
        output[k] = sum(r[k] for r in g)
    for a in (HI, LO):
        output[a] = dict(
            images_with_region_hit=sum(r["hit"][a] > 0 for r in g),
            failure_exterior_hotspot=sum(r["hit"][a] == 0 and r["high_side_hit_outside"][a] for r in g),
            failure_no_hotspot=sum(r["hit"][a] == 0 and not r["high_side_hit_outside"][a] for r in g))
    assert output["gained"] - output["lost"] == output["hit"][HI] - output["hit"][LO]
    assert output["joint_gained"] - output["joint_lost"] == output["joint"][HI] - output["joint"][LO]
    return output


def summarize(rows):
    anomalous = {s: [r for r in rows if r["state"] == s] for s in STATES}
    h = anomalous["Hi_only"]
    result = dict(n=len(rows), image_transitions={s: len(v) for s, v in anomalous.items()})
    if h:
        result["Hi_only_geometry"] = {
            "gt": attribution(h, "attribution"),
            "gt_plus_3px": attribution(h, "halo_attribution"),
            "hi_peak_in_gt": sum(r["peak_in_gt"][HI] for r in h),
            "lo_peak_in_gt": sum(r["peak_in_gt"][LO] for r in h),
            "hi_gt_pixels_in_top1_median": median(r["top_gt_pixels"][HI] for r in h),
            "lo_gt_pixels_in_top1_median": median(r["top_gt_pixels"][LO] for r in h),
            "hi_gt_pixels_in_top1_more": sum(r["top_gt_pixels"][HI] > r["top_gt_pixels"][LO] for r in h),
            "hi_active_branch": dict(Counter(r["active_branch"][HI] for r in h)),
            "unique_images": len({r["image"] for r in h}),
            "seeds_per_image_histogram": dict(Counter(Counter(r["image"] for r in h).values())),
        }
    for kind in ("rank49", "matched"):
        pieces = {s: aggregate_regions(v, kind) for s, v in anomalous.items()}
        overall = aggregate_regions(rows, kind)
        terms = {s: block["joint"][HI] - block["joint"][LO] for s, block in pieces.items()}
        assert sum(terms.values()) == overall["joint_gained"] - overall["joint_lost"]
        assert terms["neither"] == 0
        per_cell = [aggregate_regions(list(v), kind)
                    for _, v in groupby(
                        sorted(rows, key=lambda r: (r["category"], r["seed"])),
                        lambda r: (r["category"], r["seed"]))]
        macro = {a: sum(c["joint"][a] / c["regions"] for c in per_cell) / len(per_cell) for a in (HI, LO)}
        result[kind] = dict(total=overall, states=pieces, joint_delta_terms=terms,
                            macro_joint=macro)
    return result


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    datasets = {}
    all_matched = []
    source_digests = {}
    for name in ("original", "added"):
        path = getattr(args, name)
        with gzip.open(path, "rt") as f:
            blob = json.load(f)
        assert blob["cohort"] == name and len(blob["rows"]) == 1800
        assert blob["source_sha256"] == sha(Path(__file__).with_name("audit_visa12_hifusion_support.py"))
        source_digests[name] = sha(path)
        datasets[name] = blob["rows"]
        all_matched.extend(blob["matched"])
    datasets["all"] = datasets["original"] + datasets["added"]
    assert len({(r["image"], r["seed"]) for r in datasets["all"]}) == 3600
    matched_shortfalls = [
        {"category": m["category"], "seed": m["seed"], "arm": arm, "realized": n, "budget": m["budget"]}
        for m in all_matched for arm, n in m["realized_fp"].items() if n != m["budget"]]
    out = dict(
        provenance={"cohort_input_sha256": source_digests, "source_sha256": sha(Path(__file__)),
                    "new_model_forwards": 0, "training_updates": 0},
        cohorts={c: summarize(rows) for c, rows in datasets.items()},
        by_seed={c: {s: summarize([r for r in rows if r["seed"] == s]) for s in SEEDS}
                 for c, rows in datasets.items()},
        by_category={c: summarize([r for r in datasets["all"] if r["category"] == c])
                     for c in sorted({r["category"] for r in datasets["all"]})},
        matched_pixel_cells=len(all_matched), matched_pixel_shortfalls=matched_shortfalls,
    )
    args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "added", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
