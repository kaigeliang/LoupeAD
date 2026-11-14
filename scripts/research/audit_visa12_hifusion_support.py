"""Reconstruct the image and region advantage of HiFusion from sealed W/H/L maps."""
import argparse
import gzip
import json
import math
from pathlib import Path

from evaluate_visa12_hifusion import ARCHIVE_SCORE_SHA, added_group, added_masks, archive_group
from run_visa12_hifusion import SEEDS, load_protocol

import numpy as np
from scipy.ndimage import binary_dilation, maximum

HI, LO = "HiFusion", "LoFusion"
ARMS = (HI, LO)
PARTS = ("gt", "outside", "fit", "image_threshold")
PIXEL_FPR_DENOMINATOR = 20_000


def selected_maps(raw, scales):
    w, h, low = raw
    shared = .5 * w / scales["W"]["iqr"]
    return {HI: shared + .5 * h / scales["H"]["iqr"],
            LO: shared + .5 * low / scales["L"]["iqr"]}


def branches(values, fit):
    return tuple((v - fit[k]["median"]) / fit[k]["iqr"] for v, k in zip(values, ("top", "max")))


def attribute(evaluator, maps, gt, fits, thresholds):
    lo, hi = maps[LO], maps[HI]
    # Bits replace GT, exterior, fit, then image threshold from Lo with Hi.
    maps_read = [evaluator.readout(m) for m in
                 (lo, np.where(gt, hi, lo), np.where(gt, lo, hi), hi)]
    states = []
    for mask in range(16):
        fit = HI if mask & 4 else LO
        threshold = HI if mask & 8 else LO
        states.append(max(branches(maps_read[mask & 3], fits[fit])) - thresholds[threshold])
    values = {}
    for j, part in enumerate(PARTS):
        bit = 1 << j
        contributions = []
        for k, prev in enumerate(states):
            if k & bit == 0:
                n = k.bit_count()
                weight = math.factorial(n) * math.factorial(3 - n) / 24
                contributions.append(weight * (states[k | bit] - prev))
        values[part] = math.fsum(contributions)
    assert math.isclose(sum(values.values()), states[15] - states[0], abs_tol=1e-8)
    return dict(shapley=values, lo_margin=states[0], hi_margin=states[15],
                hybrid_lo_recipe={p: states[i] for i, p in enumerate(("Lo", "gt_only", "outside_only", "whole_Hi_map"))},
                hybrid_hi_recipe={p: states[i + 12] for i, p in
                                  enumerate(("Lo_map", "gt_only", "outside_only", "Hi"))})


def matched_pixel_cutoffs(raw, normal_ids, scales):
    pixels = len(normal_ids) * 448**2
    budget = pixels // PIXEL_FPR_DENOMINATOR
    keep = budget + 1
    tails = {arm: np.empty(0, dtype=np.float32) for arm in ARMS}
    for i in normal_ids:
        for arm, m in selected_maps(raw[i], scales).items():
            v = m.ravel()
            tail = np.partition(v, v.size - keep)[-keep:]
            together = np.concatenate((tails[arm], tail))
            tails[arm] = np.partition(together, together.size - keep)[-keep:]
    cutoffs, realized = {}, {}
    for arm, tail in tails.items():
        lower, upper = np.partition(tail, 1)[:2]
        cutoffs[arm] = (float(lower) + float(upper)) / 2
        realized[arm] = int(np.count_nonzero(tail.astype(np.float64) > cutoffs[arm]))
        assert realized[arm] <= budget
        assert lower == upper or realized[arm] == budget
    return dict(cutoffs=cutoffs, realized_fp=realized, budget=budget, pixels=pixels)


def group_analysis(evaluator, category, seed, raw, ids, params, sealed_scores, metrics, samples, masks):
    labels = np.asarray([s["label"] for s in samples], dtype=bool)
    scales = params["scales"]
    thresholds = {a: metrics["image"][a]["fixed_fp"]["threshold"] for a in ARMS}
    pixel_threshold = {a: metrics["pixel"][a]["rank49_pixel_threshold"] for a in ARMS}
    scores = {a: np.asarray(sealed_scores[a][100:]) for a in ARMS}
    decisions = {a: scores[a] > thresholds[a] for a in ARMS}
    test_ids = np.asarray(ids[100:])
    assert all(np.count_nonzero(decisions[a][~labels]) == 5 for a in ARMS)
    assert all(np.count_nonzero(decisions[a][labels]) == metrics["image"][a]["fixed_fp"]["TP"] for a in ARMS)
    assert all(evaluator.rank_threshold([float(selected_maps(raw[i], scales)[a].max())
                                         for i in ids[50:100]]) == pixel_threshold[a] for a in ARMS)
    matched = matched_pixel_cutoffs(raw, test_ids[~labels], scales)
    fits = {a: params["arms"][a] for a in ARMS}
    rows = []
    for j in np.flatnonzero(labels):
        image, gt = samples[j]["image"], masks[j]
        maps = selected_maps(raw[test_ids[j]], scales)
        cc, count, area, _ = evaluator.components(gt)
        assert count > 0
        detected = {a: bool(decisions[a][j]) for a in ARMS}
        state = "both" if all(detected.values()) else "Hi_only" if detected[HI] else "Lo_only" if detected[LO] else "neither"
        peaks = {a: maximum(m, cc, index=np.arange(1, count + 1))
                 for a, m in maps.items()}
        region = {}
        for kind, theta in (("rank49", pixel_threshold), ("matched", matched["cutoffs"])):
            hit = {a: peaks[a].astype(np.float64) > theta[a] for a in ARMS}
            joint = {a: v & detected[a] for a, v in hit.items()}
            region[kind] = dict(
                hit={a: int(v.sum()) for a, v in hit.items()},
                joint={a: int(v.sum()) for a, v in joint.items()},
                small={a: int(np.sum(v & (area[1:] <= 196))) for a, v in hit.items()},
                high_side_hit_outside={a: float(maps[a][~gt].max()) > theta[a] for a in ARMS},
                gained=int(np.sum(hit[HI] & ~hit[LO])), lost=int(np.sum(hit[LO] & ~hit[HI])),
                joint_gained=int(np.sum(joint[HI] & ~joint[LO])), joint_lost=int(np.sum(joint[LO] & ~joint[HI])))
        row = dict(image=image, category=category, seed=seed, state=state, regions=count,
                   gt_pixels=int(gt.sum()), small_regions=int(np.sum(area[1:] <= 196)), region=region)
        if state in ("Hi_only", "Lo_only"):
            attribution = attribute(evaluator, maps, gt, fits, thresholds)
            halo = binary_dilation(gt, structure=np.ones((3, 3), bool), iterations=3)
            halo_attribution = attribute(evaluator, maps, halo, fits, thresholds)
            for arm, side in ((HI, "hi"), (LO, "lo")):
                assert math.isclose(attribution[side + "_margin"], scores[arm][j] - thresholds[arm],
                                    abs_tol=1e-8), (image, seed, arm)
            top = {a: np.argpartition(m.ravel(), -2007)[-2007:] for a, m in maps.items()}
            row.update(attribution=attribution, halo_attribution=halo_attribution,
                       top_gt_pixels={a: int(gt.ravel()[top[a]].sum()) for a in ARMS},
                       peak_in_gt={a: bool(gt.ravel()[m.argmax()]) for a, m in maps.items()},
                       active_branch={a: ("top" if (b := branches(evaluator.readout(m), fits[a]))[0] >= b[1] else "max")
                                      for a, m in maps.items()})
        rows.append(row)
    for arm in ARMS:
        for a, b in (("hit", "regions_hit"), ("joint", "gated_hit"), ("small", "small_hit")):
            assert sum(r["region"]["rank49"][a][arm] for r in rows) == metrics["pixel"][arm][b]
    pair = metrics["region_transitions"]["HiFusion_vs_LoFusion"]
    for a, b in (("gained", "gained"), ("lost", "lost"), ("joint_gained", "gated_gained"), ("joint_lost", "gated_lost")):
        assert sum(r["region"]["rank49"][a] for r in rows) == pair[b], (category, seed, a)
    return rows, matched


def main(args):
    core, full, old, specs = load_protocol(args.frozen, args.manifest, args.archive_manifest)
    import evaluate as evaluator

    pkg = core.read(args.prior_receipt)
    assert core.sha(args.metrics) == pkg["artifacts"][f"{args.cohort}/metrics.json"]
    prior = core.read(args.metrics)
    assert prior["cohort"] == args.cohort
    cells = {(r["category"], r["seed"]): r for r in prior["rows"]}
    source = args.source
    if args.cohort == "original":
        assert core.sha(source / "score_receipt.json") == ARCHIVE_SCORE_SHA
        seal = core.read(source / "score_receipt.json")
        gt_seal = source / "evaluationinput_seal.json"
        assert core.sha(gt_seal) == seal["artifacts"][gt_seal.name]
        for rel, digest in core.read(gt_seal)["artifacts"].items():
            assert core.sha(source / rel) == digest
        mask_index = core.read(source / "evaluation/index.json")
        with np.load(source / "evaluation/masks.npz", allow_pickle=False) as data:
            archive_masks = data["masks"]
        loc = {r["image"]: i for i, r in enumerate(mask_index) if r["condition"] == "clean"}
        load = archive_group
    else:
        receipt = source / "run_receipt.json"
        assert core.sha(receipt) == pkg["artifacts"]["run_receipt.json"]
        seal = core.read(receipt)
        load = added_group
    all_samples = {s["image"]: s for s in full["samples"] if s["role"] == "test"}
    all_rows, matched = [], []
    for category in sorted({k[0] for k in cells}):
        assert (category in old["classes"]) == (args.cohort == "original")
        spec = specs[category]
        samples = [all_samples[im] for im in spec["test"]]
        if args.cohort == "original":
            masks = [archive_masks[loc[s["image"]]].astype(bool) for s in samples]
            assert all(mask_index[loc[s["image"]]]["label"] == s["label"] for s in samples)
        else:
            masks = added_masks(core, args.rgb, samples)
        for seed in SEEDS:
            raw, ids, params, scores, receipt = load(core, source, seal, category, seed, spec)
            expected = cells[category, seed]
            assert receipt == expected["group_receipt_sha256"]
            rows, info = group_analysis(evaluator, category, seed, raw, ids, params, scores, expected, samples, masks)
            all_rows.extend(rows)
            matched.append(dict(category=category, seed=seed, **info))
            print(f"{category} s{seed}: {len(rows)} anomaly maps paired", flush=True)
    assert len(all_rows) == 1800
    payload = dict(cohort=args.cohort, rows=all_rows, matched=matched,
                   source_sha256=core.sha(Path(__file__)), metrics_sha256=core.sha(args.metrics),
                   prior_receipt_sha256=core.sha(args.prior_receipt))
    with args.output.open("wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as gz:
        gz.write(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", choices=("original", "added"), required=True)
    for name in ("frozen", "manifest", "archive-manifest", "source", "metrics", "prior-receipt", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--rgb", type=Path)
    main(p.parse_args())
