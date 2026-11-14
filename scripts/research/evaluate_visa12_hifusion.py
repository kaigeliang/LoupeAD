"""Audit the original and additional clean VisA crop6-v1 scores at five FP."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image

from run_visa12_hifusion import ARMS, SEEDS, load_protocol

ARCHIVE_SCORE_SHA = "ca6eceb8e73732195e75773d5579cfcb0cf26a1c790f2d324331a10be29cb235"
PIXEL_METRICS = ("pixel_ap", "pixel_auroc", "aupro_005", "aupro_030")


def fixed_budget(y, s, budget=5):
    normal = np.sort(s[~y])[::-1]
    upper, lower = normal[budget - 1:budget + 1]
    threshold = lower + (upper - lower) / 2
    # At an exact boundary tie, strict > keeps FP at or below the budget.
    return float(threshold), bool(upper == lower)


def archive_group(core, source, seal, category, seed, spec):
    name = f"{category}_s{seed}"
    entry = seal["groups"][name]
    receipt = source / entry["receipt"]
    assert core.sha(receipt) == entry["sha256"]
    group = receipt.parent
    for key in ("index.json", "scores.json", "parameters.json", "rawmaps.npy"):
        assert core.sha(group / key) == core.read(receipt)["artifacts"][key], (name, key)
    ix = core.read(group / "index.json")
    rows = core.read(group / "scores.json")
    assert all(all(a[k] == b[k] for k in ("image", "seed", "group", "condition"))
               for a, b in zip(ix, rows, strict=True))
    ids = [i for i, r in enumerate(ix) if r["condition"] == "clean"]
    expected = spec["normal_fit"] + spec["normal_threshold"] + spec["test"]
    assert [ix[i]["image"] for i in ids] == expected
    assert [ix[i]["group"] for i in ids] == ["normal_fit"] * 50 + ["normal_threshold"] * 50 + ["test"] * len(spec["test"])
    params = core.read(group / "parameters.json")
    scores = {a: [rows[i]["scores"][a] for i in ids] for a in ARMS}
    return np.load(group / "rawmaps.npy", mmap_mode="r"), ids, params, scores, entry["sha256"]


def added_group(core, source, seal, category, seed, spec):
    group = source / category
    receipt = group / "receipt.json"
    assert core.sha(receipt) == seal["groups"][category]
    files = core.read(receipt)["files"]
    raw = group / f"raw_s{seed}.npy"
    assert core.sha(raw) == files[raw.name] and core.sha(group / "scores.json") == files["scores.json"]
    payload = core.read(group / "scores.json")
    assert payload["images"] == spec["normal_fit"] + spec["normal_threshold"] + spec["test"]
    block = payload["seeds"][str(seed)]
    return np.load(raw, mmap_mode="r"), range(len(payload["images"])), block["parameters"], block["scores"], seal["groups"][category]


def added_masks(core, rgb, samples):
    masks = []
    for s in samples:
        if not s["label"]:
            assert s["mask"] is None
            masks.append(np.zeros((448, 448), dtype=bool))
            continue
        audit = s["mask_audit"]
        path = rgb / s["mask"]
        assert core.sha(path) == audit["sha256"], path
        with Image.open(path) as mask:
            assert list(mask.size) == s["image_audit"]["size_wh"]
            raw = np.asarray(mask.convert("L")) > 0
        assert int(raw.sum()) == audit["positive_pixels"] > 0
        masks.append(np.asarray(Image.fromarray(raw.astype(np.uint8)).resize(
            (448, 448), Image.Resampling.NEAREST), dtype=bool))
    return masks


def maps_for_arms(evaluator, raw, scales):
    maps = evaluator.make_maps(raw, scales)
    return {arm: maps[evaluator.ARM_MAP[arm]] for arm in ARMS}


def score_metrics(evaluator, raw, ids, params, saved_scores, y):
    fit_indices = np.arange(50)
    normal_top = np.array([[evaluator.readout(raw[i, j])[0] for j in range(3)] for i in ids[:50]])
    scales = {k: evaluator.robust_fit(normal_top[:, j]) for j, k in enumerate(("W", "H", "L"))}
    for k, v in scales.items():
        assert all(np.isclose(params["scales"][k][n], x, rtol=1e-6, atol=1e-8) for n, x in v.items())
    scalars = {arm: np.empty((len(ids), 2), dtype=np.float64) for arm in ARMS}
    limits = {arm: [float("inf"), -float("inf")] for arm in ARMS}
    for j, i in enumerate(ids):
        for arm, m in maps_for_arms(evaluator, raw[i], scales).items():
            scalars[arm][j] = evaluator.readout(m)
            if j >= 100:
                limits[arm][0] = min(limits[arm][0], float(m.min()))
                limits[arm][1] = max(limits[arm][1], float(m.max()))
    metrics, scores, decisions, pixel_thresholds, errors = {}, {}, {}, {}, {}
    for arm, values in scalars.items():
        top, maxima = values.T
        s, fit = evaluator.p_scores(top, maxima, fit_indices)
        tau = evaluator.rank_threshold(s[50:100])
        p = params["arms"][arm]
        original = np.asarray(saved_scores[arm])
        assert np.allclose(s, original, rtol=2e-5, atol=2e-5)
        assert all(np.isclose(p[key][n], x, rtol=2e-5, atol=2e-5)
                   for key, values in fit.items() for n, x in values.items())
        assert np.isclose(tau, p["threshold"], rtol=2e-5, atol=2e-5)
        assert np.array_equal(s > tau, original > p["threshold"])
        pixel_thresholds[arm] = evaluator.rank_threshold(maxima[50:100])
        if "pixel_threshold" in p:
            assert np.isclose(pixel_thresholds[arm], p["pixel_threshold"])
        scores[arm] = s[100:]
        threshold, tie = fixed_budget(y, scores[arm])
        metrics[arm] = {
            "fixed_fp": evaluator.detection_metrics(y, scores[arm], threshold),
            "rank49": evaluator.detection_metrics(y, scores[arm], tau),
            "fixed_fp_boundary_tie": tie,
        }
        assert metrics[arm]["fixed_fp"]["FP"] <= 5
        assert tie or metrics[arm]["fixed_fp"]["FP"] == 5
        decisions[arm] = scores[arm] > threshold
        errors[arm] = float(np.max(np.abs(s - original)))
    return scales, limits, pixel_thresholds, metrics, scores, decisions, errors


def localization(evaluator, raw, ids, masks, scales, limits, thresholds, decisions):
    hists = {(arm, bins): evaluator.PixelHistogram(*limits[arm], bins)
             for arm in ARMS for bins in evaluator.HIST_BINS}
    counts = {arm: dict(regions_hit=0, small_hit=0, small_total=0, gated_hit=0,
                        normal_pixels=0, normal_pixels_flagged=0, coverage_sum=0.)
              for arm in ARMS}
    paired_hits = {f"{a}_vs_{b}": dict(gained=0, lost=0, gated_gained=0, gated_lost=0)
                   for a, b in (("HiFusion", "W_same_readout"), ("LoFusion", "W_same_readout"),
                                ("HiFusion", "LoFusion"))}
    for j, (i, gt) in enumerate(zip(ids, masks, strict=True)):
        cc, number, areas, weights = evaluator.components(gt)
        hit = {}
        for arm, m in maps_for_arms(evaluator, raw[i], scales).items():
            for bins in evaluator.HIST_BINS:
                hists[arm, bins].add(m, gt, weights, number)
            c = counts[arm]
            marked = m > thresholds[arm]
            if not decisions["_label"][j]:
                c["normal_pixels"] += gt.size
                c["normal_pixels_flagged"] += int(marked.sum())
            pixels = np.bincount(cc[marked & gt], minlength=number + 1)[1:]
            hit[arm] = pixels > 0
            small = areas[1:] <= 196
            c["regions_hit"] += int(hit[arm].sum())
            c["small_hit"] += int(hit[arm][small].sum())
            c["small_total"] += int(small.sum())
            c["gated_hit"] += int(hit[arm].sum()) * bool(decisions[arm][j])
            c["coverage_sum"] += float(np.sum(pixels / areas[1:]))
        for a, b in (("HiFusion", "W_same_readout"), ("LoFusion", "W_same_readout"),
                     ("HiFusion", "LoFusion")):
            c = paired_hits[f"{a}_vs_{b}"]
            c["gained"] += int((hit[a] & ~hit[b]).sum())
            c["lost"] += int((~hit[a] & hit[b]).sum())
            ag, bg = hit[a] & decisions[a][j], hit[b] & decisions[b][j]
            c["gated_gained"] += int((ag & ~bg).sum())
            c["gated_lost"] += int((~ag & bg).sum())
    output = {}
    for arm in ARMS:
        low, high = (hists[arm, bins].result() for bins in evaluator.HIST_BINS)
        difference = max(abs(high[k] - low[k]) for k in PIXEL_METRICS)
        assert difference < evaluator.HIST_TOL, (arm, difference)
        c = counts[arm]
        output[arm] = {**high, **c, "histogram_max_abs_delta": difference,
                       "rank49_pixel_threshold": thresholds[arm],
                       "component_any_hit": c["regions_hit"] / high["regions"],
                       "component_mean_coverage": c["coverage_sum"] / high["regions"],
                       "gated_component_any_hit": c["gated_hit"] / high["regions"],
                       "small_component_any_hit": c["small_hit"] / c["small_total"] if c["small_total"] else None,
                       "normal_image_pixel_fpr": c["normal_pixels_flagged"] / c["normal_pixels"]}
    return output, paired_hits


def main(args):
    core, full, archive, specs = load_protocol(args.frozen, args.manifest, args.archive_manifest)
    import evaluate as evaluator

    source = args.source
    if args.cohort == "original":
        assert core.sha(source / "score_receipt.json") == ARCHIVE_SCORE_SHA
        seal = core.read(source / "score_receipt.json")
        gt_seal = source / "evaluationinput_seal.json"
        assert core.sha(gt_seal) == seal["artifacts"][gt_seal.name]
        for rel, digest in core.read(gt_seal)["artifacts"].items():
            assert core.sha(source / rel) == digest
        mask_index = core.read(source / "evaluation/index.json")
        with np.load(source / "evaluation/masks.npz", allow_pickle=False) as npz:
            archive_masks = npz["masks"]
        loc = {r["image"]: i for i, r in enumerate(mask_index) if r["condition"] == "clean"}
        assert len(loc) == 960
        load = archive_group
    else:
        seal = core.read(source / "run_receipt.json")
        assert seal["status"] == "SCORES_SEALED" and core.sha(source / "execution.json") == seal["execution_sha256"]
        load = added_group
    all_samples = {x["image"]: x for x in full["samples"] if x["role"] == "test"}
    assert len(all_samples) == 2162
    args.output.mkdir(exist_ok=True)
    rows, scores_output = [], {}
    for category, spec in specs.items():
        if (category in archive["classes"]) != (args.cohort == "original"):
            continue
        samples = [all_samples[image] for image in spec["test"]]
        labels = np.array([s["label"] for s in samples], dtype=bool)
        if args.cohort == "original":
            masks = []
            for s in samples:
                i = loc[s["image"]]
                assert mask_index[i]["label"] == s["label"]
                gt = archive_masks[i].astype(bool)
                assert int(gt.sum()) == mask_index[i]["mask448_pixels"]
                masks.append(gt)
        else:
            masks = added_masks(core, args.rgb, samples)
        missing_gt = [s["image"] for s, m in zip(samples, masks, strict=True) if s["label"] and not m.any()]
        scores_output[category] = dict(images=spec["test"], seeds={})
        for seed in SEEDS:
            raw, ids, params, producer, receipt_hash = load(core, source, seal, category, seed, spec)
            assert raw.shape[1:] == (3, 448, 448) and raw.dtype == np.float32
            scales, limits, pixel_thresholds, image, scores, decisions, errors = score_metrics(
                evaluator, raw, ids, params, producer, labels)
            pairs = (("HiFusion", "W_same_readout"), ("LoFusion", "W_same_readout"), ("HiFusion", "LoFusion"))
            transitions = {f"{a}_vs_{b}": evaluator.transitions(labels, decisions[a], decisions[b]) for a, b in pairs}
            pixel, region_transitions = localization(evaluator, raw, ids[100:], masks, scales, limits, pixel_thresholds,
                                                      {**decisions, "_label": labels})
            rows.append(dict(category=category, seed=seed, positive=int(labels.sum()),
                             normal=int((~labels).sum()), missing_gt=missing_gt,
                             image=image, pixel=pixel, transitions=transitions,
                             region_transitions=region_transitions, score_max_abs_error=errors,
                             group_receipt_sha256=receipt_hash))
            scores_output[category]["seeds"][str(seed)] = {k: v.tolist() for k, v in scores.items()}
            print(f"EVALUATED {category} s{seed}", flush=True)
    assert len(rows) == 18
    with (args.output / "test_scores.json.gz").open("wb") as fp, gzip.GzipFile(fileobj=fp, mtime=0) as gz:
        gz.write(json.dumps(scores_output, separators=(",", ":"), allow_nan=False).encode())
    core.save(args.output / "metrics.json", dict(cohort=args.cohort, rows=rows,
              evaluator_sha256=core.sha(Path(__file__)), test_scores_sha256=core.sha(args.output / "test_scores.json.gz"),
              root_score_receipt_sha256=core.sha(source / ("score_receipt.json" if args.cohort == "original" else "run_receipt.json"))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", choices=("original", "added"), required=True)
    for name in ("frozen", "manifest", "archive-manifest", "source", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--rgb", type=Path)
    main(p.parse_args())
