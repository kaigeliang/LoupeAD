"""Freeze equal pixel budgets on VisA normal calibration maps and evaluate locked thresholds."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum

from audit_visa12_hifusion_support import ARMS, HI, LO, matched_pixel_cutoffs, selected_maps
from evaluate_visa12_hifusion import ARCHIVE_SCORE_SHA, added_group, added_masks, archive_group
from run_visa12_hifusion import SEEDS, load_protocol

GATES = ("ungated", "image5fp", "image_calibrated")


def calibrate(core, args, specs, load, seal, cells):
    cutoffs = []
    for (category, seed), prior in cells.items():
        spec = specs[category]
        raw, ids, params, _, receipt = load(core, args.source, seal, category, seed, spec)
        assert receipt == prior["group_receipt_sha256"]
        result = matched_pixel_cutoffs(raw, ids[50:100], params["scales"])
        assert result["pixels"] == 50 * 448**2 and result["budget"] == 501
        cutoffs.append(dict(category=category, seed=seed, group_receipt_sha256=receipt,
                            normal_threshold_ids=spec["normal_threshold"], **result))
        print(f"CALIBRATED {category} s{seed}", flush=True)
    return cutoffs


def test_group(evaluator, raw, ids, params, scores, samples, masks, cell, cutoffs):
    labels = np.asarray([s["label"] for s in samples], dtype=bool)
    decisions = {
        gate: {arm: np.asarray(scores[arm][100:]) > cell["image"][arm][op]["threshold"] for arm in ARMS}
        for gate, op in (("image5fp", "fixed_fp"), ("image_calibrated", "rank49"))}
    for gate, op in (("image5fp", "fixed_fp"), ("image_calibrated", "rank49")):
        for arm in ARMS:
            pred = decisions[gate][arm]
            assert int(pred[~labels].sum()) == cell["image"][arm][op]["FP"]
            assert int(pred[labels].sum()) == cell["image"][arm][op]["TP"]
    test_ids = ids[100:]
    normal_pixels = {arm: [] for arm in ARMS}
    region_rows = []
    for j, (sample, i, label) in enumerate(zip(samples, test_ids, labels, strict=True)):
        maps = selected_maps(raw[i], params["scales"])
        if not label:
            for arm in ARMS:
                normal_pixels[arm].append(int(np.count_nonzero(maps[arm].astype(np.float64) > cutoffs[arm])))
            continue
        cc, count, area, _ = evaluator.components(masks[j])
        assert count > 0
        small = area[1:] <= 196
        hit = {a: maximum(m, cc, index=np.arange(1, count + 1)).astype(np.float64) > cutoffs[a]
               for a, m in maps.items()}
        gated = {"ungated": hit, **{g: {a: hit[a] & d[a][j] for a in ARMS} for g, d in decisions.items()}}
        measures = {}
        for gate, flags in gated.items():
            measures[gate] = {
                "hits": {a: int(v.sum()) for a, v in flags.items()},
                "small_hits": {a: int(v[small].sum()) for a, v in flags.items()},
                "hi_only_regions": int(np.count_nonzero(flags[HI] & ~flags[LO])),
                "lo_only_regions": int(np.count_nonzero(flags[LO] & ~flags[HI]))}
        region_rows.append(dict(image=sample["image"], regions=count, small_regions=int(small.sum()),
                                image_alarm={g: {a: bool(d[a][j]) for a in ARMS}
                                             for g, d in decisions.items()},
                                measures=measures))
    assert sum(r["regions"] for r in region_rows) == cell["pixel"][HI]["regions"]
    return dict(normal_ids=[s["image"] for s in samples if not s["label"]], normal_fp_pixels=normal_pixels,
                pixels_per_normal=448**2, anomalies=region_rows)


def main(args):
    core, full, old, specs = load_protocol(args.frozen, args.manifest, args.archive_manifest)
    import evaluate as evaluator

    package = core.read(args.prior_receipt)
    assert core.sha(args.metrics) == package["artifacts"][f"{args.cohort}/metrics.json"]
    cells = {(r["category"], r["seed"]): r for r in core.read(args.metrics)["rows"]}
    assert len(cells) == 18
    assert all((category in old["classes"]) == (args.cohort == "original") for category, _ in cells)
    if args.cohort == "original":
        sealpath = args.source / "score_receipt.json"
        assert core.sha(sealpath) == ARCHIVE_SCORE_SHA
        load = archive_group
    else:
        sealpath = args.source / "run_receipt.json"
        assert core.sha(sealpath) == package["artifacts"]["run_receipt.json"]
        load = added_group
    seal = core.read(sealpath)
    bindings = dict(cohort=args.cohort, metrics_sha256=core.sha(args.metrics),
                    prior_receipt_sha256=core.sha(args.prior_receipt),
                    source_sha256=core.sha(Path(__file__)), map_receipt_sha256=core.sha(sealpath))
    if args.phase == "calibrate":
        assert not args.thresholds.exists()
        thresholds = calibrate(core, args, specs, load, seal, cells)
        core.save(args.thresholds, dict(**bindings, rows=thresholds))
        print("CALIBRATION_CUTOFFS_SEALED", flush=True)
        return

    frozen = core.read(args.thresholds)
    assert all(frozen[k] == v for k, v in bindings.items())
    cutoffs = {(r["category"], r["seed"]): r for r in frozen["rows"]}
    assert set(cutoffs) == set(cells)
    if args.cohort == "original":
        gt_seal = args.source / "evaluationinput_seal.json"
        assert core.sha(gt_seal) == seal["artifacts"][gt_seal.name]
        for rel, digest in core.read(gt_seal)["artifacts"].items():
            assert core.sha(args.source / rel) == digest
        mask_index = core.read(args.source / "evaluation/index.json")
        with np.load(args.source / "evaluation/masks.npz", allow_pickle=False) as data:
            archive_masks = data["masks"]
        loc = {r["image"]: i for i, r in enumerate(mask_index) if r["condition"] == "clean"}
    samples_by_id = {s["image"]: s for s in full["samples"] if s["role"] == "test"}
    results = []
    for category in sorted({c for c, _ in cells}):
        spec = specs[category]
        samples = [samples_by_id[i] for i in spec["test"]]
        if args.cohort == "original":
            assert all(mask_index[loc[s["image"]]]["label"] == s["label"] for s in samples)
            masks = [archive_masks[loc[s["image"]]].astype(bool) for s in samples]
        else:
            masks = added_masks(core, args.rgb, samples)
        for seed in SEEDS:
            raw, ids, params, scores, receipt = load(core, args.source, seal, category, seed, spec)
            cutoff = cutoffs[category, seed]
            prior = cells[category, seed]
            assert receipt == cutoff["group_receipt_sha256"] == prior["group_receipt_sha256"]
            assert cutoff["normal_threshold_ids"] == spec["normal_threshold"]
            item = test_group(evaluator, raw, ids, params, scores, samples, masks, prior, cutoff["cutoffs"])
            results.append(dict(category=category, seed=seed, **item))
            print(f"TESTED {category} s{seed}", flush=True)
    assert args.output is not None and not args.output.exists()
    with args.output.open("wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as gz:
        gz.write(json.dumps(dict(**bindings, threshold_sha256=core.sha(args.thresholds), rows=results),
                            separators=(",", ":"), allow_nan=False).encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("calibrate", "test"))
    p.add_argument("--cohort", choices=("original", "added"), required=True)
    for name in ("frozen", "manifest", "archive-manifest", "source", "metrics", "prior-receipt", "thresholds"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("rgb", "output"):
        p.add_argument("--" + name, type=Path)
    main(p.parse_args())
