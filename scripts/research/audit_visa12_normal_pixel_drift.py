"""Replay sealed normal maps at locked calibration cutoffs, without test refitting."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from audit_visa12_hifusion_support import ARMS, selected_maps
from evaluate_visa12_hifusion import ARCHIVE_SCORE_SHA, added_group, archive_group
from run_visa12_hifusion import load_protocol


def measure(raw, ids, params, cutoffs):
    result = {a: [] for a in ARMS}
    for i in ids:
        for arm, m in selected_maps(raw[i], params["scales"]).items():
            values = m.astype(np.float64).ravel()
            cutoff = cutoffs[arm]
            assert cutoff > 0 and np.isfinite(values).all()
            result[arm].append(dict(fp_pixels=int(np.count_nonzero(values > cutoff)),
                                    max_over_cutoff=float(values.max() / cutoff),
                                    top2007_mean_over_cutoff=float(
                                        np.partition(values, values.size - 2007)[-2007:].mean() / cutoff)))
    return result


def main(args):
    core, full, old, specs = load_protocol(args.frozen, args.manifest, args.archive_manifest)
    previous = core.read(args.previous / "receipt.json")
    scores = core.read(args.prior_receipt)
    thresholds = args.previous / args.cohort / "thresholds.json"
    tests = args.previous / args.cohort / "test.json.gz"
    for file in (thresholds, tests):
        assert core.sha(file) == previous["artifacts"][f"{args.cohort}/{file.name}"]
    with gzip.open(tests, "rt") as f:
        test = json.load(f)
    cuts = core.read(thresholds)
    assert cuts["cohort"] == test["cohort"] == args.cohort
    assert test["threshold_sha256"] == core.sha(thresholds)
    test_rows = {(r["category"], r["seed"]): r for r in test["rows"]}
    original = args.cohort == "original"
    receipt = args.source / ("score_receipt.json" if original else "run_receipt.json")
    assert core.sha(receipt) == (ARCHIVE_SCORE_SHA if original else scores["artifacts"]["run_receipt.json"])
    assert core.sha(receipt) == cuts["map_receipt_sha256"] == test["map_receipt_sha256"]
    seal = core.read(receipt)
    load = archive_group if original else added_group
    labels = {s["image"]: s["label"] for s in full["samples"] if s["role"] == "test"}
    rows = []
    for dat in cuts["rows"]:
        category, seed = dat["category"], dat["seed"]
        assert (category in old["classes"]) == original
        spec = specs[category]
        raw, ids, params, _, digest = load(core, args.source, seal, category, seed, spec)
        assert digest == dat["group_receipt_sha256"]
        test_ids = [im for im in spec["test"] if labels[im] == 0]
        prior = test_rows[category, seed]
        assert test_ids == prior["normal_ids"] and dat["normal_threshold_ids"] == spec["normal_threshold"]
        indices = [idx for idx, im in zip(ids[100:], spec["test"], strict=True) if labels[im] == 0]
        cal = measure(raw, ids[50:100], params, dat["cutoffs"])
        held = measure(raw, indices, params, dat["cutoffs"])
        for a in ARMS:
            assert sum(x["fp_pixels"] for x in cal[a]) == dat["realized_fp"][a] == 501
            assert [x["fp_pixels"] for x in held[a]] == prior["normal_fp_pixels"][a]
        rows.append(dict(category=category, seed=seed, calibration_ids=spec["normal_threshold"],
                         test_ids=test_ids, calibration=cal, test=held))
        print(f"REPLAYED {category} s{seed}", flush=True)
    assert len(rows) == len(test_rows) == 18
    with args.output.open("wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as z:
        z.write(json.dumps(dict(cohort=args.cohort, rows=rows, source_sha256=core.sha(Path(__file__)),
                                cutoff_sha256=core.sha(thresholds), test_sha256=core.sha(tests)),
                           separators=(",", ":"), allow_nan=False).encode())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", choices=("original", "added"), required=True)
    for name in ("frozen", "manifest", "archive-manifest", "source", "previous", "prior-receipt", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    main(p.parse_args())
