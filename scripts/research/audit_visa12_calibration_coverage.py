"""Compare frozen calibration maxima against held-out normal-map responses."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from math import comb
from pathlib import Path

ARMS = ("HiFusion", "LoFusion")
SEEDS = (17, 29, 43)
METRICS = ("fp_pixels", "max_over_cutoff")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def keep_probability(n, k):
    """Chance a uniform 50-image test subset retains one of k marked images."""
    assert n >= 50
    return 1 - (comb(n-k, 50) / comb(n, 50) if n-k >= 50 else 0)


def analyze(rows):
    result = {}
    classes = defaultdict(list)
    for row in rows:
        classes[row["category"]].append(row)
    for category, cells in sorted(classes.items()):
        cells.sort(key=lambda r: r["seed"])
        assert [r["seed"] for r in cells] == list(SEEDS)
        ids = {s: cells[0][s+"_ids"] for s in ("calibration", "test")}
        assert len(ids["calibration"]) == 50 and not set(ids["calibration"]) & set(ids["test"])
        event_scores = {s: {im: 0 for im in v} for s, v in ids.items()}
        counts, hits = {}, {m: defaultdict(list) for m in (*METRICS, "joint")}
        for row in cells:
            seed = row["seed"]
            maxima = {}
            counts[seed] = {}
            for arm in ARMS:
                maxima[arm] = {m: max(v[m] for v in row["calibration"][arm]) for m in METRICS}
                counts[seed][arm] = {m: dict(calibration_max=maxima[arm][m],
                                               test_max=max(v[m] for v in row["test"][arm]),
                                               test_above=sum(v[m] > maxima[arm][m] for v in row["test"][arm]))
                                      for m in METRICS}
                for split, im_ids in ids.items():
                    assert row[split+"_ids"] == im_ids
                    vals = row[split][arm]
                    for im, v in zip(im_ids, vals, strict=True):
                        event_scores[split][im] += v["fp_pixels"]
            for im, hi, lo in zip(ids["test"], row["test"][ARMS[0]], row["test"][ARMS[1]], strict=True):
                flags = {m: hi[m] > maxima[ARMS[0]][m] and lo[m] > maxima[ARMS[1]][m] for m in METRICS}
                for m, passed in {**flags, "joint": all(flags.values())}.items():
                    if passed:
                        hits[m][im].append(seed)
        persistence = {}
        for m, matches in hits.items():
            persistence[m] = {}
            for nseed in (1, 2, 3):
                images = {im: seeds for im, seeds in matches.items() if len(seeds) >= nseed}
                persistence[m][nseed] = dict(images=images,
                    balanced_draw_retention=keep_probability(len(ids["test"]), len(images)))
        ranks = {s: sorted([dict(image=im, combined_fp=v) for im, v in entries.items()],
                           key=lambda p: (-p["combined_fp"], p["image"]))[:5]
                 for s, entries in event_scores.items()}
        result[category] = dict(calibration_n=50, test_n=len(ids["test"]), cells=counts,
                                persistence=persistence, top5=ranks)
    return result


def main(args):
    receipt = json.loads((args.source/"receipt.json").read_text())
    rows, provenance = [], {}
    for cohort in ("original", "added"):
        path = args.source/f"{cohort}.json.gz"
        digest = sha(path)
        assert digest == receipt["artifacts"][path.name]
        with gzip.open(path, "rt") as f:
            payload = json.load(f)
        assert payload["cohort"] == cohort and len(payload["rows"]) == 18
        rows.extend(payload["rows"])
        provenance[cohort] = digest
    assert len({(r["category"], r["seed"]) for r in rows}) == 36
    result = dict(classes=analyze(rows), normal_drift_inputs_sha256=provenance,
                  source_sha256=sha(Path(__file__)), new_model_forwards=0, training_updates=0)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    main(parser.parse_args())
