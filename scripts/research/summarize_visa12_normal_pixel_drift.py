"""Compare held-out normal-map tails and decompose the seed-43 regional gain."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

ARMS = ("HiFusion", "LoFusion")
PIXELS = 448**2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_gzip(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def unique_images(rows, split, arm):
    images = defaultdict(list)
    for r in rows:
        for im, v in zip(r[f"{split}_ids"], r[split][arm], strict=True):
            images[im].append((r["seed"], v))
    assert all(sorted(s for s, _ in x) == [17, 29, 43] for x in images.values())
    return images


def top_images(images):
    return sorted(((sum(v["fp_pixels"] for _, v in cells), im) for im, cells in images.items()),
                  key=lambda pair: (-pair[0], pair[1]))


def stats(images):
    top = top_images(images)
    values = [v for _, im in top for _, v in images[im]]
    counts = [v["fp_pixels"] for v in values]
    positive = [x for x in counts if x > 0]
    total = sum(positive)
    unique = len(top)
    return dict(
        images=unique, image_seed_rows=len(values), fp_pixels=total,
        ppm=total / (len(values) * PIXELS) * 1e6,
        positive_row_rate=len(positive) / len(values),
        positive_row_mean=mean(positive) if positive else 0.,
        positive_row_median=median(positive) if positive else 0,
        unique_seed_frequency=dict(Counter(sum(v["fp_pixels"] > 0 for _, v in x) for x in images.values())),
        median_fp_pixels_per_image_seed=median(counts),
        median_max_over_cutoff=median(v["max_over_cutoff"] for v in values),
        median_top2007_mean_over_cutoff=median(v["top2007_mean_over_cutoff"] for v in values),
        top_image_shares={k: sum(x for x, _ in top[:k]) / total for k in (1, 5, 10, 20)},
        highest_images=[dict(image=im, fp_pixels=x,
                             by_seed={s: v["fp_pixels"] for s, v in sorted(images[im])})
                        for x, im in top[:20]],
    )


def trim(images, fraction):
    # Ranking is by total pixels for the same image across the three seeds.
    ranked = top_images(images)
    k = math.ceil(len(ranked) * fraction)
    return dict(input_images=len(ranked), trimmed_images=k,
                pixel_mass_removed=sum(n for n, _ in ranked[:k]),
                retained_ppm=sum(n for n, _ in ranked[k:]) / ((len(ranked) - k) * 3 * PIXELS) * 1e6)


def class_balanced_trim(images, fraction):
    classes = defaultdict(dict)
    for im, values in images.items():
        classes[im.split("/")[0]][im] = values
    trims = [trim(ims, fraction) for ims in classes.values()]
    return dict(trimmed_images=sum(r["trimmed_images"] for r in trims),
                macro_retained_ppm=mean(r["retained_ppm"] for r in trims))


def compare(rows, arm, include_top=True):
    splits = {s: unique_images(rows, s, arm) for s in ("calibration", "test")}
    profiles = {s: stats(images) for s, images in splits.items()}
    if not include_top:
        for p in profiles.values():
            del p["highest_images"]
    cal, test = profiles["calibration"], profiles["test"]
    p0, p1 = cal["positive_row_rate"], test["positive_row_rate"]
    m0, m1 = cal["positive_row_mean"], test["positive_row_mean"]
    visits, extent = (p1-p0)*(m0+m1)/2/PIXELS*1e6, (m1-m0)*(p0+p1)/2/PIXELS*1e6
    assert math.isclose(test["ppm"]-cal["ppm"], visits+extent, abs_tol=1e-10)
    return dict(**profiles, fpr_ratio=test["ppm"]/cal["ppm"],
                delta_ppm={"frequency":visits, "area_per_positive":extent},
                global_trims={str(p): {s: trim(im, p) for s, im in splits.items()} for p in (.01, .02, .05)},
                class_balanced_trims={
                    str(p): {s: class_balanced_trim(im, p) for s, im in splits.items()} for p in (.02, .05)})


def localization(test, seed):
    gates = ("image_calibrated", "image5fp", "ungated")
    result = {}
    group = sorted((r for r in test if r["seed"] == seed), key=lambda r: r["category"])
    for gate in gates:
        classes = []
        for r in group:
            items = r["anomalies"]
            regions = sum(x["regions"] for x in items)
            gain = sum(x["measures"][gate]["hi_only_regions"] for x in items)
            loss = sum(x["measures"][gate]["lo_only_regions"] for x in items)
            hits = {a: sum(x["measures"][gate]["hits"][a] for x in items) for a in ARMS}
            delta = [x["measures"][gate]["hits"][ARMS[0]] - x["measures"][gate]["hits"][ARMS[1]] for x in items]
            assert sum(delta) == gain-loss == hits[ARMS[0]]-hits[ARMS[1]]
            classes.append(dict(category=r["category"], regions=regions, hits=hits, gains=gain,
                                losses=loss, delta_pp=100*(gain-loss)/regions,
                                improved_images=sum(x > 0 for x in delta), worsened_images=sum(x < 0 for x in delta),
                                max_single_image_net=max(delta)))
        strongest = sorted(classes, key=lambda x: x["delta_pp"], reverse=True)
        def combine(items):
            return dict(net=sum(x["gains"]-x["losses"] for x in items),
                        macro_delta_pp=mean(x["delta_pp"] for x in items),
                        regions=sum(x["regions"] for x in items))
        result[gate] = dict(classes=classes, **combine(classes),
                            without_largest=combine(strongest[1:]),
                            largest=strongest[0]["category"],
                            without_largest_three=combine(strongest[3:]),
                            largest_three=[r["category"] for r in strongest[:3]])
    return result


def main(args):
    source = Path(__file__).with_name("audit_visa12_normal_pixel_drift.py")
    prior = json.loads((args.prior/"receipt.json").read_text())
    cohorts, provenance = {}, {}
    for cohort in ("original", "added"):
        path = args.input/f"{cohort}.json.gz"
        current = read_gzip(path)
        test = args.prior/cohort/"test.json.gz"
        cutoff = args.prior/cohort/"thresholds.json"
        assert current["cohort"] == cohort and len(current["rows"]) == 18
        assert current["source_sha256"] == sha(source)
        assert current["test_sha256"] == sha(test) == prior["artifacts"][f"{cohort}/test.json.gz"]
        assert current["cutoff_sha256"] == sha(cutoff) == prior["artifacts"][f"{cohort}/thresholds.json"]
        sealed = read_gzip(test)["rows"]
        lookup = {(r["category"], r["seed"]): r for r in sealed}
        for r in current["rows"]:
            assert len(r["calibration_ids"]) == 50
            assert not (set(r["calibration_ids"]) & set(r["test_ids"]))
            cell = lookup[r["category"],r["seed"]]
            assert cell["normal_ids"] == r["test_ids"]
            for arm in ARMS:
                assert sum(v["fp_pixels"] for v in r["calibration"][arm]) == 501
                assert [v["fp_pixels"] for v in r["test"][arm]] == cell["normal_fp_pixels"][arm]
        cohorts[cohort] = (current["rows"], sealed)
        provenance[cohort] = sha(path)
    cohorts["all"] = tuple(cohorts["original"][i]+cohorts["added"][i] for i in (0, 1))
    result = dict(cohorts={name: {a: compare(normals, a) for a in ARMS}
                           for name, (normals, _) in cohorts.items()},
                  seed43={name: localization(tests, 43) for name, (_, tests) in cohorts.items()},
                  class_normal_drift={name: {a: compare([r for r in cohorts["all"][0] if r["category"] == name],
                                                       a, include_top=False) for a in ARMS}
                                      for name in sorted({r["category"] for r in cohorts["all"][0]})},
                  inputs_sha256=provenance, summary_source_sha256=sha(Path(__file__)))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "prior", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    main(p.parse_args())
