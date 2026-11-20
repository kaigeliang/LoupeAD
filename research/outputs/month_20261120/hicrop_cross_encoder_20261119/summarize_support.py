"""Join the matched depth and foreground controls, preserving seed-level statistics."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
METRICS = ("pixel_ap", "image_auroc", "aupro_030", "pixel_auroc")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name, rows):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (ROOT / "summary.csv").open() as stream:
        scores = {(r["dataset"], r["encoder"], int(r["k"]), r["arm"]): r
                  for r in csv.DictReader(stream)}
    summary, coverage, details = [], [], []
    for ds, nclasses in (("visa", 12), ("mvtec", 15)):
        retained = {}
        for enc in ("v2", "v3", "wrn"):
            receipts = {}
            for support in ("mask", "soft"):
                data = json.loads((ROOT / f"{support}_control" / ds / enc / "results.json").read_text())
                assert data["source_sha"] == sha(ROOT / f"{support}_control.py")
                assert data["protocol_sha"] == sha(ROOT / f"{support}_protocol.md")
                cells = data["cells"]
                classes = {c["category"] for c in cells}
                assert len(classes) == len(cells) == nclasses
                for c in cells:
                    key = c["category"]
                    value = c["defect_mask_coverage"]
                    assert 0 <= value <= 1
                    if key in retained:
                        assert value == retained[key]
                    else:
                        retained[key] = value
                    assert {(r["k"], r["seed"]) for r in c["records"]} == {
                        (k, s) for k in (1, 4) for s in range(3)}
                    assert len(c["records"]) == 6
                    for r in c["records"]:
                        assert r["category"] == key
                        details.append(dict(dataset=ds, encoder=enc, support=support, **r))
                receipts[support] = cells
            shared = "wrn_common" if enc == "wrn" else enc
            for k in (1, 4):
                policies = [
                    ("native_original", enc, "original"),
                    ("shared_original_pca", shared, "original"),
                    ("shared_two_depths_pca", shared, "equal_mean"),
                ]
                for name, variant, arm in policies:
                    entry = scores[ds, variant, k, arm]
                    summary.append(dict(dataset=ds, encoder=enc, k=k, policy=name,
                                        **{m: float(entry[m]) for m in METRICS},
                                        **{m+"_sd": float(entry[m+"_sd"]) for m in METRICS}))
                for support, cells in receipts.items():
                    policy = "shared_two_depths_full" if support == "mask" else "shared_two_depths_half"
                    select = [r for c in cells for r in c["records"] if r["k"] == k]
                    draws = {m: [100 * mean(r[m] for r in select if r["seed"] == s)
                                 for s in range(3)] for m in METRICS}
                    summary.append(dict(dataset=ds, encoder=enc, k=k, policy=policy,
                                        **{m: mean(v) for m, v in draws.items()},
                                        **{m+"_sd": stdev(v) for m, v in draws.items()}))
        coverage += [dict(dataset=ds, category=c, retained_defect_percent=100*v)
                     for c, v in sorted(retained.items())]
    write("support_summary.csv", summary)
    write("support_per_class_seed.csv", details)
    write("mask_coverage.csv", coverage)
    print("Max bin sensitivity (percentage points)", 100*max(r["bin_delta"] for r in details))


if __name__ == "__main__":
    main()
