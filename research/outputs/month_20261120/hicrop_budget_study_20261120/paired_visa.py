"""Four-shot HiCrop minus high-resolution Whole on matched VisA categories and seeds."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent
METRICS = ("image_auroc", "pixel_auroc", "pixel_ap", "aupro_030")


def read(path):
    return json.loads(path.read_text())


def run():
    whole = read(OUTPUTS / "hifusion_compute_mvtec_20261118/visa_results.json")
    pixels = read(OUTPUTS / "related_baselines_20261117/course_runtime/hifusion_pixel_results.json")
    crop_dir = OUTPUTS / "hicrop_full_bank_20261119"
    assert pixels["manifest_sha256"] == whole["manifest_sha256"]
    lookup = {(r["class"], r["seed"]): r["metrics"] for r in pixels["cells"]
              if r["arm"] == "HiCrop" and r["k"] == 4}
    crop = {}
    for path in sorted(crop_dir.glob("visa_*.json")):
        data = read(path)
        assert data["inputs"]["manifest"] == whole["manifest_sha256"]
        for r in data["cells"]:
            if r["k"] == 4:
                key = (data["category"], r["seed"])
                assert key not in crop
                crop[key] = dict(lookup[key], image_auroc=r["image_auroc"])
    classes = sorted({c for c, _ in crop})
    keys = [(c,s) for c in classes for s in range(3)]
    assert len(classes) == 12 and set(keys) == set(crop) == set(lookup)
    indices = np.random.default_rng(20261120).integers(0, 12, size=(10000,12))
    summary, details = [], []
    for side in (840, 1008):
        records = [r for r in whole["records"] if r["side"] == side]
        arm = {(r["class"], r["seed"]): r for r in records}
        assert set(arm) == set(keys) and len(records) == len(keys)
        for m in METRICS:
            a = np.array([crop[key][m] for key in keys]).reshape(12,3) * 100
            b = np.array([arm[key][m] for key in keys]).reshape(12,3) * 100
            assert np.isclose(b.mean(), whole["summary"][str(side)][m]["mean"]*100)
            assert np.isclose(a.mean(), read(crop_dir / "summary.json")["visa"]["4"][m]["mean"])
            diff = (a-b).mean(axis=1)
            lo, hi = np.percentile(diff[indices].mean(axis=1), [2.5,97.5])
            summary.append(dict(side=side, metric=m, hicrop=a.mean(), whole=b.mean(),
                                difference=diff.mean(), lo=lo, hi=hi, classes_up=int((diff>0).sum())))
            for c, d in zip(classes, diff, strict=True):
                details.append(dict(side=side, metric=m, category=c, difference=d))
    for file, rows in (("paired_visa.csv", summary), ("per_category.csv", details)):
        with (HERE/file).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    run()
