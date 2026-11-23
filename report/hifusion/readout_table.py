"""Generate the manuscript's paired image-readout table from versioned measurements."""
import csv
import hashlib
import io
import json
import math
import subprocess
from pathlib import Path
from statistics import fmean


ROOT = Path(__file__).resolve().parent
SOURCE = "cc049a7a47ea92cd1f8f7d9290527a79987a0dbf"
PREFIX = "research/outputs/hicrop_current/fine_crop_20261122/hicrop_peak_neighbors_20261121/project_zoom/metrics"
SHOTS = ("1", "2", "4", "8")
ARMS = ("direct", "seven", "half", "seven_half")
IMAGE = ("image_auroc", "matched_recall")
GLOBAL = (*IMAGE, "pixel_ap", "aupro_030", "q95_fpr")


def source_bytes(path):
    return subprocess.check_output(["git", "show", f"{SOURCE}:{PREFIX}/{path}"], cwd=ROOT)


def read_table(dataset, name, receipt):
    raw = source_bytes(f"{dataset}/{name}")
    if hashlib.sha256(raw).hexdigest() != receipt["files"][name]:
        raise ValueError(f"Digest mismatch for {dataset}/{name}")
    return list(csv.DictReader(io.StringIO(raw.decode())))


def checked_measurements(dataset, products, fp):
    receipt = json.loads(source_bytes(f"{dataset}/verified.json"))
    rows = read_table(dataset, "per_product_seed.csv", receipt)
    summary = read_table(dataset, "summary.csv", receipt)
    assert (receipt["products"], receipt["fp"]) == (products, fp)
    categories = {r["category"] for r in rows}
    methods = {r["arm"] for r in rows}
    assert len(categories) == products and set(ARMS) <= methods
    by_cell = {(r["category"], r["seed"], r["k"], r["arm"]): r for r in rows}
    assert len(rows) == len(by_cell) == products * 3 * len(SHOTS) * len(methods)
    means = {}
    for arm in methods:
        for k in SHOTS:
            obs = []
            for seed in ("0", "1", "2"):
                sample = [by_cell[c, seed, k, arm] for c in categories]
                assert sum(int(r["fp"]) for r in sample) == fp
                assert all(r["dataset"] == dataset and int(r["fp"]) == int(r["neg"]) // 20 for r in sample)
                obs.extend(sample)
            means[arm, k] = tuple(fmean(float(r[m]) for r in obs) for m in IMAGE)
        means[arm, "all"] = tuple(fmean(means[arm, k][i] for k in SHOTS) for i in range(len(IMAGE)))
    assert len(summary) == len(means) == len({(r["arm"], r["k"]) for r in summary})
    for r in summary:
        for x, m in zip(means[r["arm"], r["k"]], IMAGE):
            assert math.isclose(x, float(r[m]), rel_tol=0, abs_tol=2e-14), (dataset, r["arm"], r["k"], m)
    return means


def render(composite):
    lines = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}ll*{13}{r}@{}}\toprule",
        r"& & \multicolumn{8}{c}{Single DINOv3-B/16} & \multicolumn{5}{c}{Multi-encoder local/global}\\",
        r"\cmidrule(lr){3-10}\cmidrule(l){11-15}",
        r"& & \multicolumn{2}{c}{Four windows} & \multicolumn{2}{c}{Four + head} & \multicolumn{2}{c}{Fine crop} & \multicolumn{2}{c}{Fine + head} & \multicolumn{5}{c}{Image ranking, localization and alarms}\\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(l){11-15}",
        r"Dataset & $K$ & AUC & $R$ & AUC & $R$ & AUC & $R$ & AUC & $R$ & AUC & $R$ & P-AP & AUPRO & FPR\\\midrule",
    ]
    for d, label, products, fp in (("visa", "VisA", 12, 46), ("mvtec", "MVTec AD", 15, 18)):
        values = checked_measurements(d, products, fp)
        multi = {r["k"]: tuple(float(r[m]) for m in GLOBAL) for r in composite if r["dataset"] == d}
        assert set(multi) == set(SHOTS)
        multi["all"] = tuple(fmean(multi[k][i] for k in SHOTS) for i in range(len(GLOBAL)))
        for k in (*SHOTS, "all"):
            row = [label if k == "1" else "", "Mean" if k == "all" else k]
            scores = [n for arm in ARMS for n in values[arm, k]] + list(multi[k])
            row.extend(f"{100 * n:.2f}" for n in scores)
            lines.append(" & ".join(row) + r"\\")
        lines.append(r"\midrule" if d == "visa" else r"\bottomrule")
    lines.append(r"\end{tabular*}")
    return "\n".join(lines) + "\n"
