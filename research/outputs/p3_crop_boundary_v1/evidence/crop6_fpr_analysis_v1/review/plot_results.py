#!/usr/bin/env python3
"""Plot sealed CPU-only equal-FPR diagnostics; never changes source results.

All input scores, rates, and gain fields are fractions, not percentages.
Usage: python plot_results.py --run-root /absolute/crop6_fpr_analysis_v1
       python plot_results.py --self-test
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

CLASSES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
SEEDS = (17, 29, 43)
CONDITIONS = ("clean", "dim_070", "bright_130", "shift_12_m8")
CONDITION_LABELS = ("Clean", "Dim ×0.7", "Bright ×1.3", "Shift (+12, −8)")
METHODS = ("AD_P", "HiFusion")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def finite(value: str | float, key: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {key}: {value}")
    return value


def rate(value: str | float, key: str) -> float:
    value = finite(value, key)
    if not (-1e-12 <= value <= 1 + 1e-12):
        raise ValueError(f"{key} must be a fraction in [0,1], got {value}")
    return value


def cell(row: dict) -> tuple[str, int, str]:
    key = str(row["class_name"]), int(row["seed"]), str(row["condition"])
    if key[0] not in CLASSES or key[1] not in SEEDS or key[2] not in CONDITIONS:
        raise ValueError(f"Unexpected cell {key}")
    return key


def expected_cells() -> set[tuple[str, int, str]]:
    return {(c, s, d) for c in CLASSES for s in SEEDS for d in CONDITIONS}


def aggregate(values: dict[tuple[str, int, str], float]) -> tuple[np.ndarray, np.ndarray]:
    if set(values) != expected_cells():
        raise ValueError(f"Expected exactly 72 cells; missing={expected_cells()-set(values)}, extra={set(values)-expected_cells()}")
    array = np.array([[[values[c, s, d] for s in SEEDS] for d in CONDITIONS] for c in CLASSES], dtype=float)
    return 100 * array.mean(axis=2), np.sum(array > 1e-12, axis=2)


def fixed_deltas(rows: list[dict], alpha: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    selected: dict[tuple[str, int, str, str], dict] = {}
    for row in rows:
        if abs(finite(row["alpha"], "alpha") - alpha) > 1e-12 or row["method"] not in METHODS:
            continue
        key = (*cell(row), row["method"])
        if key in selected:
            raise ValueError(f"Duplicate fixed-FPR row: {key}")
        rate(row["recall"], "recall")
        rate(row["interpolated_recall"], "interpolated_recall")
        if rate(row["fpr"], "fpr") > alpha + 1e-12:
            raise ValueError(f"Deterministic FPR exceeds requested cap: {key}")
        selected[key] = row
    if set(selected) != {(*k, m) for k in expected_cells() for m in METHODS}:
        raise ValueError("Selected fixed-FPR table is not exactly 72 cells × 2 methods")
    outputs = {}
    for field in ("recall", "interpolated_recall"):
        deltas = {k: finite(selected[(*k, "HiFusion")][field], field) - finite(selected[(*k, "AD_P")][field], field) for k in expected_cells()}
        outputs[field] = aggregate(deltas)
    return outputs


def tightening_deltas(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    selected = {}
    for row in rows:
        if row["baseline"] != "AD_P":
            continue
        key = cell(row)
        if key in selected:
            raise ValueError(f"Duplicate tightening row: {key}")
        original_gain = finite(row["original_gain"], "original_gain")
        retained_gain = finite(row["retained_gain"], "retained_gain")
        if not (-1 <= original_gain <= 1 and -1 <= retained_gain <= 1):
            raise ValueError("Gains must be fractions in [-1,1]")
        if retained_gain > original_gain + 1e-12:
            raise ValueError(f"Tightening increased candidate recall: {key}")
        if rate(row["candidate_fpr"], "candidate_fpr") > rate(row["baseline_fpr"], "baseline_fpr") + 1e-12:
            raise ValueError(f"Tightened candidate exceeds baseline FP budget: {key}")
        selected[key] = retained_gain
    return aggregate(selected)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def draw_panel(ax: plt.Axes, values: np.ndarray, positive_seeds: np.ndarray, title: str, norm: TwoSlopeNorm):
    image = ax.imshow(values, cmap="RdBu", norm=norm, aspect="auto")
    ax.set_xticks(range(len(CONDITIONS)), CONDITION_LABELS)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.tick_params(axis="both", which="both", length=0, labelsize=10)
    ax.tick_params(axis="x", pad=9)
    ax.tick_params(axis="y", pad=8)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=16)
    for i in range(len(CLASSES)):
        for j in range(len(CONDITIONS)):
            value = float(values[i, j])
            rgb = np.array(plt.get_cmap("RdBu")(norm(value))[:3])
            luminance = np.dot(rgb, [0.2126, 0.7152, 0.0722])
            color = "white" if luminance < 0.42 else "#15212b"
            ax.text(j, i - 0.08, f"{value:+.2f}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
            ax.text(j, i + 0.22, f"{int(positive_seeds[i,j])}/3 seeds > 0", ha="center", va="center", color=color, fontsize=7.8)
    ax.set_xticks(np.arange(-0.5, len(CONDITIONS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CLASSES), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def produce(run_root: Path, alpha: float) -> dict:
    fixed_path = run_root / "results/fixed_fpr_cells.csv"
    tightening_path = run_root / "results/tightening_cells.csv"
    source_hashes = {str(p.relative_to(run_root)): sha256(p) for p in (fixed_path, tightening_path)}
    fixed = fixed_deltas(read_csv(fixed_path), alpha)
    tightened = tightening_deltas(read_csv(tightening_path))
    datasets = [
        ("fixed_fpr_deterministic", *fixed["recall"], f"A  Recall gain at ≤{alpha:.0%} FPR", "Deterministic empirical ROC; actual FPR may be below the cap."),
        ("fixed_fpr_interpolated", *fixed["interpolated_recall"], f"B  Recall gain at exactly {alpha:.0%} FPR", "Adjacent upper ROC endpoints; randomized-mixture expectation only."),
        ("tightened_retained_gain", *tightened, "C  Recall gain after tightening", "HiFusion threshold only rises; each original AD_P FP count is the budget."),
    ]
    limit = max(1.0, math.ceil(max(float(np.max(np.abs(data[1]))) for data in datasets)))
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    plot_root = run_root / "plots"
    plot_root.mkdir(parents=True, exist_ok=True)
    outputs = []
    style = {"font.family": "DejaVu Sans", "font.size": 11, "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
        fig.subplots_adjust(left=0.06, right=0.95, top=0.78, bottom=0.20, wspace=0.37)
        for ax, (_, values, counts, title, caption) in zip(axes, datasets):
            image = draw_panel(ax, values, counts, title, norm)
            ax.text(0, -0.17, caption, transform=ax.transAxes, ha="left", va="top", fontsize=8.6, wrap=True)
        color_ax = fig.add_axes([0.965, 0.20, 0.012, 0.58])
        fig.colorbar(image, cax=color_ax, label="Recall difference (percentage points)")
        fig.suptitle("HiFusion vs AD_P: what remains when false positives are controlled?", x=0.06, y=0.965, ha="left", fontsize=18, fontweight="bold")
        fig.text(0.06, 0.875, "Means across seeds 17, 29, 43. Positive / blue = higher HiFusion recall. All three panels use the same color scale.", fontsize=11)
        fig.text(0.06, 0.035, "Development diagnostics from existing scores. Test labels define the operating points; these are not deployment thresholds.", fontsize=10, color="#4d5965")
        for ext in ("png", "pdf"):
            path = plot_root / f"equal_fpr_recall_overview.{ext}"
            fig.savefig(path, dpi=180, bbox_inches="tight")
            outputs.append(path)
        plt.close(fig)
        for name, values, counts, title, caption in datasets:
            fig, ax = plt.subplots(figsize=(8.6, 6.2))
            fig.subplots_adjust(left=0.17, right=0.84, top=0.82, bottom=0.20)
            image = draw_panel(ax, values, counts, title, norm)
            color_ax = fig.add_axes([0.88, 0.20, 0.023, 0.62])
            fig.colorbar(image, cax=color_ax, label="Recall gain (pp)")
            fig.text(0.17, 0.89, "HiFusion − AD_P · mean of three seeds", fontsize=11)
            fig.text(0.17, 0.085, caption, fontsize=9)
            fig.text(0.17, 0.045, "Test ROC diagnostic; not a deployable threshold. Blue = gain; red = loss.", fontsize=9, color="#4d5965")
            for ext in ("png", "pdf"):
                path = plot_root / f"{name}.{ext}"
                fig.savefig(path, dpi=180, bbox_inches="tight")
                outputs.append(path)
            plt.close(fig)
    if source_hashes != {str(p.relative_to(run_root)): sha256(p) for p in (fixed_path, tightening_path)}:
        raise RuntimeError("Source CSV changed during plotting")
    receipt = {
        "status": "PLOTS_COMPLETE", "created_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha256(Path(__file__)), "inputs": source_hashes,
        "alpha": alpha, "classes": CLASSES, "seeds": SEEDS, "conditions": CONDITIONS,
        "unit": "recall percentage points", "aggregation": "unweighted mean of three seed-specific differences",
        "shared_symmetric_color_limit_pp": limit, "matplotlib": matplotlib.__version__, "numpy": np.__version__,
        "plots": {str(p.relative_to(run_root)): sha256(p) for p in outputs},
        "panels": {name: {"mean_recall_gain_pp": values.tolist(), "positive_seed_counts": counts.tolist()} for name, values, counts, _, _ in datasets},
    }
    (plot_root / "plot_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def self_test() -> dict:
    fixed_rows, tight_rows = [], []
    for c, s, d in sorted(expected_cells()):
        for method in METHODS:
            fixed_rows.append(dict(class_name=c, seed=s, condition=d, method=method, alpha=0.05, recall=0.7 + 0.05 * (method == "HiFusion"), fpr=0.04, interpolated_recall=0.72 + 0.06 * (method == "HiFusion")))
        tight_rows.append(dict(class_name=c, seed=s, condition=d, baseline="AD_P", original_gain=0.08, retained_gain=0.03, candidate_fpr=0.04, baseline_fpr=0.05))
    values = fixed_deltas(fixed_rows, 0.05)
    assert np.allclose(values["recall"][0], 5)
    assert np.all(values["recall"][1] == 3)
    assert np.allclose(values["interpolated_recall"][0], 6)
    assert np.allclose(tightening_deltas(tight_rows)[0], 3)
    for name, thunk in (
        ("duplicate", lambda: fixed_deltas(fixed_rows + fixed_rows[:1], 0.05)),
        ("missing_cell", lambda: tightening_deltas(tight_rows[:-1])),
        ("over_cap", lambda: fixed_deltas([{**fixed_rows[0], "fpr": 0.06}] + fixed_rows[1:], 0.05)),
        ("loosening", lambda: tightening_deltas([{**tight_rows[0], "retained_gain": 0.09}] + tight_rows[1:])),
        ("baseline_budget", lambda: tightening_deltas([{**tight_rows[0], "candidate_fpr": 0.06}] + tight_rows[1:])),
        ("percent_input", lambda: fixed_deltas([{**fixed_rows[0], "recall": 70}] + fixed_rows[1:], 0.05)),
    ):
        try:
            thunk()
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected rejection: {name}")
    return {"status": "PASS", "checks": 10, "real_results_read": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
        return
    if not 0 < args.alpha < 1:
        raise ValueError("alpha must be a fraction strictly between 0 and 1")
    receipt = produce(args.run_root.resolve(), args.alpha)
    print(json.dumps({"status": receipt["status"], "outputs": list(receipt["plots"]), "color_limit_pp": receipt["shared_symmetric_color_limit_pp"]}, indent=2))


if __name__ == "__main__":
    main()
