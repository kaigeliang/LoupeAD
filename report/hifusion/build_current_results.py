"""Rebuild paper-only tables/plots from immutable, committed experiment summaries.

Run from any directory with Python 3, numpy and matplotlib. This never runs a
model or writes to an experiment directory. The source commit must be available
locally (git fetch origin main research/hifusion-next-diagnosis). --verify compares numerical outputs with the
checked-in paper products without changing them.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
COMMIT = "8b422d314f6a783bcb57cd21173a7f2ff1fb044e"
PREFIX = "research/outputs/hicrop_current/"
SOURCES = {}


def read_source(path):
    raw = subprocess.check_output(["git", "show", f"{COMMIT}:{PREFIX}{path}"], cwd=ROOT)
    SOURCES[path] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    return raw


def read_csv(path):
    return list(csv.DictReader(io.StringIO(read_source(path).decode())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--records-only", action="store_true", help="Refresh source records without redrawing unchanged figures")
    args = parser.parse_args()
    effects = read_csv("hicrop_budget_allshots_20261120/paired_effects.csv")
    effects = [r for r in effects if r["metric"] == "pixel_ap"]
    candidate = read_csv("global_local_snapshot/metrics/fallback/summary.csv")
    candidate = [r for r in candidate if r["method"] == "normal_fallback"]
    extensions = {}
    for experiment in ["appearance_1-4", "vision_agreement_1-4"]:
        prefix = f"global_local_snapshot/metrics/{experiment}/"
        rows = read_csv(prefix + "summary.csv")
        receipt = json.loads(read_source(prefix + "verified.json"))
        assert SOURCES[prefix + "summary.csv"]["sha256"] == receipt["summary"]
        assert not receipt["advance"]
        extensions[experiment] = {"rows": rows, "receipt": receipt}
    read_source("README.md")
    read_source("global_local_snapshot/RESULTS.md")
    read_source("global_local_snapshot/SNAPSHOT_MANIFEST.json")
    diagnostics = []
    archive_commit = "c9999789b675ce5d0dba56c97a1d65b0d3fc19c4"
    for category in ["cable", "transistor"]:
        source = f"research/outputs/month_20261120/hicrop_global_local_20261120/diagnostics/localization_public_k1s42/{category}.json"
        raw = subprocess.check_output(["git", "show", f"{archive_commit}:{source}"], cwd=ROOT)
        record = json.loads(raw)
        diagnostics.append({"category": category, "commit": archive_commit, "path": source,
                            "sha256": hashlib.sha256(raw).hexdigest(),
                            "class_fpr": record["class_fpr"], "k": record["k"],
                            "seed": record["seed"], "groups": record["groups"]})
    assert len(effects) == 24 and len(candidate) == 8
    print("Effect columns:", ", ".join(effects[0]))
    print("Candidate columns:", ", ".join(candidate[0]))
    output = {"source_commit": COMMIT, "sources": SOURCES,
              "pixel_ap_effects": effects, "visual_candidate": candidate,
              "extensions": extensions,
              "archived_typed_diagnostics": diagnostics,
              "source_status": "Partial working snapshot; original experiment remains active. Missing linked artifacts are not independently verified.",
              "scope": "Existing score summaries only; no new inference or test-label evaluation."}
    content = json.dumps(output, indent=2, ensure_ascii=False) + "\n"
    path = ROOT / "generated/current_results.json"
    if args.verify:
        assert path.read_text() == content, "Paper evidence differs from pinned summaries"
        main_text = (ROOT / "HiFusion.tex").read_text()
        current_table = main_text.split("\\label{tab:current-main}", 1)[1].split("\\end{table}", 1)[0]
        for row in candidate:
            values = "&".join(f"{100*float(row[k]):.2f}" for k in ["image_auroc", "pixel_ap", "aupro_030", "q95_fpr"])
            assert values in current_table.replace(" ", ""), f"Main candidate row does not match: {row['dataset']} K={row['k']}"
        tex = "\n".join(p.read_text() for p in sorted(ROOT.glob("*.tex")))
        labels = re.findall(r"\\label\{([^}]+)\}", tex)
        refs = re.findall(r"\\(?:ref|eqref)\{([^}]+)\}", tex)
        assert len(labels) == len(set(labels)), "Duplicate LaTeX labels"
        assert not (set(refs) - set(labels)), f"Undefined references: {set(refs)-set(labels)}"
        bib_keys = set(re.findall(r"@\w+\{([^,]+),", (ROOT / "references.bib").read_text()))
        cite_keys = {key for group in re.findall(r"\\cite\{([^}]+)\}", tex) for key in group.split(",")}
        assert not (cite_keys - bib_keys), f"Missing bibliography keys: {cite_keys-bib_keys}"
        print("PASS: pinned hashes, main candidate rows, LaTeX references and bibliography keys")
        return
    path.parent.mkdir(exist_ok=True)
    path.write_text(content)
    if args.records_only:
        print("Wrote source records; existing figures retained")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.25), sharey=True)
    for ax, dataset, title in zip(axes, ["visa", "mvtec"], ["VisA (12 categories)", "MVTec AD (15 categories)"]):
        for j, (effect, label, color) in enumerate([
            ("nn", "Nearest neighbor", "#31688e"),
            ("pca", "Subspace residual", "#a83e64")]):
            rows = sorted((r for r in effects if r["dataset"] == dataset and r["effect"] == effect), key=lambda r: int(r["k"]))
            y = np.array([float(r["delta_pp"]) for r in rows])
            lo = np.array([float(r["lo"]) for r in rows])
            hi = np.array([float(r["hi"]) for r in rows])
            x = np.arange(4) + (-.09 if j == 0 else .09)
            ax.errorbar(x, y, yerr=np.vstack((y-lo, hi-y)), fmt="o-", capsize=2.5,
                        color=color, markersize=3.5, linewidth=1, label=label)
        ax.axhline(0, color="#777777", linewidth=.7, linestyle="--")
        ax.set_xticks(range(4), ["1", "2", "4", "8"])
        ax.set_xlabel("Normal reference images (K)")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("HiCrop − Whole-840\nPixel AP (percentage points)")
    axes[1].legend(fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout(pad=.5)
    fig.savefig(ROOT / "figures/scorer_geometry.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(6.8, 2.2))
    ax.set(xlim=(0, 10), ylim=(0, 3.4))
    ax.axis("off")
    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.05",
                                    linewidth=.7, edgecolor="#666666", facecolor=color))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=7.3, linespacing=1.3)
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8,
                                     linewidth=.8, color="#555555"))
    box(.08, 1.2, 1.35, .88, "Query image\n+ K normal\nreferences", "#f0f0f0")
    box(1.9, 2.12, 2.25, .88, "Local DINOv3-B\n4 source windows\nnearest-neighbor distances", "#e7f1f5")
    box(1.9, .35, 2.25, .88, "Global DINOv2-G\nwhole-image SubspaceAD\nnormal residual G", "#eee8f1")
    box(4.65, 2.12, 2.15, .88, "RGB-guided local map\nnormal-reference fallback\nH = (L²G)^(1/3)", "#e7f1f5")
    box(4.65, .35, 2.15, .88, "Separate image head\n√(E S) × √(prominence)\nfixed half-background map", "#eee8f1")
    box(7.3, 2.12, 2.35, .88, "Pixel localization H\nevaluated independently\nof image rejection", "#e9f1e8")
    box(7.3, .35, 2.35, .88, "Image alarm\nthreshold from 20 normals\nreport actual recall / FPR", "#f7eddf")
    for a,b in [((1.43,1.83),(1.9,2.5)),((1.43,1.4),(1.9,.8)),
                ((4.15,2.55),(4.65,2.55)),((4.15,.8),(4.65,.8)),
                ((4.15,.95),(4.65,2.3)),((4.15,2.3),(4.65,1.0)),
                ((6.8,2.55),(7.3,2.55)),((6.8,.8),(7.3,.8))]: arrow(a,b)
    ax.text(5, 3.23, "Multi-encoder candidate: a different system from the controlled DINOv2-S study",
            fontsize=8, ha="center", va="center")
    fig.tight_layout(pad=.2)
    fig.savefig(ROOT / "figures/current_system.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print("Wrote current_results.json and two scientific figures")


if __name__ == "__main__":
    main()
