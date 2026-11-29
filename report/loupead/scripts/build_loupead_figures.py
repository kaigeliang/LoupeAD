"""Generate publication-grade vector PDF figures (fig1-fig4) for the LoupeAD course report."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

REPORT_DIR = Path(__file__).resolve().parent.parent
FIG_DIR = REPORT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LEDGER = json.loads((REPORT_DIR / "scripts" / "loupead_ledger.json").read_text())

PAPER_REPO = REPORT_DIR.parents[1]
ADAPTIVE_ZOOM = PAPER_REPO.parent / "adaptive-zoom"
CV_ROOT = PAPER_REPO.parents[2]
OUTPUTS = CV_ROOT / "outputs"
P1P2_FIGS = PAPER_REPO / "research" / "outputs" / "course_p1p2" / "figures"

EXAMPLES_PNG = OUTPUTS / "hicrop_region_readout_20261121" / "examples.png"
CANDLE_ERR = OUTPUTS / "hicrop_global_local_20261120" / "checks" / "errors_candle_k8.jpg"
MAC2_ERR = OUTPUTS / "hicrop_global_local_20261120" / "checks" / "errors_macaroni2_k1.jpg"
SPEC_NPZ = ADAPTIVE_ZOOM / "results" / "spectra.npz"
SPEC_CSV = ADAPTIVE_ZOOM / "results" / "spectral_stats.csv"
CUR_RESULTS_JSON = PAPER_REPO / "report" / "hifusion" / "generated" / "current_results.json"
BUDGET_CSV = OUTPUTS / "hicrop_budget_allshots_20261120" / "class_seed_metrics.csv"

C_OURS = "#0072B2"
C_OURS_DARK = "#004D7A"
C_V2S = "#009E73"
C_PRIOR = "#D55E00"
C_ACCENT = "#E69F00"
C_GRAY = "#5A6577"
C_LIGHT = "#EEF6FB"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
})


def crop_pil(path: Path, box: tuple[int, int, int, int]) -> np.ndarray:
    im = Image.open(path).convert("RGB").crop(box)
    return np.asarray(im)


def build_fig1_teaser() -> None:
    """Two-panel teaser: (a) VisA-12 shot progression (Part 1 -> 2 -> 3); (b) Simplicity vs Accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.28})

    shots = [1, 2, 4, 8]
    x = np.arange(len(shots))

    # Panel (a)
    ax = axes[0]
    series = [
        ("Part 1: Template Diff.", LEDGER["visa12"]["template"]["pixel_ap"], C_GRAY, ":", "s", 1.3),
        ("Part 2: AnomalyDINO (v2-S)", LEDGER["visa12"]["anomalydino"]["pixel_ap"], C_PRIOR, "--", "^", 1.5),
        ("Part 3a: LoupeAD (v2-S, agn.)", LEDGER["visa12"]["pure_v2s"]["pixel_ap"], C_V2S, "-.", "D", 1.6),
        ("Part 3b: LoupeAD (v3-B, Bilin.+σ=4)", LEDGER["visa12"]["pure_v3b_bilin"]["pixel_ap"], "#56B4E9", "-", "o", 1.6),
        ("Part 3b: LoupeAD (v3-B + RGB)", LEDGER["visa12"]["pure_v3b_rgb"]["pixel_ap"], C_OURS, "-", "o", 2.2),
    ]
    for label, d, color, ls, mk, lw in series:
        ys = np.array([d[str(k)]["mean"] for k in shots])
        sd = np.array([d[str(k)]["sd"] for k in shots])
        ax.plot(x, ys, ls=ls, marker=mk, color=color, lw=lw, markersize=4.2, label=label)
        ax.fill_between(x, ys - sd, ys + sd, color=color, alpha=0.12, lw=0)

    ax.annotate("+8.8 AP (same v2-S)", xy=(2, 48.78), xytext=(0.15, 50.8),
                fontsize=6.1, color=C_V2S, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_V2S, lw=0.8))
    ax.annotate("62.6% AP (99.1% P-AUC)", xy=(2, 62.56), xytext=(0.05, 67.2),
                fontsize=6.1, color=C_OURS_DARK, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_OURS_DARK, lw=0.8))

    ax.set_xticks(x)
    ax.set_xticklabels(["1-shot", "2-shot", "4-shot", "8-shot"], fontsize=7.4)
    ax.set_ylabel("VisA-12 Pixel AP (%)", fontsize=7.6)
    ax.set_ylim(0, 74)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.set_title("(a) Part 1 $\\rightarrow$ Part 2 $\\rightarrow$ Part 3 Progression (3 seeds)", fontsize=7.7, fontweight="bold", pad=5)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.30), fontsize=5.4,
              frameon=True, framealpha=0.95, edgecolor="#CBD5E1", handlelength=1.7, borderpad=0.30, labelspacing=0.20)

    # Panel (b)
    ax2 = axes[1]
    pts = [
        ("AnomalyDINO\n(Part 2, 22M)", 91.35, 39.14, C_PRIOR, "^", 46, (-2, -20), "left"),
        ("GATE-AD\n(Trained)", 95.18, 38.11, "#8C564B", "s", 44, (4, -18), "center"),
        ("SubspaceAD\n(1.1B)", 94.43, 40.19, "#9467BD", "P", 50, (-4, 8), "center"),
        ("FoundAD\n(1/4-sh, 8–16h)", 93.23, 43.78, "#C44E52", "X", 48, (-6, -19), "center"),
        ("LoupeAD\n(v2-S, 22M)", 92.89, 47.59, C_V2S, "D", 50, (-10, 8), "center"),
        ("LoupeAD (Ours)\n(v3-B, 32K views)", 95.09, 61.02, C_OURS, "*", 135, (-10, -21), "right"),
        ("Routed ext.\n(104K, 3.25$\\times$ views)", 96.23, 61.02, "#64748B", "o", 40, (0, -22), "center"),
    ]
    for name, ix, py, col, mk, sz, (dx, dy), ha in pts:
        ax2.scatter([ix], [py], color=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.5)
        fw = "bold" if "Ours" in name else "normal"
        ax2.annotate(name, xy=(ix, py), xytext=(dx, dy), textcoords="offset points", ha=ha,
                     fontsize=5.5, color=col if fw == "bold" else "#2B303A", fontweight=fw, linespacing=1.08)

    ax2.annotate("", xy=(96.08, 61.02), xytext=(95.28, 61.02),
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.95, ls="--"))
    ax2.text(95.68, 62.6, "+0.0 AP\n3.25$\\times$ views\n2.13$\\times$ bank", fontsize=5.2, color="#475569", ha="center", linespacing=1.04)

    ax2.set_xlabel("VisA-12 Mean Image AUROC (%)", fontsize=7.6)
    ax2.set_ylabel("VisA-12 Mean Pixel AP (%)", fontsize=7.6)
    ax2.set_xlim(90.6, 97.4)
    ax2.set_ylim(31.5, 70.5)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.set_title("(b) Accuracy vs. Simplicity (VisA-12)", fontsize=7.7, fontweight="bold", pad=5)

    fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.175)
    out = FIG_DIR / "fig1_teaser.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


def build_fig2_spectral() -> None:
    """Clean 4-panel spectral & scorer-geometry diagnosis with zero text/point overlap."""
    cur_data = json.loads(CUR_RESULTS_JSON.read_text())
    effects = cur_data["pixel_ap_effects"]
    spectra = np.load(SPEC_NPZ)
    rows = list(csv.DictReader(open(SPEC_CSV)))

    ap_map: dict[tuple[str, str, str, str], list[float]] = {}
    with open(BUDGET_CSV) as f:
        for r in csv.DictReader(f):
            if int(r["k"]) != 4:
                continue
            key = (r["dataset"], r["category"], r["geometry"], r["rule"])
            ap_map.setdefault(key, []).append(float(r["pixel_ap"]) * 100.0)

    fig, axes = plt.subplots(1, 4, figsize=(9.8, 2.45), gridspec_kw={"width_ratios": [1.08, 1.05, 0.98, 1.08]})

    # (a) Scorer-geometry reversal
    ax = axes[0]
    x = np.arange(4)
    for ds, ls, mk_nn, mk_pca, lbl_prefix in [
        ("visa", "-", "o", "s", "VisA"),
        ("mvtec", "--", "^", "D", "MVTec"),
    ]:
        r_nn = sorted((r for r in effects if r["dataset"] == ds and r["effect"] == "nn"), key=lambda r: int(r["k"]))
        r_pca = sorted((r for r in effects if r["dataset"] == ds and r["effect"] == "pca"), key=lambda r: int(r["k"]))
        y_nn = [float(r["delta_pp"]) for r in r_nn]
        y_pca = [float(r["delta_pp"]) for r in r_pca]
        ax.plot(x, y_nn, linestyle=ls, marker=mk_nn, color=C_OURS, markersize=4.2, linewidth=1.35, label=f"{lbl_prefix} 1-NN")
        ax.plot(x, y_pca, linestyle=ls, marker=mk_pca, color=C_PRIOR, markersize=4.2, linewidth=1.35, label=f"{lbl_prefix} PCA")
    ax.axhline(0, color="#666666", linestyle=":", linewidth=0.8)
    ax.fill_between([-0.2, 3.2], 0, 2.0, color="#e6f2f8", alpha=0.35)
    ax.fill_between([-0.2, 3.2], -3.0, 0, color="#fdebe4", alpha=0.35)
    ax.set_xlim(-0.2, 3.2)
    ax.set_ylim(-2.85, 1.65)
    ax.set_xticks(x, ["1", "2", "4", "8"])
    ax.set_xlabel("Normal references ($K$)")
    ax.set_ylabel("4-Window $-$ Whole-840\nPixel AP (pts)")
    ax.set_title("(a) Scorer-geometry contrast", fontsize=8.6, fontweight="bold", pad=5)
    ax.legend(loc="center right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=6.0, ncol=1)
    ax.grid(alpha=0.16)

    # (b) Cumulative eigenspectrum
    ax = axes[1]
    dims = np.arange(1, 385)
    visa_w_cum, visa_c_cum = [], []
    for r in rows:
        if r["dataset"] == "visa":
            cat = r["category"]
            ew = spectra[f"visa_{cat}_w840"]
            ec = spectra[f"visa_{cat}_crop"]
            visa_w_cum.append(np.cumsum(ew) / np.sum(ew))
            visa_c_cum.append(np.cumsum(ec) / np.sum(ec))
    vw_mean = np.mean(visa_w_cum, axis=0) * 100.0
    vc_mean = np.mean(visa_c_cum, axis=0) * 100.0
    ax.plot(dims, vw_mean, color=C_OURS, linewidth=1.5, label="Whole-840 ($d_{99}=188.5$)")
    ax.plot(dims, vc_mean, color=C_PRIOR, linewidth=1.5, label="4-Window ($d_{99}=231.9$)")
    ax.axhline(99.0, color="#666666", linestyle=":", linewidth=0.8)
    ax.axvline(188.5, color=C_OURS, linestyle="--", linewidth=0.85, alpha=0.8)
    ax.axvline(231.9, color=C_PRIOR, linestyle="--", linewidth=0.85, alpha=0.8)
    ax.annotate("", xy=(231.9, 92.2), xytext=(188.5, 92.2), arrowprops=dict(arrowstyle="<->", color="#222222", lw=0.9))
    ax.text(210.2, 87.2, "+43.4 dims\n(12/12 cls)", ha="center", va="top", fontsize=6.4, color="#222222",
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.75))
    ax.set_xlim(1, 295)
    ax.set_ylim(55, 100.5)
    ax.set_xlabel("Principal component $k$")
    ax.set_ylabel("Cumulative variance (%)")
    ax.set_title("(b) Cumulative eigenspectrum", fontsize=8.6, fontweight="bold", pad=5)
    ax.legend(loc="lower right", frameon=False, fontsize=6.2)
    ax.grid(alpha=0.16)

    # (c) 27/27 d_99 expansion — place callout cleanly in top-left blank zone (never touches VisA dots!)
    ax = axes[2]
    for ds, color, marker, label in [
        ("visa", C_PRIOR, "o", "VisA $d_{99}$ (12/12 up)"),
        ("mvtec", C_OURS, "s", "MVTec $d_{99}$ (15/15 up)"),
    ]:
        sub = [r for r in rows if r["dataset"] == ds]
        xv = np.array([float(r["w840_d99"]) for r in sub])
        yv = np.array([float(r["crop_d99"]) for r in sub])
        ax.scatter(xv, yv, color=color, marker=marker, s=20, alpha=0.90, edgecolors="white", linewidth=0.35, label=label, zorder=4)
    lims = [120, 275]
    ax.plot(lims, lims, color="#666666", linestyle="--", linewidth=0.8)
    ax.fill_between(lims, lims, [275, 275], color="#fdebe4", alpha=0.35)
    ax.text(124, 267, "$d_{99}$ up in 27/27 cls\n(erank up in 25/27)", fontsize=6.1, color="#882200", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=5)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Whole-840 $d_{99}$")
    ax.set_ylabel("Four-Window $d_{99}$")
    ax.set_title("(c) 27/27 $d_{99}$ expansion", fontsize=8.6, fontweight="bold", pad=5)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none", fontsize=6.1)
    ax.grid(alpha=0.16)

    # (d) Effective-rank inflation vs Interaction I_c — non-overlapping offsets + white bbox
    ax = axes[3]
    visa_sub = [r for r in rows if r["dataset"] == "visa"]
    dx = np.array([float(r["delta_erank"]) for r in visa_sub])
    iy, cats = [], []
    for r in visa_sub:
        c = r["category"]
        cats.append(c)
        c_nn = np.mean(ap_map[("visa", c, "crop", "nn")])
        w_nn = np.mean(ap_map[("visa", c, "w840", "nn")])
        c_pca = np.mean(ap_map[("visa", c, "crop", "pca")])
        w_pca = np.mean(ap_map[("visa", c, "w840", "pca")])
        iy.append((c_pca - w_pca) - (c_nn - w_nn))
    iy = np.array(iy)
    ax.scatter(dx, iy, color=C_PRIOR, s=22, alpha=0.92, edgecolors="white", linewidth=0.4, zorder=4)
    m, b = np.polyfit(dx, iy, 1)
    x_line = np.linspace(dx.min() - 0.4, dx.max() + 0.4, 50)
    ax.plot(x_line, m * x_line + b, color="#333333", linestyle="-", linewidth=1.05, alpha=0.8, zorder=2)
    ax.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7, zorder=1)
    # Use offset points with clean alignment so NO label crosses dashed zero line or points
    highlight = {
        "macaroni1": ((5, 4), "left", "bottom"),
        "capsules": ((5, -8), "left", "top"),
        "pcb2": ((4, 6), "left", "bottom"),
        "candle": ((-6, -8), "right", "top"),
        "cashew": ((0, 7), "center", "bottom"),
        "pipe_fryum": ((-6, 6), "right", "bottom"),
    }
    for x_val, y_val, c_name in zip(dx, iy, cats):
        if c_name in highlight:
            (ox, oy), ha, va = highlight[c_name]
            ax.annotate(c_name.replace("_", " "), xy=(x_val, y_val), xytext=(ox, oy),
                        textcoords="offset points", ha=ha, va=va, fontsize=6.0, color="#1E293B",
                        bbox=dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.82), zorder=5)
    ax.text(
        0.04, 0.07,
        "VisA $\\rho = -0.741$ ($p = 0.006$)\nMVTec $\\rho = +0.054$ (n.s.)",
        transform=ax.transAxes, fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#fdf6f6", edgecolor="#d8bcbc", linewidth=0.6), zorder=5
    )
    ax.set_xlim(0.3, 10.7)
    ax.set_ylim(-8.5, 1.55)
    ax.set_xlabel("Rank inflation $\\Delta\\mathrm{erank}$")
    ax.set_ylabel("Interaction $I_c$ (Pixel AP pts)")
    ax.set_title("(d) VisA $\\Delta\\mathrm{erank}$ vs. $I_c$", fontsize=8.6, fontweight="bold", pad=5)
    ax.grid(alpha=0.16)

    fig.tight_layout(pad=0.4, w_pad=0.9)
    out = FIG_DIR / "fig2_spectral.pdf"
    fig.savefig(out, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Saved", out)


def build_fig3_loupead_method() -> None:
    """Clean architecture diagram using GENUINE defect-free ref, defective query, LoupeAD map, and PCB2 RGB zoom."""
    fig = plt.figure(figsize=(7.2, 2.75))
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 39)
    ax.axis("off")

    # Genuine assets (ZERO duplicate placeholder reuse!):
    candle_norm = crop_pil(CANDLE_ERR, (14, 697, 291, 974))     # Defect-free normal candle 0261
    candle_query = crop_pil(CANDLE_ERR, (14, 386, 291, 664))    # Defective candle 036 with cyan GT
    candle_map = crop_pil(CANDLE_ERR, (352, 386, 629, 664))     # Genuine LoupeAD heatmap on candle 036
    pcb2_coarse = crop_pil(EXAMPLES_PNG, (736, 331, 1016, 611)) # Real 4-Win Bilin.+sigma=4 map (PCB2)
    pcb2_rgb = crop_pil(EXAMPLES_PNG, (1074, 331, 1354, 611))   # Real LoupeAD RGB-guided map (PCB2)

    def rbox(x, y, w, h, fc, ec, lw=0.95, ls="-", r=0.9, z=2):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.22,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z)
        ax.add_patch(p)
        return p

    def arrow(x1, y1, x2, y2, col="#334155", lw=1.05, ls="-", rad=0.0):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=3.6,head_width=2.1",
                            color=col, linewidth=lw, linestyle=ls,
                            connectionstyle=f"arc3,rad={rad}", zorder=6)
        ax.add_patch(a)

    # Outer stage containers
    rbox(0.8, 2.3, 30.8, 35.3, "#F8FAFC", "#CBD5E1", lw=0.8, r=1.0, z=0)
    ax.text(16.2, 35.9, "1. 4-Window Encoding", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1E293B")

    rbox(33.2, 2.3, 32.0, 35.3, "#F4F9FD", "#93C5FD", lw=0.8, r=1.0, z=0)
    ax.text(49.2, 35.9, "2. Cosine 1-NN & Overlap Stitch", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_OURS_DARK)

    rbox(66.8, 2.3, 32.4, 35.3, "#F4FAF7", "#86EFAC", lw=0.8, r=1.0, z=0)
    ax.text(83.0, 35.9, "3. Dual Outputs from 56$\\times$56 Canvas", ha="center", va="center", fontsize=6.9, fontweight="bold", color="#065F46")

    # Stage 1: Normal Refs (defect-free) & Defective Query (genuinely different image!)
    win_cols = [C_OURS, C_V2S, C_ACCENT, C_PRIOR]
    ax.text(8.1, 32.7, "K Normal Refs", ha="center", fontsize=6.2, fontweight="bold", color="#334155")
    ax.imshow(candle_norm, extent=(4.2, 12.0, 24.0, 31.8), zorder=3, aspect="auto")
    for (wx, wy), wc in zip([(4.3, 27.3), (7.4, 27.3), (4.3, 24.1), (7.4, 24.1)], win_cols):
        ax.add_patch(Rectangle((wx, wy), 4.5, 4.4, fill=False, edgecolor=wc, lw=0.85, zorder=4))
    ax.text(8.1, 22.9, "4 corner crops (4/7)\n$\\times$ 8 rot. = 32K views", ha="center", va="top", fontsize=5.1, color="#475569", linespacing=1.10)

    ax.text(8.1, 16.4, "Query Image", ha="center", fontsize=6.2, fontweight="bold", color="#334155")
    ax.imshow(candle_query, extent=(4.2, 12.0, 7.6, 15.4), zorder=3, aspect="auto")
    for (wx, wy), wc in zip([(4.3, 10.9), (7.4, 10.9), (4.3, 7.7), (7.4, 7.7)], win_cols):
        ax.add_patch(Rectangle((wx, wy), 4.5, 4.4, fill=False, edgecolor=wc, lw=0.85, zorder=4))
    ax.text(8.1, 5.2, "4 query windows\n(32$\\times$32 grid each)", ha="center", va="center", fontsize=5.1, color="#475569", linespacing=1.10)

    # Frozen ViT
    rbox(17.1, 12.0, 13.2, 15.6, C_LIGHT, C_OURS, lw=1.15, r=0.9, z=2)
    ax.text(23.7, 24.7, "Frozen ViT", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C_OURS_DARK)
    ax.text(23.7, 21.5, "(training-free)", ha="center", va="center", fontsize=5.8, color=C_OURS)
    ax.text(23.7, 16.4, "DINOv2-S/14 (3a)\nor\nDINOv3-B/16 (3b)", ha="center", va="center", fontsize=5.3, color="#334155", linespacing=1.18)
    arrow(12.4, 27.9, 16.8, 22.5, C_OURS)
    arrow(12.4, 11.5, 16.8, 16.2, C_OURS)

    # Stage 2: Normal Bank B & Cosine 1-NN
    rbox(34.6, 23.2, 15.2, 9.0, "#FFFFFF", C_V2S, lw=0.95, r=0.8, z=2)
    ax.text(42.2, 29.8, "Normal Bank B", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#065F46")
    ax.text(42.2, 26.0, "32K views (3.25$\\times$ fewer\nviews; 2.13$\\times$ less FP16 bank)", ha="center", va="center", fontsize=5.0, color="#475569", linespacing=1.14)
    arrow(30.7, 23.0, 34.3, 27.2, C_V2S)

    rbox(34.6, 8.2, 15.2, 11.4, "#FFFBF2", C_ACCENT, lw=1.05, r=0.8, z=2)
    ax.text(42.2, 17.2, "Cosine 1-NN Match", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#92400E")
    ax.text(42.2, 13.4, "$d(z,B)=1-\\max_{b\\in B} z^\\top b$", ha="center", va="center", fontsize=5.6, color="#1E293B")
    ax.text(42.2, 10.0, "Immune to 27/27 $d_{99}$ drift", ha="center", va="center", fontsize=5.0, color="#78350F")
    arrow(30.7, 16.0, 34.3, 14.0, C_OURS)
    arrow(42.2, 22.8, 42.2, 20.0, C_V2S)

    # Stage 2 right: Shared 56x56 Canvas (real LoupeAD candle 036 map)
    rbox(51.8, 9.5, 12.1, 18.2, "#FFFFFF", C_OURS, lw=1.25, r=0.8, z=2)
    ax.text(57.85, 25.8, "56$\\times$56 Canvas", ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_OURS_DARK)
    ax.imshow(candle_map, extent=(53.4, 62.3, 15.0, 23.9), zorder=3, aspect="auto")
    ax.text(57.85, 12.2, "1-pass stitch:\n$M^{(10)}$ (img) & $M_{\\mathrm{pix}}$ (pix)", ha="center", va="center", fontsize=4.8, color="#475569", linespacing=1.12)
    arrow(50.2, 14.0, 51.5, 18.2, C_OURS_DARK)

    # Stage 3 top: Image Score & OK/NG
    rbox(68.2, 21.6, 29.6, 11.2, "#FFFFFF", C_OURS, lw=0.95, r=0.8, z=2)
    ax.text(83.0, 30.8, "Image Score & OK/NG Decision", ha="center", va="center", fontsize=6.2, fontweight="bold", color=C_OURS_DARK)
    ax.text(83.0, 27.4, "$s = \\mathrm{TopMean}_{31}(M^{(10)})$  (unit weights)", ha="center", va="center", fontsize=5.2, color="#1E293B")
    ax.text(83.0, 23.8, "20 held-out normals $\\rightarrow$ q95 (linear) $\\rightarrow$ OK / NG", ha="center", va="center", fontsize=5.0, color="#065F46", fontweight="bold")
    arrow(64.3, 21.8, 67.8, 26.8, C_OURS)

    # Stage 3 bottom: Pixel Localization with genuine coarse vs RGB-guided PCB2 side-by-side!
    rbox(68.2, 4.4, 29.6, 14.4, "#FFFFFF", C_V2S, lw=0.95, r=0.8, z=2)
    ax.text(83.0, 17.0, "Pixel Localization (448$\\times$448, r=8)", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#065F46")
    ax.text(75.5, 12.2, "Upsample $M_{\\mathrm{pix}}$ + RGB-Guided\n($r{=}8,\\,\\epsilon{=}0.04^2$, 0 params)\n+4.70 VisA / +1.11 MVTec AP", ha="center", va="center", fontsize=4.85, color="#334155", linespacing=1.15)
    ax.text(75.5, 7.0, "Aligned RGB edge transfer\n($O(N)$ CPU, 40.4 ms)", ha="center", va="center", fontsize=4.75, color=C_V2S, style="italic", linespacing=1.10)
    # Real coarse vs RGB-guided pair (PCB2)
    ax.imshow(pcb2_coarse, extent=(83.4, 89.2, 7.6, 13.5), zorder=3, aspect="auto")
    ax.imshow(pcb2_rgb, extent=(91.2, 97.0, 7.6, 13.5), zorder=3, aspect="auto")
    ax.add_patch(Rectangle((91.2, 7.6), 5.8, 5.9, fill=False, edgecolor=C_OURS, lw=1.0, zorder=4))
    arrow(89.3, 10.5, 91.1, 10.5, C_OURS_DARK, lw=0.85)
    ax.text(86.3, 5.7, "Coarse", ha="center", va="center", fontsize=4.6, color="#475569")
    ax.text(94.1, 5.7, "RGB-Guided", ha="center", va="center", fontsize=4.6, color=C_OURS_DARK, fontweight="bold")
    arrow(64.3, 15.4, 67.8, 11.4, C_V2S)

    # Dashed RGB guidance line along bottom
    ax.plot([8.1, 8.1, 75.5], [3.1, 0.9, 0.9], color=C_V2S, lw=0.9, ls="--", zorder=5)
    arrow(75.5, 0.9, 75.5, 4.1, col=C_V2S, lw=0.9, ls="--")
    ax.text(42.0, 0.9, "Query RGB edge guidance (parameter-free, aligned to 448×448)", ha="center", va="center",
            fontsize=5.1, color=C_V2S, bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none"), zorder=7)

    out = FIG_DIR / "fig3_loupead_method.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


def build_fig4_qualitative_failures() -> None:
    """5 strictly 1:1 square representative difficult & failure cases (input, GT, heatmaps)."""
    fp1 = P1P2_FIGS / "failures" / "failure_page_01.png"
    sq = P1P2_FIGS / "six_class_qualitative.png"

    # Case 1 (Core-6 chewinggum, Part 1 FP) — true all-zero black GT mask
    c1_in = crop_pil(fp1, (27, 163, 503, 639))
    c1_gt = np.zeros((476, 476, 3), dtype=np.uint8)
    c1_map = crop_pil(fp1, (1112, 163, 1588, 639))
    c1_mask = crop_pil(fp1, (1655, 163, 2131, 639))

    # Case 2 (Core-6 candle, Part 1 & 2 scale FN)
    c2_in = crop_pil(sq, (61, 137, 413, 488))
    c2_gt = crop_pil(sq, (506, 137, 858, 488))
    c2_tpl = crop_pil(sq, (952, 137, 1304, 488))
    c2_ad = crop_pil(sq, (1842, 137, 2194, 488))

    # Case 3 (Hard PCB pcb2 1-shot, Part 3 RGB Edge Gain — square 280x280 panels from examples.png Row 1)
    c3_rgb = crop_pil(EXAMPLES_PNG, (397, 331, 677, 611))
    c3_bil = crop_pil(EXAMPLES_PNG, (736, 331, 1016, 611))
    c3_ours = crop_pil(EXAMPLES_PNG, (1074, 331, 1354, 611))
    c3_shf = crop_pil(EXAMPLES_PNG, (1413, 331, 1693, 611))

    # Case 4 (Multi-Inst. macaroni2 normal 0208, Part 3 & GATE-AD Glint FP — square 277x277 + black GT)
    c4_in = crop_pil(MAC2_ERR, (14, 697, 291, 974))
    c4_gt = np.zeros((277, 277, 3), dtype=np.uint8)
    c4_loupe = crop_pil(MAC2_ERR, (352, 697, 629, 974))
    c4_gate = crop_pil(MAC2_ERR, (690, 697, 967, 974))

    # Case 5 (Multi-Inst. macaroni2 defect 051, Part 3 & GATE-AD Faint-Crack FN — square 277x277 + 2x GT zoom)
    c5_in = crop_pil(MAC2_ERR, (14, 1007, 291, 1284))
    c5_zoom = crop_pil(MAC2_ERR, (145, 1132, 283, 1270))  # 138x138 square around bottom-right pasta cyan GT
    c5_loupe = crop_pil(MAC2_ERR, (352, 1007, 629, 1284))
    c5_gate = crop_pil(MAC2_ERR, (690, 1007, 967, 1284))

    W, H = 7.0, 3.55
    fig = plt.figure(figsize=(W, H))
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=1)
    ax_bg.set_xlim(0.0, W)
    ax_bg.set_ylim(0.0, H)
    ax_bg.axis("off")

    mx, my, gx, gy = 0.04, 0.03, 0.14, 0.08
    cw = (W - 2 * mx - gx) / 2.0  # 3.39 in
    ch = (H - 2 * my - 2 * gy) / 3.0  # 1.11 in
    col_x = [mx, mx + cw + gx]
    row_y = [H - my - ch, H - my - 2 * ch - gy, my]

    cards_spec = [
        (
            0, 0, False, "#C2410C",
            "Case 1 (Core-6 chewinggum) — Part 1 Pose FP",
            [(c1_in, "Input (Normal)"), (c1_gt, "GT (All-Zero)"), (c1_map, "Template (FP)"), (c1_mask, "Alarm Mask")],
        ),
        (
            0, 1, False, "#B45309",
            "Case 2 (Core-6 candle) — Part 1 & 2 Tiny-Flaw FN",
            [(c2_in, "Input (Tiny Flaw)"), (c2_gt, "Official GT"), (c2_tpl, "Template (FN)"), (c2_ad, "AnomalyDINO (FN)")],
        ),
        (
            1, 0, True, C_OURS,
            "Case 3 (Hard PCB pcb2, 1-shot) — Part 3 RGB Edge Gain",
            [(c3_rgb, "RGB + Cyan GT"), (c3_bil, "Bilin.+σ=4 (Halo)"), (c3_ours, "LoupeAD + RGB"), (c3_shf, "Shifted-RGB Ctrl")],
        ),
        (
            1, 1, False, "#6D28D9",
            "Case 4 (Multi-Inst. macaroni2 0208) — Part 3 Glint FP",
            [(c4_in, "Input (0208)"), (c4_gt, "GT (All-Zero)"), (c4_loupe, "LoupeAD (FP)"), (c4_gate, "GATE-AD (FP)")],
        ),
        (
            2, 0, False, "#6D28D9",
            "Case 5 (Multi-Inst. macaroni2 051) — Part 3 Faint FN",
            [(c5_in, "Input + GT (051)"), (c5_zoom, "GT Zoom (2×)"), (c5_loupe, "LoupeAD (FN)"), (c5_gate, "GATE-AD (FN)")],
        ),
    ]

    hh = 0.18
    tile = 0.77
    px, tx, py = 0.065, 0.06, 0.035

    for r, c, is_hero, col, header, panels in cards_spec:
        cx, cy = col_x[c], row_y[r]
        fc = "#F0F8FF" if is_hero else "#FFFFFF"
        ec = C_OURS if is_hero else "#CBD5E1"
        lw = 1.1 if is_hero else 0.75
        ax_bg.add_patch(FancyBboxPatch(
            (cx, cy), cw, ch,
            boxstyle="round,pad=0,rounding_size=0.05",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=1,
        ))
        # Header band + left accent bar
        ax_bg.add_patch(FancyBboxPatch(
            (cx + 0.01, cy + ch - hh), cw - 0.02, hh - 0.01,
            boxstyle="round,pad=0,rounding_size=0.04",
            facecolor=col, edgecolor="none", alpha=0.12, zorder=2,
        ))
        ax_bg.add_patch(Rectangle(
            (cx + 0.01, cy + ch - hh), 0.04, hh - 0.01,
            facecolor=col, edgecolor="none", alpha=0.95, zorder=3,
        ))
        ax_bg.text(
            cx + 0.085, cy + ch - hh / 2.0, header,
            fontsize=6.5, fontweight="bold",
            color=C_OURS_DARK if is_hero else col,
            va="center", ha="left", zorder=4,
        )

        for i, (img, title) in enumerate(panels):
            xi = cx + px + i * (tile + tx)
            yi = cy + py
            ax = fig.add_axes([xi / W, yi / H, tile / W, tile / H], zorder=5)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            is_ours_panel = is_hero and i == 2
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(1.55 if is_ours_panel else 0.7)
                sp.set_edgecolor(C_OURS if is_ours_panel else "#CBD5E1")
            ax.set_title(
                title, fontsize=5.7, pad=2.0,
                fontweight="bold" if is_ours_panel else "normal",
                color=C_OURS_DARK if is_ours_panel else "#1E293B",
            )

    # Bottom-right (2, 1): Diagnostic Summary & Visual Key card
    kx, ky = col_x[1], row_y[2]
    ax_bg.add_patch(FancyBboxPatch(
        (kx, ky), cw, ch,
        boxstyle="round,pad=0,rounding_size=0.05",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.75, zorder=1,
    ))
    ax_bg.add_patch(FancyBboxPatch(
        (kx + 0.01, ky + ch - hh), cw - 0.02, hh - 0.01,
        boxstyle="round,pad=0,rounding_size=0.04",
        facecolor="#E2E8F0", edgecolor="none", zorder=2,
    ))
    ax_bg.text(
        kx + 0.085, ky + ch - hh / 2.0, "Diagnostic Summary & Visual Key",
        fontsize=6.5, fontweight="bold", color="#0F172A", va="center", ha="left", zorder=4,
    )

    # Visual key strip row: inferno colorbar + cyan GT + blue Ours swatches
    cb_y = ky + 0.74
    cb_x, cb_w, cb_h = kx + 0.28, 0.78, 0.085
    ax_cb = fig.add_axes([cb_x / W, cb_y / H, cb_w / W, cb_h / H], zorder=5)
    ax_cb.imshow(np.linspace(0, 1, 256).reshape(1, -1), cmap="inferno", aspect="auto")
    ax_cb.set_xticks([])
    ax_cb.set_yticks([])
    for sp in ax_cb.spines.values():
        sp.set_linewidth(0.6)
        sp.set_edgecolor("#94A3B8")
    ax_bg.text(cb_x - 0.04, cb_y + cb_h / 2.0, "Low", fontsize=5.3, color="#475569", ha="right", va="center", zorder=4)
    ax_bg.text(cb_x + cb_w + 0.04, cb_y + cb_h / 2.0, "High", fontsize=5.3, color="#475569", ha="left", va="center", zorder=4)
    ax_bg.text(cb_x + cb_w / 2.0, cb_y + cb_h + 0.02, "Anomaly Heatmap", fontsize=5.2, color="#334155", ha="center", va="bottom", zorder=4)

    # Cyan GT swatch
    gt_x = kx + 1.48
    ax_bg.add_patch(Rectangle((gt_x, cb_y), 0.14, 0.09, facecolor="#0F172A", edgecolor="#94A3B8", lw=0.6, zorder=4))
    ax_bg.add_patch(Rectangle((gt_x + 0.03, cb_y + 0.02), 0.08, 0.05, facecolor="none", edgecolor="#00E5FF", lw=1.1, zorder=5))
    ax_bg.text(gt_x + 0.18, cb_y + 0.045, "Cyan = GT", fontsize=5.4, color="#1E293B", va="center", ha="left", zorder=4)

    # Blue Ours (+RGB) swatch
    ob_x = kx + 2.38
    ax_bg.add_patch(Rectangle((ob_x, cb_y), 0.14, 0.09, facecolor="#EEF6FB", edgecolor=C_OURS, lw=1.4, zorder=4))
    ax_bg.text(ob_x + 0.18, cb_y + 0.045, "Ours (+RGB)", fontsize=5.4, fontweight="bold", color=C_OURS_DARK, va="center", ha="left", zorder=4)

    takeaways = [
        ("#D55E00", ky + 0.56, "Case 1 (Part 1 FP): Sub-pixel pose/light shift alarms pixel diff."),
        ("#D97706", ky + 0.41, "Case 2 (Part 1/2 FN): 448² resize shrinks tiny flaws below 1 patch."),
        (C_OURS,   ky + 0.26, "Case 3 (Part 3 Gain): Aligned query RGB snaps halo onto GT edge."),
        ("#7C3AED", ky + 0.11, "Cases 4–5 (Shared Limit): Glints (FP) & faint chips (FN) fool both."),
    ]
    for dot_col, ty, txt in takeaways:
        ax_bg.plot([kx + 0.12], [ty], marker="o", markersize=3.5, color=dot_col, zorder=5)
        ax_bg.text(kx + 0.21, ty, txt, fontsize=5.55, color="#1E293B", va="center", ha="left", zorder=4)

    out = FIG_DIR / "fig4_qualitative_failures.pdf"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    # Replaced by high-res LoupeAD_PCB2_original_style.pdf — do not overwrite
    # build_fig1_teaser()
    build_fig2_spectral()
    # Replaced by high-res LoupeAD_VisA_feature_stacks.pdf — do not overwrite
    # build_fig3_loupead_method()
    # Replaced by high-res LoupeAD_VisA_failure_analysis.pdf — do not overwrite
    # build_fig4_qualitative_failures()
