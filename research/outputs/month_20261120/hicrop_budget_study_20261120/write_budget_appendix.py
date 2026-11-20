"""Typeset sealed transfer and scorer-interaction estimates for the paper."""
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MANUSCRIPT=ROOT.parent/"hifusion_paper_current/manuscript"


def load(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def main():
    scores=load("transfer_summary.csv")
    effects=load("transfer_effects.csv")
    interactions=load("scorer_interactions.csv")
    assert len(scores)==9 and len(effects)==30 and len(interactions)==10
    dataset={"visa":"VisA","mvtec":"MVTec AD"}
    method={"nn":"Nearest neighbor","pca":"Subspace residual"}
    geom={"crop":"HiCrop windows","w840":"Whole-840","w448":"Whole-448"}
    lines=[r"\clearpage\section{Whole-image resolution under two normality scores}\label{app:budgettransfer}",
           r"Each of three draws uses the same four normal reference images across all input geometries. DINOv2-S/14 supplies unit-normalized last-block descriptors, with eight rotations per reference. Nearest-neighbor distance is one minus maximum cosine similarity. The subspace score is the Euclidean reconstruction residual of a centered PCA fit to the same bank, retaining 99\% of its variance. This controlled residual shares HiCrop's encoder, views, support mask and readout. The native SubspaceAD benchmark uses the separate configuration described in Appendix~\ref{app:bench}.",
           r"Time includes decoding, the query foreground pass, feature extraction, scoring and map production for one image with a resident bank. Each geometry uses twenty normal calibration images per category on a shared RTX A6000 after two warmups. The table gives median latency over these images. Tiny coverage weights connected defects of at most 200 pixels equally at 1\% pixel FPR within category.",
           r"\begin{table}[ht]\centering\small\setlength{\tabcolsep}{3pt}\caption{Four-shot runs with fixed encoder and reference draws (\%).}\begin{tabular}{lllrrrrrr}\toprule",
           r"Dataset & Score & Input & Image AUROC & Pixel AUROC & Pixel AP & AUPRO & Tiny & ms\\\midrule"]
    for row in scores:
        nums=[float(row[m]) for m in ("image_auroc","pixel_auroc","pixel_ap","aupro_030","tiny_coverage","median_ms")]
        lines.append(" & ".join([dataset[row["dataset"]],method[row["scorer"]],geom[row["geometry"]]]+[f"{v:.2f}" for v in nums[:-1]]+[f"{nums[-1]:.1f}"])+r"\\")
    lines += [r"\bottomrule\end{tabular}\end{table}",
              r"\begin{table}[ht]\centering\small\setlength{\tabcolsep}{3pt}\caption{Windows minus Whole-840, percentage points with paired 95\% category-bootstrap intervals.}\begin{tabular}{llrrrr}\toprule",
              r"Dataset & Score & Image AUROC & Pixel AP & AUPRO & Tiny coverage\\\midrule"]
    area_path=ROOT.parent/"hifusion_union_area_20261119/results/area_paired.csv"
    with area_path.open() as f:
        area,=[r for r in csv.DictReader(f) if
               (r["dataset"],r["k"],r["fpr"],r["area_bin"],r["arm_a"],r["arm_b"])
               ==("visa","4","0.01","tiny_le_0.1pct","Whole840","HiCrop")]
    historic={r["metric"]:dict(delta=r["difference"],lo=r["lo"],hi=r["hi"])
              for r in load("paired_visa.csv") if r["side"]=="840"}
    historic["tiny_coverage"]=dict(delta=-100*float(area["coverage_delta"]),
                                   lo=-100*float(area["ci95_high"]),hi=-100*float(area["ci95_low"]))
    for ds,rule in (("visa","nn"),("visa","pca"),("mvtec","nn"),("mvtec","pca")):
        metrics=["image_auroc","pixel_ap","aupro_030","tiny_coverage"]
        entries=historic if (ds,rule)==("visa","nn") else {
            r["metric"]:r for r in effects if (r["dataset"],r["scorer"],r["whole"])==(ds,rule,"w840")}
        vals=[format_effect(entries[m],"delta") for m in metrics]
        lines.append(" & ".join([dataset[ds],method[rule],*vals])+r"\\")
    lines += [r"\bottomrule\end{tabular}\end{table}",
              r"We average paired differences over the three reference draws within each category, then resample categories 10,000 times. Tiny-defect intervals use the number of qualifying components in each resampled category. The draws share the same test images. The 840-pixel control was selected previously on VisA and held fixed here, so latency can vary across datasets and scoring rules."]
    lines += [r"\paragraph{Does the scoring rule change the window effect?}"]
    for ds in ("visa","mvtec"):
        entries={r["metric"]:r for r in interactions if r["dataset"]==ds}
        ia=format_effect(entries["image_auroc"],"pca_minus_nn_view_effect")
        pa=format_effect(entries["pixel_ap"],"pca_minus_nn_view_effect")
        lines.append(f"On {dataset[ds]}, changing from nearest-neighbor distance to the subspace residual shifts the window-minus-840 effect by {ia} points in image AUROC and {pa} in pixel AP.")
    stats=next(i for i,line in enumerate(lines) if line.startswith("We average paired"))
    lines.insert(3,lines.pop(stats)+r"\par")
    (MANUSCRIPT/"appendix_budget_transfer.tex").write_text("\n\n".join(lines[:3])+"\n"+"\n".join(lines[3:])+"\n")


def format_effect(row,value):
    return f"${float(row[value]):+.2f}\\;[{float(row['lo']):+.2f},{float(row['hi']):+.2f}]$"


if __name__=="__main__":
    main()
