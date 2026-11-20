"""Compare crop-minus-840 changes within categories across normality scorers."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from summarize_transfer import ROOT, KEYS, read, write


def paired_cells(path):
    index={(r["category"],r["geometry"],r["seed"]):r for r in read(path)["cells"]}
    cats=sorted({k[0] for k in index})
    cells={}
    for c in cats:
        pairs=[(index[c,"crop",s],index[c,"w840",s]) for s in range(3)]
        for metric in KEYS:
            w=1
            if metric=="tiny_coverage":
                w=pairs[0][0]["tiny_count"]
                delta=np.mean([a["tiny_sum"]-b["tiny_sum"] for a,b in pairs])
            else:
                delta=np.mean([a[metric]-b[metric] for a,b in pairs])
            cells[c,metric]=(100*delta,w)
    return cells


def visa_nn():
    cells={}
    with (ROOT/"per_category.csv").open() as f:
        for r in csv.DictReader(f):
            if r["side"]=="840":
                cells[r["category"],r["metric"]]=(float(r["difference"]),1)
    area=ROOT.parent/"hifusion_union_area_20261119/results/area_paired_classes.csv"
    with area.open() as f:
        for r in csv.DictReader(f):
            if (r["dataset"],r["k"],float(r["fpr"]),r["area_bin"],r["arm_a"],r["arm_b"])==(
                "visa","4",.01,"tiny_le_0.1pct","Whole840","HiCrop"):
                n=int(r["components"])
                cells[r["class"],"tiny_coverage"]=(-100*n*float(r["coverage_delta_seedmean"]) if n else 0,n)
    return cells


def main():
    rows=[]
    for ds in ("visa","mvtec"):
        pca=paired_cells(ROOT/"scores"/ds/"pca/evaluation.json")
        nn=visa_nn() if ds=="visa" else paired_cells(ROOT/"scores"/ds/"nn/evaluation.json")
        assert nn.keys()==pca.keys()
        cats=sorted({c for c,_ in nn})
        samples=np.random.default_rng(20261120).integers(0,len(cats),(10000,len(cats)))
        for m in KEYS:
            weights=np.array([nn[c,m][1] for c in cats])
            assert np.array_equal(weights,[pca[c,m][1] for c in cats])
            d=np.array([pca[c,m][0]-nn[c,m][0] for c in cats])
            den=weights[samples].sum(axis=1)
            lo,hi=np.percentile(d[samples].sum(axis=1)[den>0]/den[den>0],[2.5,97.5])
            rows.append(dict(dataset=ds,metric=m,pca_minus_nn_view_effect=d.sum()/weights.sum(),lo=lo,hi=hi))
    write(ROOT/"scorer_interactions.csv",rows)


if __name__=="__main__":
    main()
