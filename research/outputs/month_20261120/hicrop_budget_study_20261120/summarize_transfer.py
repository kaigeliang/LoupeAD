"""Combine sealed results with paired uncertainty and batch-one timings."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
KEYS=("image_auroc","pixel_ap","pixel_auroc","aupro_030","tiny_coverage")


def read(p):
    return json.loads(p.read_text())


def write(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def main():
    arms, effects=[],[]
    for ds,rule in (("mvtec","nn"),("mvtec","pca"),("visa","pca")):
        root=ROOT/"scores"/ds/rule
        if not (root/"evaluation.json").exists():
            continue
        result=read(root/"evaluation.json")
        seal=read(root/"seal.json")
        assert result["anchor_pass"] and result["seal"]==hashlib.sha256((root/"seal.json").read_bytes()).hexdigest()
        classes=sorted(seal["classes"])
        cells=result["cells"]
        assert len(cells)==3*3*len(classes)
        lookup={(r["category"],r["geometry"],r["seed"]): r for r in cells}
        assert len(lookup)==len(cells)
        indices=np.random.default_rng(20261120).integers(0,len(classes),(10000,len(classes)))
        for g in ("w448","w840","crop"):
            times=[]
            for c in classes:
                idx=root/c/"complete.json"
                assert hashlib.sha256(idx.read_bytes()).hexdigest()==seal["classes"][c]
                t=read(idx)["query_seconds"][g]
                assert len(t)==20
                times.extend(t)
            arms.append(dict(dataset=ds,scorer=rule,geometry=g,median_ms=1000*np.median(times),
                            p95_ms=1000*np.percentile(times,95),**result["summary"][g]))
            if g=="crop":
                continue
            for metric in KEYS:
                totals=[]; weights=[]
                for c in classes:
                    pairs=[(lookup[c,"crop",s],lookup[c,g,s]) for s in range(3)]
                    if metric=="tiny_coverage":
                        w=pairs[0][0]["tiny_count"]
                        assert all(a["tiny_count"]==b["tiny_count"]==w for a,b in pairs)
                        total=np.mean([a["tiny_sum"]-b["tiny_sum"] for a,b in pairs])
                    else:
                        w=1;total=np.mean([a[metric]-b[metric] for a,b in pairs])
                    totals.append(100*total);weights.append(w)
                totals,weights=np.array(totals),np.array(weights)
                estimate=totals.sum()/weights.sum()
                den=weights[indices].sum(1)
                lo,hi=np.percentile(totals[indices].sum(1)[den>0]/den[den>0],[2.5,97.5])
                assert np.isclose(estimate,result["summary"]["crop"][metric]-result["summary"][g][metric])
                effects.append(dict(dataset=ds,scorer=rule,whole=g,metric=metric,delta=estimate,lo=lo,hi=hi,
                                    classes_up=int((totals>0).sum()),classes_with_observations=int((weights>0).sum())))
    if arms:
        write(ROOT/"transfer_summary.csv",arms)
        write(ROOT/"transfer_effects.csv",effects)


if __name__=="__main__":
    main()
