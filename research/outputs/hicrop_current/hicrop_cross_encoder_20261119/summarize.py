"""Per-backbone matched comparisons on the frozen reference draws."""
from pathlib import Path
import csv
import hashlib
import json
from statistics import mean, stdev

HERE=Path(__file__).resolve().parent
METRICS=("pixel_ap","image_auroc","aupro_030","pixel_auroc")
def read(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
records=[]
for ds in ("visa","mvtec"):
    for enc in ("v2","v3","wrn","wrn_common"):
        if ds=="visa" and enc=="v3":
            names={"last":"original","third_last":"earlier","equal_mean":"equal_mean"}
            for k in (1,4):
                folder=HERE.parent/f"hicrop_v3_layer_control_k{k}_20261119"
                previous=(HERE.parent/"hicrop_dinov3_k1_20261119/results.json") if k==1 else (HERE.parent/"hicrop_encoder_k4_20261119/v3_cells.json")
                if k==1: original=[r for r in read(previous)["records"] if r["arm"]=="v3_hicrop"]
                else: original=read(previous)["cells"]
                third=[r for r in read(folder/"results.json")["records"] if r["arm"]=="v3_hicrop"]
                pair=read(folder/"pair_results.json")["cells"]
                for arm,batch in (("original",original),("earlier",third),("equal_mean",pair)):
                    for r in batch:
                        records.append(dict(dataset=ds,encoder=enc,k=k,seed=r["seed"],category=r.get("class",r.get("category")),arm=arm,**{m:r[m] for m in METRICS}))
            continue
        code = HERE/"common_retrieval" if enc=="wrn_common" else HERE
        path=code/ds/("wrn" if enc=="wrn_common" else enc)
        result=read(path/"results.json");seal=read(path/"seal.json")
        assert result["seal_sha"]==sha(path/"seal.json") and result["evaluator_sha"]==sha(code/"evaluate.py")
        assert seal["identity"]["source"]==sha(code/"run.py") and seal["identity"]["protocol"]==sha(code/"protocol.md")
        for r in result["records"]:
            records.append(dict(dataset=ds,encoder=enc,**r))
def write(file,rows):
    with (HERE/file).open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
summaries=[];per_seed=[];deltas=[]
archives=read(HERE.parent/"hicrop_full_bank_20261119/summary.json")
anchors=[]
for ds in ("visa","mvtec"):
    num=12 if ds=="visa" else 15
    for enc in ("v2","v3","wrn","wrn_common"):
        for shot in (1,4):
            base={}
            for arm in ("original","earlier","equal_mean"):
                subset=[r for r in records if (r["dataset"],r["encoder"],r["k"],r["arm"])==(ds,enc,shot,arm)]
                cells={(r["category"],r["seed"]):r for r in subset}
                assert len(cells)==len(subset)==num*3
                classes=sorted({key[0] for key in cells})
                assert len(classes)==num
                idcols=dict(dataset=ds,encoder=enc,k=shot,arm=arm)
                vals={m:[100*mean(cells[c,s][m] for c in classes) for s in range(3)] for m in METRICS}
                for s in range(3):
                    per_seed.append(dict(**idcols,seed=s,**{m:v[s] for m,v in vals.items()}))
                summaries.append(dict(**idcols,**{m:mean(v) for m,v in vals.items()},**{m+"_sd":stdev(v) for m,v in vals.items()}))
                if arm=="original":
                    base=cells
                    if enc=="v2":
                        for m in METRICS:
                            if m in archives[ds][str(shot)]:
                                anchors.append(dict(dataset=ds,k=shot,metric=m,max_seed_delta_pp=max(abs(a-b) for a,b in zip(vals[m],archives[ds][str(shot)][m]["seeds"]))))
                else:
                    for m in METRICS:
                        diff=[100*mean(cells[c,s][m]-base[c,s][m] for s in range(3)) for c in classes]
                        deltas.append(dict(**idcols,metric=m,delta=mean(diff),classes_up=sum(d>0 for d in diff),classes=num))
write("summary.csv",summaries);write("per_draw.csv",per_seed);write("changes.csv",deltas);write("anchor_check.csv",anchors)
print("Histogram max dual-bin metric difference (pp)",100*max(r.get("bin_delta",0) for r in records))
print("Maximum archived DINOv2 anchor difference (pp)",max(r["max_seed_delta_pp"] for r in anchors))
for r in deltas:
    if r["arm"]=="equal_mean" and r["metric"]=="pixel_ap": print(r)
