"""Check shared evaluation artifacts and report mean within draw, then across draws."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "hicrop_dinov3_k1_20261119"
METRICS = ("image_auroc", "pixel_ap", "aupro_030", "pixel_auroc")

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

cells = {}
seals = []
for folder, label in ((OLD, "last"), (ROOT, "third_last")):
    results = read(folder/"results.json")
    seal = read(folder/"seal.json")
    assert results["seal_sha"] == sha(folder/"seal.json")
    assert results["evaluator_sha"] == sha(folder/"evaluate.py")
    assert results["bin_review_count"] == 0
    assert seal["identity"]["source"] == sha(folder/"produce.py")
    assert seal["identity"]["protocol"] == sha(folder/"protocol.md")
    seals.append(results["seal_sha"])
    if folder == OLD:
        metric_sha = results["metric_sha"]
        identity = seal["identity"]
    else:
        assert results["metric_sha"] == metric_sha
        assert all(v == identity[k] for k,v in seal["identity"].items() if k not in ("source","protocol"))
    for arm, suffix in (("v3_hicrop",""),("v3_whole","_whole")):
        cells[label+suffix] = {(r["class"],r["seed"]):r for r in results["records"] if r["arm"]==arm}

pair = read(ROOT/"pair_results.json")
assert seals == pair["seals"] and sha(ROOT/"evaluate_pair.py") == pair["evaluator"]
cells["equal_mean"] = {}
cells["separate_outputs"] = {}
for r in pair["cells"]:
    key = (r["category"],r["seed"])
    assert r["max_bin_delta"] < .001
    for arm, field in (("last","last_anchor_auc"), ("third_last","third_anchor_auc")):
        assert abs(cells[arm][key]["image_auroc"] - r[field]) < 1e-12
    cells["equal_mean"][key] = r
    cells["separate_outputs"][key] = dict(cells["last"][key],image_auroc=r["third_anchor_auc"])

classes = sorted({c for c,s in cells["last"]})
assert len(classes)==12
summary=[]
per_class=[]
for arm, data in cells.items():
    assert sorted(data)==[(c,s) for c in classes for s in range(3)]
    scores = {m:[100*mean(data[c,s][m] for c in classes) for s in range(3)] for m in METRICS}
    for i in range(3):
        summary.append(dict(arm=arm,draw=str(i),**{m:a[i] for m,a in scores.items()}))
    summary.append(dict(arm=arm,draw="mean",**{m:mean(a) for m,a in scores.items()}))
    summary.append(dict(arm=arm,draw="sd",**{m:stdev(a) for m,a in scores.items()}))
    for c in classes:
        per_class.append(dict(arm=arm,category=c,**{m:100*mean(data[c,s][m] for s in range(3)) for m in METRICS}))
for file, table in (("summary.csv",summary),("class_means.csv",per_class)):
    with (ROOT/file).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
for row in summary:
    if row["draw"] in ("mean","0"):
        print(row["arm"], row["draw"],*[round(row[m],2) for m in METRICS])
