"""Check shared evaluation artifacts and report mean within draw, then across draws."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "hifusion_backbone_k4_20261119"
METRICS = ("image_auroc", "pixel_ap", "aupro_030", "pixel_auroc")
def read(path):
    return json.loads(path.read_text())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

historical = read(OLD/"main_results.json")
crop = read(ROOT.parent/"hicrop_encoder_k4_20261119/v3_cells.json")
previous_sha = historical["seal_sha"]
assert crop["source_seal_sha256"] == previous_sha == sha(ROOT/"prior_seal.json")
cells = {"last":{(r["category"],r["seed"]):r for r in crop["cells"]},
         "last_whole":{(r["class"],r["seed"]):r for r in historical["fresh_records"] if r["arm"]=="v3_whole"}}
results = read(ROOT/"results.json")
seal = read(ROOT/"seal.json")
assert results["seal_sha"] == sha(ROOT/"seal.json")
assert results["metric_sha"] == historical["metric_code"]
assert results["evaluator_sha"] == sha(ROOT/"evaluate.py")
assert results["bin_review_count"] == 0
assert seal["identity"]["source"] == sha(ROOT/"produce.py") and seal["identity"]["protocol"] == sha(ROOT/"protocol.md")
assert all(v == read(ROOT/"prior_seal.json")["identity"][k] for k,v in seal["identity"].items() if k not in ("source","protocol"))
for arm, label in (("v3_hicrop","third_last"),("v3_whole","third_last_whole")):
    cells[label] = {(r["class"],r["seed"]):r for r in results["records"] if r["arm"]==arm}

pair = read(ROOT/"pair_results.json")
assert [previous_sha, results["seal_sha"]] == pair["seals"] and sha(ROOT/"evaluate_pair.py") == pair["evaluator"]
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
