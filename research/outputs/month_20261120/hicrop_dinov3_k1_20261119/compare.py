"""Summarize VisA one-shot, using shared reference draws for every direct contrast."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
COURSE = BASE / "related_baselines_20261117/course_runtime"
METRICS = ("pixel_ap", "image_auroc", "pixel_auroc", "aupro_030")

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

result = read(HERE/"results.json")
seal = read(HERE/"seal.json")
assert sha(HERE/"seal.json") == result["seal_sha"]
assert sha(HERE/"produce.py") == seal["identity"]["source"]
assert sha(HERE/"protocol.md") == seal["identity"]["protocol"]
assert sha(HERE/"evaluate.py") == result["evaluator_sha"]
manifest = seal["identity"]["manifest"]
classes = sorted(seal["classes"])
assert len(classes) == 12
methods = {}

def collect(name, entries, seeds):
    records = {(r["class"],r["seed"]):r for r in entries}
    assert set(records) == {(c,s) for c in classes for s in seeds}
    methods[name] = records

for arm, name in (("v3_hicrop","HiCrop DINOv3"),("v3_whole","Whole DINOv3")):
    collect(name,[r for r in result["records"] if r["arm"] == arm],range(3))
old = read(COURSE/"hifusion_pixel_results.json")
assert old["manifest_sha256"] == manifest
images = {}
for c in classes:
    archive = read(BASE/"hicrop_full_bank_20261119"/f"visa_{c}.json")
    assert archive["inputs"]["manifest"] == manifest
    for r in archive["cells"]:
        if r["k"] == 1:
            images[c,r["seed"]] = r["image_auroc"]
collect("HiCrop DINOv2",[dict(r,**r["metrics"],image_auroc=images[r["class"],r["seed"]]) for r in old["cells"] if r["arm"]=="HiCrop" and r["k"]==1],range(3))
subspace = read(COURSE/"subspace_tai_results.json")
assert subspace["manifest_sha256"] == manifest
collect("SubspaceAD",[dict(r,**r["pixels"]) for r in subspace["cells"] if r["k"]==1],range(3))
for name,path in (("FoundAD","foundad/course_eval_seed0_k124_v1"),("GATE-AD","gatead")):
    base = read(BASE/"strong_baselines_20261118"/path/"results.json")
    assert base["seed"]==0 and base["manifest_sha256"]==manifest and base["pixel_evaluator_sha256"]==result["metric_sha"]
    collect(name,[dict(r,seed=0) for r in base["cells"] if r["k"]==1],[0])

rows = []
for name, records in methods.items():
    seeds=sorted({s for c,s in records})
    points = {m:[100*statistics.mean(records[c,s][m] for c in classes) for s in seeds] for m in METRICS}
    for i,s in enumerate(seeds):
        rows.append(dict(method=name,sample=f"seed {s}",**{m:v[i] for m,v in points.items()}))
    if len(seeds)==3:
        rows.append(dict(method=name,sample="mean",**{m:statistics.mean(v) for m,v in points.items()}))
        rows.append(dict(method=name,sample="sample SD",**{m:statistics.stdev(v) for m,v in points.items()}))
with (HERE/"comparison.csv").open("w") as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
for r in rows:
    if r["sample"] in ("mean","seed 0","sample SD"):
        print(r["method"],r["sample"],*[round(r[m],2) for m in METRICS])
for name in ("HiCrop DINOv2","Whole DINOv3"):
    delta={c:statistics.mean(100*(methods["HiCrop DINOv3"][c,s]["pixel_ap"]-methods[name][c,s]["pixel_ap"]) for s in range(3)) for c in classes}
    print(name,"wins",sum(v>0 for v in delta.values()),"macaroni2",round(delta["macaroni2"],2))
