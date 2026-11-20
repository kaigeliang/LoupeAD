"""Extract *only* reference-free logits from two pinned public prediction releases."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
REVISION = "4c00ac858a914cd5bdf6c3afc6a1164d21b89437"
URL = "https://huggingface.co/datasets/sunsean/VerdictAD/resolve/"+REVISION+"/decisions/"


def release_id(ds,cat,n):
    path=Path(n)
    if ds=="mvtec":
        return n
    folders={"Normal":"good","Anomaly":"bad"}
    assert path.parts[:3]==(cat,"Data","Images") and path.parent.name in folders
    return f"{cat}/test/{folders[path.parent.name]}/{path.name}"


def fetch(task):
    ds,cat,names=task
    records=[]
    digest={}
    for run in ("k1_s42","k4_s45"):
        url=URL+f"{ds}_{run}/{cat}.json"
        blob=subprocess.check_output(["curl","-fsSL","--retry","3","--max-time","65",url])
        digest[run]=hashlib.sha256(blob).hexdigest()
        rows=json.loads(blob)
        ids={r["img_path"]:float(r["z_free"]) for r in rows}
        assert len(rows)==len(ids)==len(names)
        records.append(ids)
    mapping=[release_id(ds,cat,n) for n in names]
    assert len(set(mapping))==len(names) and set(mapping)==set(records[0])==set(records[1]), (ds,cat)
    return [dict(dataset=ds,category=cat,image=n,logit=records[0][rid],audit_logit=records[1][rid])
            for n,rid in zip(names,mapping,strict=True)],digest


if __name__=="__main__":
    sources={"visa":ROOT.parent/"related_baselines_20261117/course_manifest.json",
             "mvtec":ROOT.parent/"hicrop_cross_encoder_20261119/manifest.json"}
    tasks=[(ds,cat,v["test"]) for ds,m in sources.items() for cat,v in json.loads(m.read_bytes())["classes"].items()]
    folder=ROOT/"semantic"
    folder.mkdir(exist_ok=True)
    out=[]
    digest={}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (ds,cat,_),(rows,checks) in zip(tasks,pool.map(fetch,tasks),strict=True):
            out.extend(rows)
            digest[f"{ds}/{cat}"]=checks
    with (folder/"reference_free.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,out[0].keys())
        w.writeheader()
        w.writerows(out)
    checksum=hashlib.sha256((folder/"reference_free.csv").read_bytes()).hexdigest()
    (folder/"source.json").write_text(json.dumps(dict(revision=REVISION,files=digest,images=len(out),output_sha=checksum,
             max_cross_release_logit_difference=max(abs(r["logit"]-r["audit_logit"]) for r in out)),indent=2)+"\n")
