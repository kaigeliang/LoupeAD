"""Collect per-draw published scores, keeping author evaluators separate from the shared 448 evaluator."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np

ROOT=Path(__file__).resolve().parent
METRICS=("image_auroc","image_ap","pixel_auroc","aupro_030")
REVISION="a0687b862a93512b53d1c547bfa01318a79201db"
REGULAR=re.compile(r"(?:SubspaceAD|detector)\s+([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)\n\s+\+ (?:decision layer|VerdictAD)\s+([\d.]+) / ([\d.]+) / ([\d.]+) / ([\d.]+)")


def parse(path,method,nclasses):
    text=path.read_text()
    if method!="anomalydino":
        values=np.array(REGULAR.search(text).groups(),float).reshape(2,4)
    else:
        im={float(e):(float(u),float(p)) for e,u,p in re.findall(r"exponent ([\d.]+): Image AUROC ([\d.]+)\s+Image AUPR ([\d.]+)",text)}
        out=[]
        for e,g in ((0.,"0"),(.5,"0.25")):
            lines=text.split(f"== pixel gamma {g}\n",1)[1].split("==")[0].split("done")[0].splitlines()
            cells=[list(map(float,t.split()[1:])) for t in lines if re.fullmatch(r"[a-z_0-9]+ [0-9.]+ [0-9.]+",t)]
            assert len(cells)==nclasses
            out.append([*im[e],*np.mean(cells,axis=0)])
        values=np.asarray(out)
    assert values.shape==(2,4) and ((values>=0)&(values<=100)).all()
    return values/100


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("repo",type=Path)
    a=p.parse_args()
    assert subprocess.check_output(["git","-C",str(a.repo),"rev-parse","HEAD"],text=True).strip()==REVISION
    rows=[];files={}
    for ds,nclasses in (("visa",12),("mvtec",15)):
        for k in (1,2,4):
            for s in ((42,43,45) if k==4 else (42,43,44)):
                for method in ("subspacead","dinov2l","anomalydino","patchcore"):
                    path=a.repo/"logs"/method/f"{ds}_k{k}_s{s}.log"
                    if not path.exists(): continue
                    files[str(path.relative_to(a.repo))]=hashlib.sha256(path.read_bytes()).hexdigest()
                    for flag,values in enumerate(parse(path,method,nclasses)):
                        rows.append(dict(dataset=ds,k=k,seed=s,method=method,verdict=flag,**dict(zip(METRICS,values,strict=True))))
    dest=ROOT/"public/author"
    with (dest/"per_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
    receipt=dict(repository="https://github.com/sgstq0811/VerdictAD-Jev-AD",revision=REVISION,source_files=files,
                 csv=hashlib.sha256((dest/"per_seed.csv").read_bytes()).hexdigest())
    (dest/"results_source.json").write_text(json.dumps(receipt,indent=2)+"\n")
