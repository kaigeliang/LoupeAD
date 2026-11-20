"""Run scoring and evaluation when all reference grids and whole-image fits are available."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from score import HERE, SEEDS, manifest


def waiting(ds, shots):
    classes,_=manifest(ds)
    missing=[]
    for c in classes:
        for k in shots:
            if (ds!="visa" or k not in (1,4)) and not (HERE/"grids"/ds/c/f"k{k}"/"complete.json").exists():
                missing.append(("local",c,k))
            if ds=="mvtec":
                missing.extend(("global",c,k,s) for s in SEEDS if not (HERE/"global"/ds/c/f"k{k}_s{s}"/"complete.json").exists())
    return missing


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=["visa","mvtec"])
    p.add_argument("--shots",type=int,nargs="+",required=True)
    p.add_argument("--workers",type=int,default=10)
    a=p.parse_args()
    count=None
    while missing:=waiting(a.dataset,a.shots):
        if len(missing)!=count:
            print("AWAITING_INPUTS",len(missing),missing[:2],flush=True)
            count=len(missing)
        time.sleep(30)
    for name in ("score.py","evaluate.py","shape_study.py","semantic_study.py"):
        cmd=[sys.executable,"-u",str(HERE/name),a.dataset,"--shots",*map(str,a.shots)]
        if name!="semantic_study.py":
            cmd.extend(["--workers",str(a.workers)])
        print("START",name,flush=True)
        subprocess.run(cmd,check=True,cwd=HERE)
    print("METRICS_COMPLETE",flush=True)
