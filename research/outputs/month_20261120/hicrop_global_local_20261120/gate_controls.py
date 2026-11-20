"""Run the unmodified GATE training recipe on the remaining matched normal-reference draws."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from score import BASE, HERE, core, manifest

import torch


SOURCE=BASE/"strong_baselines_20261118"
DATA=BASE/"hiad_course_20261117/data"
OLD=SOURCE/"gate_course/production"
OUT=HERE/"gate/weights"
TRAIN=SOURCE/"gate_train_only.py"
WEIGHT=SOURCE/"dinov3_vitb16_hf_reverse_candidate.pth"


def validate(path,c,k,s,refs):
    state=torch.load(path,map_location="cpu",weights_only=True)
    a=state["args"]
    assert (a["dataset"],a["object_name"],a["shots"],a["seed"],a["epochs"])==("visa",c,k,s,2000)
    assert sorted(state["train_paths"])==sorted(str(DATA/n) for n in refs)
    assert a["model_name"]=="dinov3_vitb16" and Path(a["backbone_ckpt"])==WEIGHT
    assert (a["resolution"],a["backbone_last_n_layers"],a["backbone_layer_agg"],a["topk_ratio"],a["image_score_pool"])==(512,8,"avg",.01,"topk_mean")
    assert not a["test_time_masking"]
    return state


def location(c,k,s):
    name=f"{c}_k{k}_s{s}.train.pt"
    return OLD/name if (OLD/name).is_file() else OUT/name


def run(categories):
    OUT.mkdir(parents=True,exist_ok=True)
    logs=HERE/"gate/logs"
    logs.mkdir(exist_ok=True)
    spec,digest=manifest("visa")
    env=dict(os.environ)
    env["PYTHONPATH"]=str(SOURCE/"source/GATE-AD/src")+os.pathsep+env.get("PYTHONPATH","")
    assert core.sha(WEIGHT)=="c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998"
    for k in (1,4,2,8):
        for s in (1,2):
            for c in categories:
                path=location(c,k,s)
                refs=spec[c]["seeds"][str(s)][str(k)]["references"]
                split=SOURCE/"normal_reference_views"/f"visa_k{k}_s{s}"/"gate_train_and_unlabelled_queries.csv"
                if not path.exists():
                    runname=f"{c}_k{k}_s{s}"
                    print("GATE_TRAIN",runname,flush=True)
                    scratch=OUT/"in_progress"
                    scratch.mkdir(exist_ok=True)
                    args=[sys.executable,"-u",str(TRAIN),"--dataset","visa","--object_name",c,"--data_root",str(DATA),
                          "--visa_split_csv",str(split),"--model_name","dinov3_vitb16","--device","cuda:0",
                          "--backbone_ckpt",str(WEIGHT),"--shots",str(k),"--seed",str(s),"--epochs","2000",
                          "--out_dir",str(scratch),"--run_name",runname]
                    with (logs/(runname+".log")).open("w") as f:
                        subprocess.run(args,cwd=BASE/"hiad_course_20261117",env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
                    candidate=scratch/path.name
                    validate(candidate,c,k,s,refs)
                    os.replace(candidate,path)
                state=validate(path,c,k,s,refs)
                core.save(OUT/f"{c}_k{k}_s{s}.json",dict(sha=core.sha(path),references=refs,k=k,seed=s,category=c,
                          manifest=digest,training_source=core.sha(TRAIN),seconds=state["train_seconds"],source=str(path)))
                print("GATE_WEIGHT_VERIFIED",c,k,s,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("categories",nargs="+")
    run(p.parse_args().categories)
