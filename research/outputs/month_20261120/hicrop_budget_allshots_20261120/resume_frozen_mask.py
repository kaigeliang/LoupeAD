"""Recover unsealed VisA classes using the frozen source support for all score arms."""
import json
from pathlib import Path
import sys
import time

import numpy as np

import run_extension as run

HERE=Path(__file__).resolve().parent
orig_views=run.rgb_views
orig_save=run.core.save
source=run.source_ds("visa")
scope={"pcb3","pcb4"}
recovery={"revision":"original_mask_recovery", "wrapper":run.core.sha(Path(__file__)),
          "protocol_note":run.core.sha(HERE/"mask_recovery.md"),"source":str(source)}
observed={}


def views(rgb,name,net):
    w,c,fresh,wh=orig_views(rgb,name,net)
    cat=name.split("/")[0]
    assert cat in scope,(cat,name)
    p=source/cat/(run.legacy.key(name)+".npz")
    with np.load(p,allow_pickle=False) as o:
        assert o["image"].item()==name and tuple(o["wh"])==wh
        fixed=o["keep"]
    diff=np.argwhere(fresh!=fixed)
    state=observed.setdefault(cat,{"queries_seen":0,"different_queries":0,"different_elements":0})
    state["queries_seen"]+=1
    if len(diff):
        state["different_queries"]+=1
        state["different_elements"]+=len(diff)
        with (HERE/"mask_recovery.jsonl").open("a") as f:
            print(json.dumps({"category":cat,"image":name,"different_elements":len(diff),
                              "positions":diff.tolist(),"stamp_epoch":time.time(),
                              "original_grid_sha256":run.core.sha(p)}),file=f,flush=True)
        print("FROZEN_MASK_DELTA",cat,name,len(diff),flush=True)
    return w,c,fixed,wh


def save(p,o):
    if p.name=="complete.json" and p.parent.name in scope:
        assert observed[p.parent.name]["queries_seen"]==len(o["ids"])
        o["mask_recovery"]={**recovery,**observed[p.parent.name]}
    if p.name=="seal.json":
        o["mask_recovery"]=recovery
    orig_save(p,o)


if __name__=="__main__":
    assert sys.argv[1:3]==["visa","produce"]
    run.core.save=save
    run.rgb_views=views
    run.main()
