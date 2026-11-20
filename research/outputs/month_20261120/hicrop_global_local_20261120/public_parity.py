"""Check the additional GPU host against the archived native whole-image RGB inference."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from score import core


def export(dest):
    from score import BASE, manifest, open_global
    dest.mkdir(parents=True,exist_ok=True)
    hist=manifest("visa")[0]["candle"]
    split=hist["seeds"]["0"]["1"]
    names=split["calibration"]+hist["test"]
    refs=split["references"]
    paths=open_global("visa","candle",1,0,names,refs)
    sel=(0,19,20,48,len(names)-1)
    ids=[names[i] for i in sel]
    root=BASE/"hiad_course_20261117/data"
    meta=dict(test=ids,cells=[dict(k=1,seed=0,augmentation_seed=0,references=refs)],
              sha256={n:core.sha(root/n) for n in ids+refs})
    core.save(dest/"audit.json",dict(classes={"candle":meta}))
    scores=[];maps=[]
    for i in sel:
        with np.load(paths[i]) as z:
            scores.append(float(z["score"]));maps.append(z["anomaly_map"])
    np.savez(dest/"expected.npz",ids=ids,scores=scores,maps=maps)


def check(dest):
    from global_transfer import post_process_map
    expected=dest/"expected.npz"
    f=dest/"run/whole/candle.npz"
    rec=core.read(f.with_suffix(".json"))
    assert core.sha(f)==rec["scores"]
    with np.load(expected) as ref,np.load(f) as got:
        assert ref["ids"].tolist()==got["ids"].tolist()
        scores=got["image_score"][:,0]
        maps=np.stack([cv2.resize(post_process_map(a,672),(448,448),interpolation=cv2.INTER_LINEAR)
                       for a in got["field"][:,0]])
        rel=np.linalg.norm((maps-ref["maps"]).reshape(len(maps),-1),axis=1)/np.linalg.norm(ref["maps"].reshape(len(maps),-1),axis=1)
        errs=np.abs(scores-ref["scores"])/ref["scores"]
    passed=bool(rel.max()<.001 and errs.max()<.0005)
    core.save(dest/"verified.json",dict(passed=passed,max_relative_rms=float(rel.max()),max_relative_score=float(errs.max()),
                                       expected=core.sha(expected),actual=core.sha(f),source=core.sha(__file__)))
    assert passed,(rel,errs)
    print("HOST_PARITY_PASS",float(rel.max()),float(errs.max()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("export","check"))
    p.add_argument("directory",type=Path)
    a=p.parse_args()
    (export if a.mode=="export" else check)(a.directory)
