"""Compute all image judgments for the three nested 4/8-shot normal sets from RGB."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from decision_rgb import REV, open_rgb, sha
from verdictad.decider import Decider, Q_FREE, Q_REF, _mosaic, _resize


ROOT=Path(__file__).resolve().parent


def save(path,value):
    temp=path.with_suffix(".partial")
    temp.write_text(json.dumps(value,allow_nan=False)+"\n")
    os.replace(temp,path)


def main(categories,batch):
    torch.set_num_threads(2)
    path=ROOT/"extension/manifest.json"
    spec=json.loads(path.read_bytes())["classes"]
    snap=Path(snapshot_download("Cloudflare/clef-flash",local_files_only=True))
    assert snap.name==REV and json.loads((ROOT/"clef_runtime/verified.json").read_bytes())["revision"]==REV
    rgb=ROOT.parent/"hiad_course_20261117/data"
    model=Decider(batch=batch)
    for category in categories:
        mass=spec[category]
        cells=mass["cells"]
        ordered=[next(c["references"] for c in cells if (c["k"],c["seed"])==(8,s)) for s in (42,43,44)]
        groups=[part for g in ordered for part in (g[:4],g[4:])]
        assert len(groups)==6 and all(len(set(g))==4 for g in groups)
        dest=ROOT/"extension/decisions"/category
        dest.mkdir(parents=True,exist_ok=True)
        ident=dict(manifest=sha(path),model=REV,source=sha(__file__),batch=batch,groups=groups,
                   author=sha(ROOT/"public/author/native/verdictad/decider.py"))
        if (dest/"complete.json").is_file():
            rec=json.loads((dest/"complete.json").read_bytes())
            assert rec["identity"]==ident and rec["logits"]==sha(dest/"logits.npz")
            continue
        assert all(sha(rgb/n)==mass["sha256"][n] for g in groups for n in g)
        mosaics=[_mosaic([open_rgb(rgb/n) for n in g],896) for g in groups]
        records=[]
        for i,n in enumerate(mass["test"]):
            fp=dest/(hashlib.sha256(n.encode()).hexdigest()[:20]+".json")
            if fp.is_file():
                row=json.loads(fp.read_bytes())
                assert row["path"]==n and row["rgb"]==mass["sha256"][n] and row["identity"]==ident
            else:
                assert sha(rgb/n)==mass["sha256"][n]
                q=_resize(open_rgb(rgb/n),896)
                prompts=[("Inspect this industrial product photo.",[q],Q_FREE)]
                prompts.extend(("Inspect an industrial product against normal references.",[q,m],Q_REF) for m in mosaics)
                torch.cuda.synchronize()
                t=time.monotonic()
                logits=model._logits(prompts)
                torch.cuda.synchronize()
                assert len(logits)==7 and np.isfinite(logits).all()
                row=dict(path=n,rgb=mass["sha256"][n],identity=ident,logits=logits,seconds=time.monotonic()-t)
                save(fp,row)
            records.append(row)
            if (i+1)%25==0 or i in (0,1):
                print("RAW_DECISIONS",category,i+1,len(mass["test"]),round(np.median([x["seconds"] for x in records]),2),flush=True)
        tmp=dest/"logits.partial.npz"
        np.savez(tmp,ids=mass["test"],logits=[x["logits"] for x in records],seconds=[x["seconds"] for x in records])
        os.replace(tmp,dest/"logits.npz")
        save(dest/"complete.json",dict(identity=ident,logits=sha(dest/"logits.npz"),queries=len(records),
                                      peak_allocated=torch.cuda.max_memory_allocated()))
        print("EXTENSION_DECISIONS_SEALED",category,len(records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--categories",nargs="+",required=True)
    p.add_argument("--batch",type=int,default=2)
    a=p.parse_args()
    main(a.categories,a.batch)
