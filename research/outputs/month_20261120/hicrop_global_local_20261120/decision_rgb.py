"""Compute VerdictAD's two image-level decisions from arbitrary references and query RGBs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from verdictad.decider import Decider,Q_FREE,Q_REF,_mosaic,_resize


ROOT=Path(__file__).resolve().parent
REV="22b75507981345858dd152fbd9a6f8c0c4068b0a"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def open_rgb(path):
    with Image.open(path) as im:return im.convert("RGB")


def decide(decider,refs,queries):
    if not refs or len(set(refs))!=len(refs):
        raise ValueError("Provide distinct normal references.")
    reference_rgb=[open_rgb(p) for p in refs]
    mosaics=[_mosaic(reference_rgb[i:i+4],896) for i in range(0,len(refs),4)]
    results=[]
    for path in queries:
        q=_resize(open_rgb(path),896)
        records=[("Inspect this industrial product photo.",[q],Q_FREE)]
        records += [("Inspect an industrial product against normal references.",[q,m],Q_REF) for m in mosaics]
        torch.cuda.synchronize()
        start=time.perf_counter()
        logits=decider._logits(records)
        torch.cuda.synchronize()
        results.append(dict(path=str(path),sha256=sha(path),z_free=logits[0],z_ref=float(np.mean(logits[1:])),
                        ref_groups=logits[1:],seconds=time.perf_counter()-start))
    return dict(references=[dict(path=str(p),sha256=sha(p)) for p in refs],queries=results,
                decision_model="Cloudflare/clef-flash",revision=REV,input_size=896)


def audit(model):
    examples=[]
    for ds,c,k,s in (("visa","candle",1,42),("mvtec","grid",4,43)):
        pub=ROOT/("public" if ds=="visa" else "public_mvtec")
        rgb=ROOT.parent/("hiad_course_20261117/data" if ds=="visa" else "hicrop_cross_encoder_20261119/mvtec/rgb")
        m=json.loads((pub/"manifest.json").read_bytes())["classes"][c]
        cell=next(v for v in m["cells"] if v["k"]==k and v["seed"]==s)
        names=[m["test"][0],m["test"][-1]]
        result=decide(model,[rgb/n for n in cell["references"]],[rgb/n for n in names])
        f=pub/"decisions"/f"{c}_k{k}_s{s}.npz"
        assert sha(f)==cell["decisions"]
        with np.load(f) as d:
            ids=d["ids"].tolist()
            for name,row in zip(names,result["queries"],strict=True):
                i=ids.index(name)
                assert row["sha256"]==m["sha256"][name]
                examples.append(dict(dataset=ds,category=c,k=k,seed=s,query=name,reference_release=cell["reference_release"],
                    rgb_free=row["z_free"],author_free=float(d["z_free"][i]),rgb_ref=row["z_ref"],author_ref=float(d["z_ref"][i]),
                    seconds=row["seconds"]))
    return dict(revision=REV,examples=examples,torch=torch.__version__,peak_allocated=torch.cuda.max_memory_allocated(),
                source=sha(__file__),model_source=sha(ROOT/"public/author/native/verdictad/decider.py"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--reference",type=Path,nargs="+")
    p.add_argument("--query",type=Path,nargs="+")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not a.audit and (not a.reference or not a.query):p.error("provide references and queries")
    snapshot=Path(snapshot_download("Cloudflare/clef-flash",local_files_only=True))
    assert snapshot.name==REV and json.loads((ROOT/"clef_runtime/verified.json").read_bytes())["revision"]==REV
    torch.set_num_threads(2)
    model=Decider(batch=2)
    result=audit(model) if a.audit else decide(model,[v.resolve(strict=True) for v in a.reference],[v.resolve(strict=True) for v in a.query])
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print("DECISION_RGB_FINISHED",a.output)
