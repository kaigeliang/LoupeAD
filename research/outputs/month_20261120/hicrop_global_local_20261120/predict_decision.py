"""Run the RGB-only HiCrop detector with a reference-conditioned VerdictAD image head."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


ROOT=Path(__file__).resolve().parent
FUSE_SHA="c03355c73ebe4aa29c6ab0c36a41125a1b6018002a6fb579b5f71dcb6f36951b"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def merge(visual,decision,out):
    v=json.loads((visual/"predictions.json").read_bytes())
    d=json.loads(decision.read_bytes())
    assert [(r["path"],r["sha256"]) for r in d["references"]]==[(r["path"],r["sha256"]) for r in v["references"]]
    fn=ROOT/"public/author/fuse.py"
    assert sha(fn)==FUSE_SHA
    spec=importlib.util.spec_from_file_location("verdict_fuse",fn)
    fuse=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fuse)
    rows=[]
    for vis,judge in zip(v["queries"],d["queries"],strict=True):
        assert (vis["input"],vis["input_sha256"])==(judge["path"],judge["sha256"])
        assert sha(visual/vis["prediction"])==vis["sha256"]
        with np.load(visual/vis["prediction"]) as z:
            score=float(z["image_score"])
            assert score==vis["score"]
            combined=float(fuse.gate_score(score,(judge["z_free"]+judge["z_ref"])*.5,.5))
            path=out/vis["prediction"]
            np.savez_compressed(path,heatmap=z["heatmap"],image_score=combined,visual_score=score,
                        crop_score=z["crop_score"],whole_score=z["whole_score"],
                        z_free=judge["z_free"],z_ref=judge["z_ref"])
        rows.append(dict(input=vis["input"],input_sha256=vis["input_sha256"],prediction=path.name,
                  sha256=sha(path),score=combined,visual_score=score,model_logits=[judge["z_free"],judge["z_ref"]]))
    result=dict(references=v["references"],category=v["category"],seed=v["seed"],queries=rows,
                heatmap=v["heatmap"],reference_reliability=v["reference_reliability"],
                visual_readout=v["image_readout"],decision_model=d["decision_model"],decision_revision=d["revision"],
                decision_readout=FUSE_SHA,decision_input=d["input_size"],reference_group_sizes=[min(4,len(v["references"])-i)
                                                                      for i in range(0,len(v["references"]),4)])
    (out/"predictions.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu",required=True)
    p.add_argument("--reference",nargs="+",type=Path,required=True)
    p.add_argument("--query",nargs="+",type=Path,required=True)
    p.add_argument("--category",default="")
    p.add_argument("--seed",type=int,choices=(0,1,2),default=0)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    out=a.output.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    args=["--reference",*[str(p.resolve(strict=True)) for p in a.reference],"--query",*[str(p.resolve(strict=True)) for p in a.query]]
    with tempfile.TemporaryDirectory(prefix=".hicrop-decision-",dir=out.parent) as temp:
        temp=Path(temp)
        vis=temp/"visual";decision=temp/"decision.json";combined=temp/"result"
        combined.mkdir()
        subprocess.run(["bash",str(ROOT/"worker.sh"),a.gpu,"predict.py",*args,"--category",a.category,
                        "--seed",str(a.seed),"--localization","normal-fallback","--output",str(vis)],cwd=ROOT,check=True)
        subprocess.run(["bash",str(ROOT/"clef_worker.sh"),a.gpu,"decision_rgb.py",*args,"--output",str(decision)],cwd=ROOT,check=True)
        merge(vis,decision,combined)
        os.replace(combined,out)
