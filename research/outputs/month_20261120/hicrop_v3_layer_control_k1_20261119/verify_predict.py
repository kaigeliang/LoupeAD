"""Check direct RGB predictions against archived one-shot layer replays."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from produce import ROOT, legacy, DATA, core

old = ROOT.parent/"hicrop_dinov3_k1_20261119"
cat = "macaroni2"
examples = core.read(old/"examples.json")["ids"]
spec = core.read(legacy.MF)["classes"][cat]["seeds"]["0"]["1"]
report={}
for mode,bases in (("third-last",[ROOT]),("equal-mean",[old,ROOT])):
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest=Path(tmp)/"predictions"
        command=[sys.executable,str(ROOT/"predict.py"),"--mode",mode,"--reference",*[str(DATA/p) for p in spec["references"]],
                 "--query",*[str(DATA/p) for p in examples],"--output",str(dest)]
        subprocess.run(command,check=True,env={**os.environ,"CUBLAS_WORKSPACE_CONFIG":":4096:8"})
        scores=core.read(dest/"predictions.json")["results"]
        errors=[]
        for name,record in zip(examples,scores,strict=True):
            assert record["query"] == str((DATA/name).resolve())
            native=[]
            for base in bases:
                folder=base/"main"/cat
                archive=folder/(legacy.key(name)+".npz")
                assert core.sha(archive)==core.read(folder/"complete.json")["hashes"][name]
                with np.load(archive) as z:
                    native.append(core.stitch(z["crop"][0],tuple(z["wh"]),z["keep"]))
            anchor=np.mean(native,axis=0)
            test=np.load(dest/record["map"])
            assert test.shape==anchor.shape==(448,448)
            errors.append(float(np.abs(test-anchor).max()))
            assert abs(record["image_score"]-core.top(anchor)) < 2e-5
        assert max(errors)<2e-5
        report[mode]=dict(n=len(errors),max_abs_heatmap_error=max(errors))
core.save(ROOT/"predict_parity.json",dict(source_sha=core.sha(ROOT/"predict.py"),examples=examples,checks=report))
print(report)
