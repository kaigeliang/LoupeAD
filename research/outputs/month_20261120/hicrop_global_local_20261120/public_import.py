"""Map a pinned author's normal-reference lists and inference fields onto original VisA RGB IDs."""
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np

from import_semantics import REVISION, release_id

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"public"
BASE = f"https://huggingface.co/datasets/sunsean/VerdictAD/resolve/{REVISION}"


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def get(name):
    path = OUT/"download"/name
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(6):
            try:
                with urlopen(BASE+"/"+name,timeout=25) as r:
                    raw=r.read()
                json.loads(raw)
                tmp=path.with_suffix(".partial")
                tmp.write_bytes(raw)
                os.replace(tmp,path)
                break
            except OSError:
                if attempt==5: raise
                time.sleep(1+attempt)
    return json.loads(path.read_bytes()),sha(path)


def main():
    home=ROOT.parent/"related_baselines_20261117"
    truth=home/"course_runtime/full_manifest.json"
    assert sha(truth)=="044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    rows=json.loads(truth.read_bytes())["samples"]
    inventory={r["image"]:(r["official_split"],r["image_audit"]["sha256"]) for r in rows}
    spec=json.loads((home/"course_manifest.json").read_bytes())["classes"]
    raw_prior={}
    with (ROOT/"semantic/reference_free.csv").open() as f:
        for r in csv.DictReader(f):
            if r["dataset"]=="visa": raw_prior[r["image"]]=float(r["logit"])
    OUT.mkdir(exist_ok=True)
    (OUT/"decisions").mkdir(exist_ok=True)
    jobs=[(c,k,s) for c in spec for k in (1,2,4) for s in ((42,43,45) if k==4 else (42,43,44))]
    def cell(job):
        cat,k,s=job
        ref_uri=f"refs/visa_k{k}_s{s}/refs_{cat}.json"
        names,h1=get(ref_uri)
        refs=[]
        for n in names:
            p=Path(n)
            assert p.parts[:3]==(cat,"train","good") and len(p.parts)==4
            mapped=f"{cat}/Data/Images/Normal/{p.name}"
            assert inventory[mapped][0]=="train" and mapped not in spec[cat]["test"]
            refs.append(mapped)
        assert len(refs)==len(set(refs))==k
        dec_uri=f"decisions/visa_k{k}_s{s}/{cat}.json"
        decisions,h2=get(dec_uri)
        lookup={row["img_path"]:row for row in decisions}
        ids=spec[cat]["test"]
        assert len(lookup)==len(decisions)==len(ids) and all(inventory[n][0]=="test" for n in ids)
        ordered=[lookup[release_id("visa",cat,n)] for n in ids]
        free,relative,boxes,scores=[np.array([r[key] for r in ordered],np.float64)
                                   for key in ("z_free","z_ref","boxes","logits")]
        assert np.array_equal(free,[raw_prior[n] for n in ids])
        assert boxes.shape==(len(ids),32,4) and scores.shape==(len(ids),32)
        assert np.isfinite(scores).all() and np.isfinite(relative).all() and np.isfinite(boxes).all()
        path=OUT/"decisions"/f"{cat}_k{k}_s{s}.npz"
        np.savez_compressed(path,ids=ids,z_free=free,z_ref=relative,boxes=boxes,logits=scores)
        return dict(k=k,seed=s,category=cat,references=refs,reference_release=h1,decision_release=h2,
                    decisions=sha(path))
    with ThreadPoolExecutor(max_workers=6) as pool:
        cells=list(pool.map(cell,jobs))
    result={"revision":REVISION,"protocol":sha(ROOT/"public_protocol.md"),"classes":{}}
    for cat,meta in spec.items():
        chosen=[r for r in cells if r["category"]==cat]
        ids=meta["test"]
        names=set(ids).union(n for rec in chosen for n in rec["references"])
        result["classes"][cat]=dict(test=ids,sha256={n:inventory[n][1] for n in sorted(names)},cells=chosen)
    path=OUT/"manifest.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print("PUBLIC_REFERENCES_VERIFIED",len(cells),sum(len(m["test"]) for m in spec.values()),sha(path),flush=True)


if __name__=="__main__": main()
