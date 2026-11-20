"""Match the published MVTec support sets to original normal images and strip decision labels."""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import public_import
from import_semantics import REVISION


HOME=Path(__file__).resolve().parent
DEST=HOME/"public_mvtec"
sha=public_import.sha


def collect():
    public_import.OUT=DEST
    spec=json.loads((HOME.parent/"hicrop_cross_encoder_20261119/manifest.json").read_bytes())["classes"]
    with (HOME/"semantic/reference_free.csv").open() as f:
        free={r["image"]:float(r["logit"]) for r in csv.DictReader(f) if r["dataset"]=="mvtec"}
    def fetch(job):
        c,k,s=job
        ids=spec[c]["test"]
        refs,href=public_import.get(f"refs/mvtec_k{k}_s{s}/refs_{c}.json")
        refs=["/".join(Path(n).parts[-4:]) for n in refs]
        assert len(refs)==len(set(refs))==k and all(Path(n).parts[:3]==(c,"train","good") for n in refs)
        assert not set(refs).intersection(ids)
        decisions,hd=public_import.get(f"decisions/mvtec_k{k}_s{s}/{c}.json")
        lookup={"/".join(Path(r["img_path"]).parts[-4:]):r for r in decisions}
        assert len(lookup)==len(decisions) and set(lookup)==set(ids)
        rows=[lookup[n] for n in ids]
        fields={name:np.asarray([r[name] for r in rows],np.float64) for name in ("z_free","z_ref","boxes","logits")}
        assert np.array_equal(fields["z_free"],[free[n] for n in ids]) and fields["boxes"].shape==(len(ids),32,4)
        assert fields["logits"].shape==(len(ids),32) and all(np.isfinite(v).all() for v in fields.values())
        file=DEST/"decisions"/f"{c}_k{k}_s{s}.npz"
        np.savez_compressed(file,ids=ids,**fields)
        return dict(category=c,k=k,seed=s,references=refs,reference_release=href,decision_release=hd,decisions=sha(file))
    (DEST/"decisions").mkdir(parents=True,exist_ok=True)
    jobs=[(c,k,s) for c in spec for k in (1,2,4) for s in ((42,43,45) if k==4 else (42,43,44))]
    with ThreadPoolExecutor(max_workers=7) as pool: rows=list(pool.map(fetch,jobs))
    result=dict(revision=REVISION,protocol=sha(HOME/"public_mvtec_protocol.md"),classes={
                c:dict(test=m["test"],cells=[v for v in rows if v["category"]==c]) for c,m in spec.items()})
    (DEST/"identities.json").write_text(json.dumps(result,indent=2)+"\n")
    print("PUBLIC_MVTEC_IMPORTED",len(rows),sum(len(m["test"]) for m in spec.values()),flush=True)


def bind(rgb):
    base=DEST/"identities.json"
    spec=json.loads(base.read_bytes())
    course=json.loads((HOME.parent/"hicrop_cross_encoder_20261119/mvtec/image_hashes.json").read_bytes())
    assert spec["protocol"]==sha(HOME/"public_mvtec_protocol.md")
    for c,m in spec["classes"].items():
        names=set(m["test"]).union(n for v in m["cells"] for n in v["references"])
        m["sha256"]={n:sha(rgb/n) for n in sorted(names)}
        assert all(m["sha256"][n]==course[n] for n in names.intersection(course))
        assert all((rgb/c/"train/good") in (rgb/n).parents for cell in m["cells"] for n in cell["references"])
    spec["identity_sha"]=sha(base)
    file=DEST/"manifest.json"
    file.write_text(json.dumps(spec,indent=2)+"\n")
    print("BOUND_RGB",len(spec["classes"]),sha(file),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("collect","bind"))
    p.add_argument("--rgb",type=Path)
    a=p.parse_args()
    if a.action=="collect":collect()
    else:bind(a.rgb)
