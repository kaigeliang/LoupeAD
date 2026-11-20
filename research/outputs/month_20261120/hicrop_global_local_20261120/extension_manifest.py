"""Construct independent public-sampler 4/44 and nested three-seed 8-shot draws."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from flownomaly.data import generate_supports


ROOT=Path(__file__).resolve().parent
VISA=ROOT.parent/"hiad_course_20261117"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    src=VISA/"course_runtime/full_manifest.json"
    assert sha(src)=="044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    samples=json.loads(src.read_bytes())["samples"]
    inventory={x["image"]:x["image_audit"]["sha256"] for x in samples}
    train=defaultdict(list)
    for r in samples:
        if r["official_split"]=="train":
            train[r["class_name"]].append(SimpleNamespace(image_path=r["image"],anomaly_type="good"))
    public=ROOT/"public/manifest.json"
    old=json.loads(public.read_bytes())["classes"]
    groups={(k,s):generate_supports("visa",train,k,s) for k,s in ((4,44),(8,42),(8,43),(8,44))}
    classes={}
    for c,m in old.items():
        cells=[dict(k=k,seed=s,category=c,references=[v.image_path for v in selections[c]])
               for (k,s),selections in groups.items()]
        for rec in cells:
            s=rec["seed"]
            first=next(x for x in m["cells"] if x["k"]==(4 if s!=44 else 2) and x["seed"]==s)
            assert first["references"]==rec["references"][:first["k"]]
        assert cells[0]["references"]==cells[-1]["references"][:4]
        names=set(m["test"]).union(n for r in cells for n in r["references"])
        assert all(sha(VISA/"data"/n)==inventory[n] for n in names)
        classes[c]=dict(cells=cells,test=m["test"],sha256={n:inventory[n] for n in sorted(names)})
    p=ROOT/"extension/manifest.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(dict(classes=classes,protocol=sha(ROOT/"extension_protocol.md"),
                inventory=sha(src),source=sha(ROOT/"flow/source/flownomaly/data.py"),prior=sha(public)),indent=2)+"\n")
    print("EXTENSION_INPUTS_VERIFIED",len(classes),sha(p))


if __name__=="__main__":
    main()
