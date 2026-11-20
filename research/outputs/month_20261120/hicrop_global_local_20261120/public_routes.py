"""Audit the fallback rule using only the published VisA references."""
import cv2
import torch
from PIL import Image

from fallback import full_support,normal_confidence
from score import BASE,HERE,core
from local_branch import native


@torch.inference_mode()
def measure():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data=BASE/"hiad_course_20261117/data"
    pub=HERE/"public"
    path=pub/"manifest.json"
    spec=core.read(path)["classes"]
    model,_,_,weights=native.load_models("v2")
    measured={};routes=[]
    for c,m in spec.items():
        for v in m["cells"]:
            values=[]
            for n in v["references"]:
                assert n not in m["test"] and core.sha(data/n)==m["sha256"][n]
                if n not in measured:
                    with Image.open(data/n) as im:measured[n]=normal_confidence(model,im)
                values.append(measured[n])
            routes.append(dict(category=c,k=v["k"],seed=v["seed"],references=v["references"],
                        mean_reliability=sum(values)/len(values),full=full_support(values)))
    assert len(routes)==108 and len({(v["category"],v["k"],v["seed"]) for v in routes})==108
    core.save(pub/"fallback_routes.json",dict(draws=routes,normal_images=len(measured),
             full_draws=sum(v["full"] for v in routes),source=core.sha(__file__),method=core.sha(HERE/"fallback.py"),
             manifest=core.sha(path),protocol=core.sha(HERE/"fallback_protocol.md"),weights=weights))
    print("PUBLIC_FALLBACK",len(routes),sum(v["full"] for v in routes))


if __name__=="__main__":measure()
