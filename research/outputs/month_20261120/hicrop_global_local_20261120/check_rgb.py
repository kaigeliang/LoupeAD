import argparse
from pathlib import Path
import tempfile

import numpy as np

from predict import predict
from score import HERE,BASE,CROSS,core,manifest


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=["visa","mvtec"])
    p.add_argument("category")
    p.add_argument("k",type=int)
    p.add_argument("seed",type=int)
    p.add_argument("--localization",choices=("fixed","normal-fallback"),default="fixed")
    a=p.parse_args()
    meta=manifest(a.dataset)[0][a.category]
    rgb=BASE/"hiad_course_20261117/data" if a.dataset=="visa" else CROSS/"mvtec/rgb"
    cell=meta["seeds"][str(a.seed)][str(a.k)]
    ids=cell["calibration"]+meta["test"]
    idx=[0,19,20,len(ids)-1]
    root=HERE/"predictions"/a.dataset/a.category/f"k{a.k}"
    receipt=core.read(root/"complete.json")
    assert receipt["query_ids"]==ids and receipt["references"][a.seed]==cell["references"]
    original=np.load(root/"heat.npy",mmap_mode="r")
    guided_root=HERE/"boundaries"/a.dataset/a.category/f"k{a.k}"
    guided=np.load(guided_root/"heat.npy",mmap_mode="r")
    with np.load(root/"scores.npz") as z:
        values=z["scores"][:,a.seed,0]
    prom=HERE/"metrics"/f"prominence_{a.dataset}"/f"{a.category}_k{a.k}.npz"
    expected=core.read(prom.parent/"seal.json")["cells"][prom.name]
    assert expected["scores"]==core.sha(prom)
    with np.load(prom) as z:
        assert z["ids"].tolist()==ids
        detection=z["scores"][:,a.seed,z["fields"].tolist().index("guided_prominence")]
    fallback=a.localization=="normal-fallback"
    route=None
    final_field=guided[:,:,2]
    if fallback:
        routes=core.read(HERE/"metrics/fallback/routes.json")["draws"]
        route=routes[f"{a.dataset}/{a.category}/{a.k}/{a.seed}"]
        assert route["references"]==cell["references"]
        if route["full"]:
            parent=HERE/"support_maps"/a.dataset/a.category/f"k{a.k}"
            assert core.sha(parent/"heat.npy")==core.read(parent/"complete.json")["files"]["heat.npy"]
            final_field=np.load(parent/"heat.npy",mmap_mode="r")[:,:,0]
    checks=[]
    with tempfile.TemporaryDirectory(dir=HERE/"scratch") as work:
        predict([rgb/n for n in cell["references"]],[rgb/ids[i] for i in idx],a.category,a.seed,work,a.localization)
        runtime=core.read(Path(work)/"predictions.json")
        if fallback:
            assert (runtime["heatmap"]=="full_guided_product")==route["full"]
            assert abs(np.mean(runtime["reference_reliability"])-route["reliability"])<1e-7
        for j,i in enumerate(idx):
            with np.load(Path(work)/f"q{j:05}.npz") as z:
                mp=z["coarse_heatmap"]
                final=z["heatmap"]
                branch=float(z["branch_score"])
                score=float(z["image_score"])
            target=original[i,a.seed]
            row=dict(image=ids[i],map_relative_rms=float(np.linalg.norm(mp-target)/np.linalg.norm(target)),
                     image_relative=abs(float(detection[i])-score)/float(detection[i]),map_max=float(np.abs(mp-target).max()),
                     branch_relative=abs(float(values[i])-branch)/float(values[i]))
            if i>=20:
                match=final_field[i-20,a.seed]
                row["guided_relative_rms"]=float(np.linalg.norm(final-match)/np.linalg.norm(match))
            checks.append(row)
    passed=all(c["map_relative_rms"]<.001 and c["image_relative"]<.0005 and c["branch_relative"]<.0005 and
               c.get("guided_relative_rms",0)<.001 for c in checks)
    version="fallback" if fallback else "prominence"
    core.save(HERE/f"checks/{version}_rgb_{a.dataset}_{a.category}_k{a.k}_s{a.seed}.json",
              dict(passed=passed,checks=checks,rgb_entry=core.sha(HERE/"predict.py"),score_receipt=core.sha(root/"complete.json"),
                   boundary_receipt=core.sha(guided_root/"complete.json"),prominence=core.sha(prom),route=route))
    assert passed,checks
