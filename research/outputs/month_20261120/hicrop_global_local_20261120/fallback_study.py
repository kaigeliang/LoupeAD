"""Route localization only from the K normal references and evaluate the frozen choice."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv

import numpy as np

from evaluate import IMG,PIX,aggregate,csv_out
from score import HERE,SEEDS,core,manifest
from support_study import evaluate as pixel_metrics,produce as full_maps


def read(path):
    with path.open() as f:return list(csv.DictReader(f))


def candidates(job):
    ds,c,k=job
    if k in (1,4):
        root=HERE/"metrics/normal_support_1-4"
        source=core.read(root/"seal.json")
        path=HERE/"support_maps"/ds/c/f"k{k}"/"complete.json"
        assert core.sha(path)==source[str(path.relative_to(HERE))]
        return job,[r for r in read(root/"per_class_seed.csv")
                   if (r["dataset"],r["category"],r["k"],r["method"])==(ds,c,str(k),"full")]
    full_maps(job)
    return job,[r for r in pixel_metrics(job) if r["method"]=="full"]


def main():
    dest=HERE/"metrics/fallback"
    dest.mkdir(parents=True,exist_ok=True)
    routing={};sources={}
    for ds in ("visa","mvtec"):
        spec,msha=manifest(ds)
        rf=HERE/"support_references"/f"{ds}.npz"
        receipt=core.read(rf.with_suffix(".json"))
        assert core.sha(rf)==receipt["sha"] and receipt["manifest"]==msha
        sources[ds]=core.sha(rf.with_suffix(".json"))
        with np.load(rf) as z:
            conf=dict(zip(z["ids"].tolist(),map(float,z["reliability"]),strict=True))
        for c,m in spec.items():
            for k in (1,2,4,8):
                for s in SEEDS:
                    refs=m["seeds"][str(s)][str(k)]["references"]
                    confidence=float(np.mean([conf[n] for n in refs]))
                    routing[ds,c,k,s]=dict(references=refs,reliability=confidence,full=confidence<.25)
    routefile=dest/"routes.json"
    core.save(routefile,dict(protocol=core.sha(HERE/"fallback_protocol.md"),sources=sources,
              draws={"/".join(map(str,key)):v for key,v in sorted(routing.items())}))
    jobs=sorted({key[:3] for key,v in routing.items() if v["full"]})
    print("FALLBACK_SELECTED",len(jobs),sum(r["full"] for r in routing.values()),flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        options=dict(pool.map(candidates,jobs))
    corrected={key+(int(r["seed"]),):r for key,rows in options.items() for r in rows}
    images={};pixels={}
    for ds in ("visa","mvtec"):
        prom=HERE/"metrics"/f"prominence_{ds}"
        assert core.sha(prom/"summary.csv")==core.read(prom/"verified.json")["summary"]
        for r in read(prom/"per_class_seed.csv"):
            if r["method"]=="guided_prominence":
                images[ds,r["category"],int(r["k"]),int(r["seed"])]=r
        for b in (HERE/"metrics").glob(f"boundary_{ds}_*"):
            assert core.sha(b/"seal.json")==core.read(b/"verified.json")["seal"]
            for r in read(b/"per_class_seed.csv"):
                if r["method"]=="guided_product":
                    pixels[ds,r["category"],int(r["k"]),int(r["seed"])]=r
    assert images.keys()==pixels.keys()==routing.keys()
    result=[]
    for key,route in sorted(routing.items()):
        ds,c,k,s=key
        current=pixels[key]
        for name,px in (("current",current),("normal_fallback",corrected[key] if route["full"] else current)):
            result.append(dict(dataset=ds,category=c,k=k,seed=s,method=name,full=route["full"],reliability=route["reliability"],
                      **{f:float(images[key][f]) for f in IMG},**{f:float(px[f]) for f in PIX}))
    csv_out(dest/"per_class_seed.csv",result)
    draws=aggregate(result,("dataset","k","method","seed"),IMG+PIX)
    csv_out(dest/"per_seed.csv",draws)
    csv_out(dest/"summary.csv",aggregate(draws,("dataset","k","method"),IMG+PIX))
    core.save(dest/"verified.json",dict(cells=len(routing),routed_full=sum(r["full"] for r in routing.values()),
              route_sha=core.sha(routefile),source=core.sha(__file__),summary=core.sha(dest/"summary.csv"),
              full_receipts={"/".join(map(str,key)):core.sha(HERE/"support_maps"/key[0]/key[1]/f"k{key[2]}"/"complete.json")
                             for key in jobs}))


if __name__=="__main__":main()
