"""Align old K4 and new sealed cells; compute category-paired effects and timing."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE.parent
OLD=OUT/"hicrop_budget_study_20261120"
V=OUT/"related_baselines_20261117/course_runtime"
M=OUT/"mvtec_course_20261118"
METRICS=("pixel_ap","image_auroc","pixel_auroc","aupro_030","tiny_coverage")
KS=(1,2,4,8)
RULES=("nn","pca")
GEOMS=("w840","crop")
SEEDS=(0,1,2)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def tab(p,rows):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def orig_visa_nn(meta):
    paths=[OUT/"hifusion_compute_mvtec_20261118/visa_results.json",V/"hifusion_pixel_results.json",
           OUT/"hifusion_union_area_20261119/results/area_class_seed.csv"]
    w,c=map(read,paths[:2])
    assert w["manifest_sha256"]==c["manifest_sha256"]==sha(V/"course_manifest.json")
    whole={(r["class"],r["seed"]):r for r in w["records"] if r["side"]==840}
    croppix={(r["class"],r["seed"]):r["metrics"] for r in c["cells"] if r["arm"]=="HiCrop" and r["k"]==4}
    areas={}
    with paths[2].open() as f:
        for r in csv.DictReader(f):
            if r["dataset"]=="visa" and r["k"]=="4" and float(r["fpr"])==.01 and r["area_bin"]=="tiny_le_0.1pct":
                areas[r["class"],int(r["seed"]),r["arm"]]=r
    result=[]
    for name in meta:
        f=OUT/f"hicrop_full_bank_20261119/visa_{name}.json"
        paths.append(f)
        auc=read(f)
        assert auc["inputs"]["manifest"]==w["manifest_sha256"]
        a={r["seed"]:r["image_auroc"] for r in auc["cells"] if r["k"]==4}
        for s in SEEDS:
            for g,rec in (("w840",whole[name,s]),("crop",dict(croppix[name,s],image_auroc=a[s]))):
                ar=areas[name,s,{"w840":"Whole840","crop":"HiCrop"}[g]]
                n=int(ar["components"])
                result.append(dict(dataset="visa",category=name,k=4,seed=s,geometry=g,rule="nn",
                                  **{m:rec[m] for m in METRICS[:-1]},tiny_count=n,tiny_sum=n*float(ar["coverage"]) if n else 0.,
                                  source="K4_original_VisA_NN_ranges"))
    return result,{str(p.relative_to(OUT)):sha(p) for p in paths}


def orig_k4(meta,ds):
    cells=[]
    attest={}
    for rule in RULES:
        if (ds,rule)==("visa","nn"):
            c,a=orig_visa_nn(meta)
            cells+=c;attest.update(a)
            continue
        p=OLD/"scores"/ds/rule
        r=read(p/"evaluation.json")
        assert r["anchor_pass"] and r["seal"]==sha(p/"seal.json")
        attest.update({str(f.relative_to(OUT)):sha(f) for f in (p/"evaluation.json",p/"seal.json")})
        cells.extend([dict(dataset=ds,**v,k=4,rule=rule,source="K4_original_frozen") for v in r["cells"] if v["geometry"] in GEOMS])
    assert len(cells)==len(meta)*12
    return cells,attest


def imports(ds,path):
    meta=read(path)["classes"]
    d=HERE/"scores"/ds
    out=read(d/"evaluation.json")
    src=read(d/"seal.json")
    assert out["status"]=="COMPLETE" and out["score_seal_sha256"]==sha(d/"seal.json")
    assert out["evaluator_sha256"]==sha(HERE/"evaluate.py")
    assert src["status"]=="SCORES_COMPLETE" and src["identity"]["manifest"]==sha(path)
    assert src["identity"]["protocol"]==sha(HERE/"protocol.md") and src["identity"]["producer"]==sha(HERE/"run_extension.py")
    assert set(out["classes_eval_sha256"])==set(src["classes"])==set(meta)
    assert src["shots"]==[1,2,8] and src["seeds"]==list(SEEDS)
    smoke=read(HERE/f"smoke_{ds}.json")
    assert smoke["status"]=="PASS" and smoke["identity"]==src["identity"]
    actual=[]
    timing=[]
    recovered=[]
    for name in meta:
        p=d/name
        f=p/"complete.json"; e=p/"evaluation.json"
        assert src["classes"][name]==sha(f) and out["classes_eval_sha256"][name]==sha(e)
        x=read(f);y=read(e)
        assert x["identity"]==src["identity"] and y["producer_class_sha256"]==sha(f)
        assert x["ids"]==meta[name]["test"] and set(x["files"])==set(x["ids"])
        if ds=="visa" and name in ("pcb3","pcb4"):
            recovery=x["mask_recovery"]
            assert src["mask_recovery"]["wrapper"]==recovery["wrapper"]==sha(HERE/"resume_frozen_mask.py")
            assert src["mask_recovery"]["protocol_note"]==recovery["protocol_note"]==sha(HERE/"mask_recovery.md")
            assert recovery["queries_seen"]==len(x["ids"])
            log=[json.loads(line) for line in (HERE/"mask_recovery.jsonl").read_text().splitlines()]
            differences=[r for r in log if r["category"]==name]
            assert recovery["different_queries"]==len(differences)
            assert recovery["different_elements"]==sum(r["different_elements"] for r in differences)
            assert all(x["files"][r["image"]]["crop_nn_original_raw"]==r["original_grid_sha256"] for r in differences)
            recovered.append(dict(category=name,**recovery))
        else:
            assert "mask_recovery" not in x
        for k in (1,2,8):
            assert x["refs"][str(k)]==[meta[name]["seeds"][str(s)][str(k)]["references"] for s in SEEDS]
        assert len(x["standalone_timing"])==12
        assert len({(r["k"],r["geometry"],r["rule"]) for r in x["standalone_timing"]})==12
        for row in x["standalone_timing"]:
            assert row["seed"]==0 and row["k"] in (1,2,8)
            ids=meta[name]["seeds"]["0"][str(row["k"])]["calibration"]
            assert x["calibration"]==ids==[a[0] for a in row["seconds"]] and len(ids)==20
            assert [a[0] for a in row["warmups"]]==ids[:2]
            for im,t,score in row["seconds"]:
                assert t>0 and np.isfinite(score)
                timing.append(dict(dataset=ds,category=name,k=row["k"],geometry=row["geometry"],rule=row["rule"],seed=0,
                                   image=im,seconds=t,score=score,device=x["timing_env"]["gpu"],order=row["order"]))
        actual.extend(y["cells"])
    assert len(actual)==36*len(meta) and sorted(actual,key=str)==sorted(out["cells"],key=str)
    old,ref=orig_k4(meta,ds)
    if recovered:
        write(HERE/"mask_recovery_receipt.json",{"status":"VERIFIED_FROZEN_MASK","classes":recovered})
    return actual+old,timing,ref


def telemetry(ds,names):
    path=HERE/f"gpu_{ds}.log"
    pids={read(HERE/"scores"/ds/c/"complete.json")["timing_env"]["pid"] for c in names}
    data=defaultdict(lambda:dict(others=0,owner=False))
    for ln in path.read_text().splitlines():
        row=ln.split()
        if len(row)<7 or not row[0].isdigit() or not row[3].isdigit() or row[4] not in ("C","C+G"):
            continue
        b=data[(row[0],row[1])]
        if int(row[3]) in pids:
            b["owner"]=True
        elif row[5].isdigit():
            b["others"]+=int(row[5])
    own=[k for k,v in data.items() if v["owner"]]
    assert own,ds
    xy=[v["others"] for k,v in data.items() if min(own)<=k<=max(own)]
    return dict(source_sha256=sha(path),production_samples=len(xy),step_seconds=5,
                other_compute_sm_pct_median=float(np.median(xy)),other_compute_sm_pct_p95=float(np.quantile(xy,.95)),
                other_compute_sm_pct_max=int(max(xy)))


def report():
    original_effect={}
    with (OLD/"scorer_interactions.csv").open() as f:
        for r in csv.DictReader(f):
            original_effect[r["dataset"],r["metric"]]=[float(r[x]) for x in ("pca_minus_nn_view_effect","lo","hi")]
    result,times,cat_table,effects,comparison,arms,tm=[],[],[],[],[],[],[]
    old_sources={}
    resource_by_dataset={}
    for ds,p in (("visa",V/"course_manifest.json"),("mvtec",M/"manifest.json")):
        rows,t,old=imports(ds,p)
        times+=t
        old_sources.update(old)
        rows=sorted(rows,key=lambda r:(r["k"],r["category"],r["seed"],r["rule"],r["geometry"]))
        keys={(r["k"],r["category"],r["seed"],r["geometry"],r["rule"]):r for r in rows}
        names=sorted(read(p)["classes"])
        resource_by_dataset[ds]=telemetry(ds,names)
        assert len(keys)==len(rows)==len(names)*48
        result+=rows
        ix=np.random.default_rng(20261120).integers(len(names),size=(10000,len(names)))
        estimates={}
        for m in METRICS:
            counts=np.array([keys[4,c,0,"crop","pca"]["tiny_count"] for c in names])
            weights=counts if m=="tiny_coverage" else np.ones(len(names))
            denom=weights[ix].sum(axis=1)
            for k in KS:
                options={}
                for g in GEOMS:
                    for r in RULES:
                        sampled=[[keys[k,c,s,g,r] for s in SEEDS] for c in names]
                        assert all(v["tiny_count"]==n for n,rr in zip(counts,sampled) for v in rr)
                        vals=np.array([[v["tiny_sum"] if m=="tiny_coverage" else v[m] for v in rr] for rr in sampled])
                        options[g,r]=100*vals.mean(axis=1)
                        arms.append(dict(dataset=ds,k=k,metric=m,geometry=g,rule=r,mean=100*vals.sum()/(3*weights.sum()),
                                         seed0=100*vals[:,0].sum()/weights.sum(),seed1=100*vals[:,1].sum()/weights.sum(),
                                         seed2=100*vals[:,2].sum()/weights.sum()))
                d={r:options["crop",r]-options["w840",r] for r in RULES}
                d["pca_minus_nn"]=d["pca"]-d["nn"]
                for claim,vector in d.items():
                    dist=vector[ix].sum(1)[denom>0]/denom[denom>0]
                    mean=float(vector.sum()/weights.sum())
                    lo,hi=np.quantile(dist,[.025,.975])
                    rec=dict(dataset=ds,k=k,metric=m,effect=claim,delta_pp=mean,lo=float(lo),hi=float(hi),
                             classes_positive=int((vector>1e-12).sum()),classes_negative=int((vector< -1e-12).sum()),
                             classes_with_data=int((weights>0).sum()))
                    effects.append(rec)
                    estimates[k,claim]=vector
                    for i,c in enumerate(names):
                        cat_table.append(dict(dataset=ds,k=k,metric=m,effect=claim,category=c,
                                  delta_pp=float(vector[i]/weights[i]) if weights[i] else None,n_tiny=int(counts[i])))
                    if k==4 and claim=="pca_minus_nn":
                        assert np.allclose([mean,lo,hi],original_effect[ds,m],atol=1e-9),(ds,m,mean,lo,hi)
            for k in (1,2,8):
                for a in ("nn","pca","pca_minus_nn"):
                    v=estimates[k,a]-estimates[4,a]
                    dist=v[ix].sum(1)[denom>0]/denom[denom>0]
                    lo,hi=np.quantile(dist,[.025,.975])
                    comparison.append(dict(dataset=ds,k=k,vs_k=4,metric=m,effect=a,delta_pp=float(v.sum()/weights.sum()),
                                           lo=float(lo),hi=float(hi)))
        for k in (1,2,8):
            for r in RULES:
                chosen=[x for x in t if x["k"]==k and x["rule"]==r]
                assert len({x["device"] for x in chosen})==1
                for g in GEOMS:
                    v=[1000*x["seconds"] for x in chosen if x["geometry"]==g]
                    assert len(v)==20*len(names)
                    tm.append(dict(dataset=ds,k=k,geometry=g,rule=r,n=len(v),mean_ms=float(np.mean(v)),
                                   median_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),gpu=chosen[0]["device"]))
    assert len(result)==1296 and len(times)==6480
    for r in result:
        r["tiny_coverage"]=r["tiny_sum"]/r["tiny_count"] if r["tiny_count"] else None
    result=[{k:r[k] for k in ("dataset","category","k","seed","geometry","rule",*METRICS,"tiny_count","tiny_sum","source")} for r in result]
    for n,x in (("class_seed_metrics",result),("class_effects",cat_table),("paired_effects",effects),("paired_vs_k4",comparison),
                ("macro_arms",arms),("timing_raw",times),("timing_summary",tm)):
        tab(HERE/(n+".csv"),x)
    write(HERE/"receipt.json",{"status":"COMPLETE","cells":len(result),"timed_queries":len(times),
                               "new_queries":3887,"old_k4_reused":True,"old_sources":old_sources,"resource_by_dataset":resource_by_dataset,
                               "source":{"protocol":sha(HERE/"protocol.md"),"summary":sha(__file_path()),
                                 "visa_eval":sha(HERE/"scores/visa/evaluation.json"),"mvtec_eval":sha(HERE/"scores/mvtec/evaluation.json")}})
    for r in effects:
        if r["metric"]=="pixel_ap":
            print(r)


def __file_path():
    return Path(__file__)


if __name__=="__main__":
    report()
