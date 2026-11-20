"""Aggregate completed query-router cells and keep exact random distributions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
BASE=HERE.parent
DATASETS={"visa":("related_baselines_20261117/course_runtime/course_manifest.json",12),
          "mvtec":("mvtec_course_20261118/manifest.json",15)}
ARMS=("HiCrop","HiFusion","Router","Random")
SHOTS=(1,2,4,8)
SEEDS=(0,1,2)
DRAWS=128
METRICS={"pixel_ap":"ap_high","image_auroc":"image_auroc"}


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def dump(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")


def tab(p,r):
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]))
        w.writeheader()
        w.writerows(r)


def verify_cell(c,s,k,spec,manifest_index,mode):
    n=len(spec["test"])
    r=c["cell"][s]
    assert n==r["n_test"] and r["seed"]==s
    assert len(c["grid_sha256_per_query"])==n+20
    assert [x[0] for x in c["grid_sha256_per_query"]]==spec["seeds"][str(s)][str(k)]["calibration"]+spec["test"]
    threshold=float(np.quantile(r["calibration_disagreement"],.95,method="linear"))
    assert threshold==r["threshold"]
    t=np.array(r["test_disagreement"])
    assert t.shape==(n,)
    assert r["router_fusion_indices"]==np.flatnonzero(t>threshold).tolist()
    assert r["n_fusion_normal"]+r["n_fusion_abnormal"]==r["n_fusion"]==len(r["router_fusion_indices"])
    assert r["n_normal"]+r["n_abnormal"]==n
    rng=np.random.default_rng(np.random.SeedSequence([20261119,list(DATASETS).index(mode),manifest_index,k,s]))
    assert len(r["random_assignment_indices"])==DRAWS
    for indices in r["random_assignment_indices"]:
        assert indices==np.sort(rng.choice(n,size=r["n_fusion"],replace=False)).tolist()
    assert all(np.shape(r[z])==(3+DRAWS,) for z in ("ap_high","ap_low","image_auroc"))
    return r


def main():
    p=argparse.ArgumentParser()
    p.add_argument("cells",type=Path)
    p.add_argument("--output",type=Path,default=HERE)
    a=p.parse_args()
    out=a.output
    out.mkdir(parents=True,exist_ok=True)
    prod=read(a.cells/"production_receipt.json")
    assert prod["status"]=="REPLAY_COMPLETE" and prod["new_encoder_forwards"]==0 and prod["random_draws"]==DRAWS
    for k,f in (("anchor","anchors.json"),("script","replay.py"),("protocol","PROTOCOL.md")):
        assert sha(HERE/f)==prod[k]
    anchored=read(HERE/"anchors.json")
    assert all(sha(BASE/f)==h for f,h in anchored["fingerprints"].items())
    rows, class_rows, effects, random_table, aggregates = [],[],[],[],[]
    bin_sensitivity=[]
    seed_macro=[]
    used=set()
    max_bin={m:0. for m in ("HiCrop","HiFusion","Router","Random")}
    count_flag={m:0 for m in max_bin}
    max_anchor={a:0. for a in ("C_ap","F_ap","C_auc","F_auc")}
    for mode,(manfile,class_count) in DATASETS.items():
        path=BASE/manfile
        assert sha(path)==prod["inputs"][mode]["manifest"]
        manifest=read(path)
        classes=list(manifest["classes"])
        assert len(classes)==class_count and manifest["shots"]==list(SHOTS) and manifest["seeds"]==list(SEEDS)
        boot=np.random.default_rng(20261119).integers(class_count,size=(10000,class_count))
        for k in SHOTS:
            r_by_cls=[]
            for ci,cls in enumerate(classes):
                f=f"{mode}_k{k}_{cls}.json"
                used.add(f)
                assert sha(a.cells/f)==prod["file_sha256"][f]
                c=read(a.cells/f)
                assert (c["dataset"],c["k"],c["class"])==(mode,k,cls)
                assert c["input"]==prod["inputs"][mode]
                assert all(c[h]==prod[h] for h in ("anchor","script","protocol"))
                r_by_cls.append([verify_cell(c,s,k,manifest["classes"][cls],ci,mode) for s in SEEDS])
                for r in r_by_cls[-1]:
                    bd=np.abs(np.array(r["ap_high"])-r["ap_low"])
                    for arm,v in zip(ARMS,(bd[:1],bd[1:2],bd[2:3],bd[3:])):
                        max_bin[arm]=max(max_bin[arm],float(v.max()))
                        count_flag[arm]+=int((v>=.001).sum())
                    for field,e in r["anchor_errors"].items():
                        max_anchor[field]=max(max_anchor[field],e)
                    metrics={}
                    for converted,raw in METRICS.items():
                        series=r[raw]
                        for arm,value in zip(ARMS,series[:3]+[np.mean(series[3:])]):
                            metrics[arm+"_"+converted]=float(value)
                        metrics["random_p_ge_router_"+converted]=float((np.array(series[3:])>=series[2]).mean())
                    rows.append({"dataset":mode,"k":k,"class":cls,"seed":r["seed"],**metrics,
                                 **{key:r[key] for key in ("n_test","n_fusion","n_normal","n_abnormal","n_fusion_normal","n_fusion_abnormal","empty_cal","empty_test","threshold")},
                                 "trigger_rate":r["n_fusion"]/r["n_test"],"max_ap_dual_bin_difference":float(bd.max())})
            ordered=[r for cc in r_by_cls for r in cc]
            trigger_mean=float(np.mean([r["n_fusion"]/r["n_test"] for r in ordered]))
            stats={x:sum(r[x] for r in ordered) for x in ("n_test","n_normal","n_abnormal","n_fusion","n_fusion_normal","n_fusion_abnormal","empty_cal","empty_test")}
            for binfield in ("ap_low", "ap_high"):
                percell=np.array([r[binfield] for r in ordered])
                means=np.r_[percell[:,:3].mean(axis=0),percell[:,3:].mean()]
                bin_sensitivity.append(dict(dataset=mode,k=k,bins=65536 if binfield=="ap_low" else 131072,
                    **dict(zip(ARMS,map(float,means))),
                    router_minus_hicrop=float(means[2]-means[0]),router_minus_hifusion=float(means[2]-means[1]),
                    router_minus_random=float(means[2]-means[3])))
            for metric,field in METRICS.items():
                data=np.array([[r[field] for r in cc] for cc in r_by_cls])
                assert data.shape==(class_count,3,3+DRAWS) and np.isfinite(data).all()
                classmean=data.mean(axis=1)
                perclass=np.column_stack((classmean[:,:3],classmean[:,3:].mean(axis=1)))
                macro=perclass.mean(axis=0)
                distribution=classmean[:,3:].mean(axis=0)
                for j,v in enumerate(distribution):
                    random_table.append({"dataset":mode,"k":k,"metric":metric,"draw":j,"macro":float(v)})
                for i,cls in enumerate(classes):
                    row={"dataset":mode,"k":k,"class":cls,"metric":metric,**dict(zip(ARMS,map(float,perclass[i])))}
                    row|={"router_minus_"+a:float(perclass[i,2]-perclass[i,ai]) for ai,a in enumerate(ARMS) if ai!=2}
                    class_rows.append(row)
                for s in SEEDS:
                    avg=data[:,s].mean(axis=0)
                    seed_macro.append(dict(dataset=mode,k=k,seed=s,metric=metric,
                                           **dict(zip(ARMS,map(float,np.r_[avg[:3],avg[3:].mean()]))),
                                           trigger_rate_class_macro=float(np.mean([
                                               c[s]["n_fusion"]/c[s]["n_test"] for c in r_by_cls]))))
                for lhs, rhs in ((2,0),(2,1),(2,3),(0,1)):
                    delta=perclass[:,lhs]-perclass[:,rhs]
                    lo,hi=np.quantile(delta[boot].mean(axis=1),[.025,.975])
                    effects.append({"dataset":mode,"k":k,"metric":metric,"comparison":ARMS[lhs]+"−"+ARMS[rhs],
                                    "difference":float(delta.mean()),"ci95_low":float(lo),"ci95_high":float(hi),
                                    "classes_lhs_higher":int((delta>1e-12).sum()),"classes_lhs_lower":int((delta< -1e-12).sum())})
                arow={"dataset":mode,"k":k,"metric":metric, **dict(zip(ARMS,map(float,macro))),
                      "Random_macro_draw_sd":float(distribution.std(ddof=1)),
                      "Random_macro_draw_p025":float(np.quantile(distribution,.025)),
                      "Random_macro_draw_p975":float(np.quantile(distribution,.975)),
                      "Random_macro_draw_fraction_ge_router":float((distribution>=macro[2]).mean()),
                      "trigger_rate_class_macro":trigger_mean,"trigger_rate_query_weighted":stats["n_fusion"]/stats["n_test"],
                      "normal_trigger_rate_query_weighted":stats["n_fusion_normal"]/stats["n_normal"],
                      "abnormal_trigger_rate_query_weighted":stats["n_fusion_abnormal"]/stats["n_abnormal"],**stats}
                aggregates.append(arow)
    assert len(used)==108 and len(used)==len(prod["file_sha256"]) and len(rows)==324
    tab(out/"class_seed.csv",rows)
    tab(out/"class_summary.csv",class_rows)
    tab(out/"paired_effects.csv",effects)
    tab(out/"macro.csv",aggregates)
    tab(out/"seed_macro.csv",seed_macro)
    tab(out/"random_macro_draws.csv",random_table)
    tab(out/"pixel_ap_bin_sensitivity.csv",bin_sensitivity)
    proj_path=HERE/"projection_audit.json"
    exact_path=HERE/"exact_ap_audit.json"
    projection,exact=read(proj_path),read(exact_path)
    assert projection["status"]==exact["status"]=="PASS"
    assert projection["script_sha256"]==sha(HERE/"audit_projection.py")
    assert exact["script_sha256"]==sha(HERE/"audit_exact_ap.py")
    assert exact["smoke_cell_sha256"]==sha(HERE/"smoke_v3/mvtec_k4_bottle.json")
    dump(out/"receipt.json",{"status":"COMPLETE","production_receipt_sha256":sha(a.cells/"production_receipt.json"),
                            "classes_by_dataset":{"visa":12,"mvtec":15},"class_seed_shot_cells":len(rows),
                            "random_draws":DRAWS,"max_abs_ap_dual_bin_delta":max_bin,
                            "ap_bin_review_count":count_flag,"fixed_arm_anchor_max_abs_delta":max_anchor,
                            "new_encoder_forwards":0,"source":prod,"summarizer_sha256":sha(Path(__file__)),
                            "projection_audit_sha256":sha(proj_path),
                            "exact_ap_audit_sha256":sha(exact_path),"exact_ap_audit_max_abs_error":exact["max_abs_delta"]})


if __name__=="__main__":
    main()
