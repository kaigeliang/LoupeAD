"""Reference-free verifier ablation and matched, seed-specific external ROC comparisons."""
import argparse
import csv

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from evaluate import aggregate, csv_out, truth
from score import HERE, BASE, VISA_HASH, SEEDS, core, manifest

METRICS=("image_auroc","image_ap","image_f1_max","matched_recall","matched_fpr")


def published_control(category,k,ids,alg):
    name = ("gate_course/course_eval_seed0_v1" if alg=="gate" else
            "foundad_course/course_eval_seed0_"+("k8_v1" if k==8 else "k124_v1"))
    root = BASE/"strong_baselines_20261118"/name
    seal = core.read(root/"scores_sealed.json")
    rec = core.read(root/"scores"/f"{category}.json")
    p = root/"scores"/f"{category}.npz"
    assert rec["manifest_sha256"] == seal["manifest_sha256"] == VISA_HASH
    assert rec["score_sha256"] == seal["classes"][category]["score_sha256"] == core.sha(p)
    assert seal["seed"] == 0 and k in seal["shots"]
    with np.load(p) as z:
        assert z["ids"].tolist()==ids
        return z["scores"][z["shots"].tolist().index(k),20:]


def produce(ds,shots):
    root=HERE/"semantic"
    src=core.read(root/"source.json")
    assert core.sha(root/"reference_free.csv")==src["output_sha"]
    maps={}
    with (root/"reference_free.csv").open() as f:
        for r in csv.DictReader(f):
            if r["dataset"]==ds:
                key=r["category"],r["image"]
                assert key not in maps
                maps[key]=float(r["logit"])
    spec,_=manifest(ds)
    assert len(maps)==sum(len(m["test"]) for m in spec.values())
    out=root/(ds+"_"+"-".join(map(str,shots)))
    out.mkdir(exist_ok=True)
    prior=core.read(HERE/("seal_"+ds+"_"+"-".join(map(str,shots))+".json"))
    receipts={}
    for cat,meta in spec.items():
        test=meta["test"]
        z=np.array([maps[cat,n] for n in test])
        prob=expit(z)
        for k in shots:
            p=HERE/"predictions"/ds/cat/f"k{k}"
            rec=p/"complete.json"
            assert core.sha(rec)==prior[str(rec.relative_to(HERE))]
            assert core.sha(p/"scores.npz")==core.read(rec)["files"]["scores.npz"]
            with np.load(p/"scores.npz") as a:
                ids=a["ids"].tolist()
                val=a["scores"][20:]
                assert ids[20:]==test
                names=a["fields"].tolist()
            external={alg:published_control(cat,k,ids,alg) for alg in ("gate","foundad")} if ds=="visa" else {}
            for s in SEEDS:
                vs={arm:val[:,s,names.index(arm)] for arm in ("hicrop_global","local_hard","local_soft","whole_subspace")}
                vs.update(semantic_only=prob,semantic_local=vs["local_soft"]*np.sqrt(prob),
                          hicrop_semantic=vs["hicrop_global"]*np.sqrt(prob))
                if s==0:
                    vs.update(external)
                path=out/f"{cat}_k{k}_s{s}.npz"
                np.savez(path,ids=np.array(test),**vs)
                receipts[path.name]=core.sha(path)
    core.save(out/"seal.json",dict(files=receipts,public_input=src["output_sha"],
                          method=core.sha(HERE/"semantic_protocol.md"),source=core.sha(__file__)))
    return out


def evaluate(out,ds,shots):
    spec,_=manifest(ds)
    _,data=truth(ds)
    sealed=core.read(out/"seal.json")
    rows=[]
    for cat,meta in spec.items():
        for k in shots:
            for s in SEEDS:
                p=out/f"{cat}_k{k}_s{s}.npz"
                assert core.sha(p)==sealed["files"][p.name]
                with np.load(p) as z:
                    ids=z["ids"].tolist()
                    assert ids==meta["test"]
                    vals={m:z[m] for m in z.files if m!="ids"}
                y=np.array([data[n][0] for n in ids],dtype=bool)
                pos,neg=int(y.sum()),int((~y).sum())
                curves={}
                for m,v in vals.items():
                    fpr,tpr,_=roc_curve(y,v,drop_intermediate=False)
                    curves[m]=dict(zip(np.rint(fpr*neg).astype(int),np.rint(tpr*pos).astype(int),strict=True))
                # The decision model's quantized, tied probabilities can skip FP counts.
                # Match each contrast separately so ablation-only ties do not move the primary operating point.
                for other in [m for m in vals if m!="hicrop_semantic"]:
                    pair=["hicrop_semantic",other]
                    fp=max(n for n in set(curves[pair[0]])&set(curves[pair[1]]) if n<=int(.05*neg))
                    for m in pair:
                        pp,rr,_=precision_recall_curve(y,vals[m])
                        rows.append(dict(dataset=ds,category=cat,k=k,seed=s,comparison=other,method=m,
                            image_auroc=float(roc_auc_score(y,vals[m])),image_ap=float(average_precision_score(y,vals[m])),
                            image_f1_max=float(np.max(np.divide(2*pp*rr,pp+rr,out=np.zeros_like(pp),where=pp+rr>0))),
                            matched_recall=curves[m][fp]/pos,matched_fpr=fp/neg,fp=fp,tp=int(curves[m][fp]),pos=pos,neg=neg))
    csv_out(out/"per_class_seed.csv",rows)
    seeds=aggregate(rows,("dataset","k","comparison","method","seed"),METRICS)
    csv_out(out/"per_seed.csv",seeds)
    summary=aggregate(seeds,("dataset","k","comparison","method"),METRICS)
    for r in summary:
        g=[x for x in seeds if all(x[k]==r[k] for k in ("k","comparison","method"))]
        r["draws"]=len(g)
        r.update({m+"_sd":float(np.std([v[m] for v in g],ddof=1)) if len(g)>1 else None for m in METRICS})
    csv_out(out/"summary.csv",summary)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=["visa","mvtec"])
    p.add_argument("--shots",type=int,nargs="+",required=True)
    a=p.parse_args()
    dest=produce(a.dataset,a.shots)
    evaluate(dest,a.dataset,a.shots)
