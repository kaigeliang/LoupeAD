"""Measure independent normal threshold operating points, without altering query rankings."""
import argparse
import math

import numpy as np

from evaluate import aggregate,csv_out,truth
from score import HERE,core,manifest


def main(ds):
    spec,_=manifest(ds)
    _,labels=truth(ds)
    base=HERE/"metrics"/f"prominence_{ds}"
    seal=core.read(base/"seal.json")
    assert core.read(base/"verified.json")["seal"]==core.sha(base/"seal.json")
    rows=[]
    for c,meta in spec.items():
        for k in (1,2,4,8):
            path=base/f"{c}_k{k}.npz"
            assert core.sha(path)==seal["cells"][path.name]["scores"]
            with np.load(path) as z:
                ids=z["ids"].tolist()
                assert ids[20:]==meta["test"]
                values=z["scores"][:,:,z["fields"].tolist().index("guided_prominence")]
            y=np.array([labels[n][0] for n in ids[20:]],bool)
            for s in (0,1,2):
                split=meta["seeds"][str(s)][str(k)]
                assert ids[:20]==split["calibration"] and not set(split["references"]).intersection(ids)
                cal=values[:20,s]
                q=math.ceil(.95*(len(cal)+1))
                for name,thresh in (("linear_q95",np.quantile(cal,.95)),("split_conformal_5pct",np.sort(cal)[q-1])):
                    alarms=values[20:,s]>thresh
                    rows.append(dict(dataset=ds,category=c,k=k,seed=s,threshold_rule=name,threshold=thresh,
                                    recall=float(alarms[y].mean()),fpr=float(alarms[~y].mean()),tp=int(alarms[y].sum()),
                                    fp=int(alarms[~y].sum()),pos=int(y.sum()),neg=int((~y).sum())))
    dest=HERE/"metrics"/f"calibration_{ds}"
    dest.mkdir(exist_ok=True)
    csv_out(dest/"per_class_seed.csv",rows)
    draws=aggregate(rows,("dataset","k","threshold_rule","seed"),("recall","fpr"))
    csv_out(dest/"per_seed.csv",draws)
    csv_out(dest/"summary.csv",aggregate(draws,("dataset","k","threshold_rule"),("recall","fpr")))
    core.save(dest/"verified.json",dict(cells=len(rows)//2,score_seal=core.sha(base/"seal.json"),
                     source=core.sha(__file__),summary=core.sha(dest/"summary.csv")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=("visa","mvtec"))
    main(p.parse_args().dataset)
