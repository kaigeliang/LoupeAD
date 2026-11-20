"""Print a sealed dataset's Pixel AP effects while the other dataset is still running."""
import argparse
import numpy as np
import summarize as s


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("dataset",choices=["visa","mvtec"])
    d=ap.parse_args().dataset
    p=s.V/"course_manifest.json" if d=="visa" else s.M/"manifest.json"
    result,_,_=s.imports(d,p)
    classes=sorted(s.read(p)["classes"])
    boot=np.random.default_rng(20261120).integers(len(classes),size=(10000,len(classes)))
    z={(r["k"],r["category"],r["seed"],r["geometry"],r["rule"]):r["pixel_ap"] for r in result}
    assert len(z)==len(classes)*48
    for k in s.KS:
        v=np.array([[np.mean([100*(z[k,c,j,"crop",r]-z[k,c,j,"w840",r]) for j in s.SEEDS])
                     for c in classes] for r in s.RULES])
        v=np.r_[v,v[1:2]-v[0:1]]
        pairs=np.c_[v.mean(axis=1),np.quantile(v[:,boot].mean(axis=2),[.025,.975],axis=1).T]
        print(d,k,np.round(pairs,3).tolist())


if __name__=="__main__":
    main()
