"""Display paired low-FPR disagreements and shared misses on the original VisA images."""
import hashlib
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from evaluate import RUNTIME, truth
from score import BASE,HERE,core,manifest


def ranks(v,normals):
    return np.searchsorted(np.sort(v[normals]),v,side="right")/int(normals.sum())


def examples(cat,k):
    meta=manifest("visa")[0][cat]
    ids=meta["seeds"]["0"][str(k)]["calibration"]+meta["test"]
    path=HERE/"metrics/prominence_visa"/f"{cat}_k{k}.npz"
    pm=core.read(path.parent/"seal.json")["cells"][path.name]["scores"]
    assert pm==core.sha(path)
    with np.load(path) as data:
        assert data["ids"].tolist()==ids
        ours=data["scores"][20:,0,data["fields"].tolist().index("guided_prominence")]
    home=BASE/"strong_baselines_20261118/gate_course/course_eval_seed0_v1"
    gate=home/"scores"/f"{cat}.npz"
    assert core.sha(gate)==core.read(home/"scores_sealed.json")["classes"][cat]["score_sha256"]
    with np.load(gate) as data:
        assert data["ids"].tolist()==ids
        ki=data["shots"].tolist().index(k)
        other=data["scores"][ki,20:]
        other_maps=data["maps"][ki,20:]
    heat=HERE/"boundaries/visa"/cat/f"k{k}"/"heat.npy"
    assert core.sha(heat)==core.read(heat.with_name("complete.json"))["heat"]
    maps=np.load(heat,mmap_mode="r")[:,0,2]
    rgb,labs=truth("visa")
    names=ids[20:]
    y=np.array([labs[n][0] for n in names],bool)
    neg=~y
    fp=int(.05*neg.sum())
    cuts=[float(np.sort(v[neg])[-1-fp]) for v in (ours,other)]
    o,p=ours>cuts[0],other>cuts[1]
    assert (o&neg).sum()==(p&neg).sum()==fp
    diff=ranks(ours,neg)-ranks(other,neg)
    choices=(("GATE hit; HiCrop miss",y&p&~o,-diff),("HiCrop hit; GATE miss",y&o&~p,diff),
             ("HiCrop false alarm",neg&o&~p,diff),("Both missed",y&~o&~p,-(ranks(ours,neg)+ranks(other,neg))))
    selected=[]
    for label,mask,sort in choices:
        available=np.flatnonzero(mask)
        if len(available)==0:continue
        i=int(available[np.argmax(sort[available])])
        n=names[i]
        with Image.open(rgb/n) as im:
            image=np.asarray(im.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
        gt=np.zeros((448,448),np.uint8)
        if y[i]:
            assert core.sha(rgb/labs[n][1])==labs[n][2]
            with Image.open(rgb/labs[n][1]) as im:
                gt=(np.asarray(im.convert("L").resize((448,448),Image.Resampling.NEAREST))>0).astype(np.uint8)
        selected.append(dict(label=label,n=n,rgb=image,gt=gt,hm=np.array(maps[i]),gate=other_maps[i],
                              evidence=dict(image=n,sha=core.sha(rgb/n),condition=label,annotation_pixels=int(gt.sum()),
                                            hicrop_score=float(ours[i]),gate_score=float(other[i]),hicrop_cut=cuts[0],
                                            gate_cut=cuts[1],fp=fp,neg=int(neg.sum()),diff_normal_percentile=float(diff[i]))))
    return selected


def main():
    dest=HERE/"checks"
    output=[]
    for cat,k in (("macaroni2",1),("candle",8)):
        rows=examples(cat,k)
        fig,axs=plt.subplots(len(rows),3,figsize=(7.0,2.25*len(rows)),constrained_layout=True)
        for j,field in enumerate(("RGB and annotation","HiCrop","GATE-AD")): axs[0,j].set_title(field,fontsize=10)
        for i,row in enumerate(rows):
            im=row["rgb"].copy()
            shape,_=cv2.findContours(row["gt"],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im,shape,-1,(0,255,255),2)
            axs[i,0].imshow(im)
            for j,m in enumerate((row["hm"],row["gate"]),1):
                axs[i,j].imshow(row["rgb"])
                hi=np.quantile(m,.999)
                axs[i,j].imshow(m,cmap="magma",alpha=.64,vmin=0,vmax=max(hi,1e-12))
            for ax in axs[i]: ax.set_xticks([]);ax.set_yticks([])
            axs[i,0].set_xlabel(row["label"]+" · "+Path(row["n"]).name,fontsize=8)
        fig.suptitle(f"{cat} · {k}-shot · seed 0",fontsize=12)
        fig.savefig(dest/f"errors_{cat}_k{k}.jpg",dpi=145,bbox_inches="tight")
        plt.close(fig)
        output.extend(dict(category=cat,shot=k,**r["evidence"]) for r in rows)
    core.save(dest/"error_examples.json",dict(samples=output,choice="largest normal-percentile disagreement within each condition; deepest shared miss",
                   display="each heatmap: black=0, upper limit=its 99.9th percentile; cyan=annotation",
                   source=core.sha(__file__)))


if __name__=="__main__":main()
