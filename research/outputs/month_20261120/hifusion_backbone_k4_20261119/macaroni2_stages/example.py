"""Visualize the middle seed-0 case by change in native crop defect rank."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
BASE=HERE.parent.parent
sys.path.insert(0,str(BASE/"p3_native_crop6_v1_20261023"))
import pilot_core as core

rows=list(csv.DictReader((HERE/"per_image.csv").open()))
by={m:{r["image"]:float(r["native_crop"]) for r in rows if r["model"]==m and r["seed"]=="0" and r["stage"]=="fusion_masked" and r["label"]=="True"} for m in ("v2","v3")}
diff={im:by["v3"][im]-by["v2"][im] for im in by["v2"]}
median=np.median(list(diff.values()))
im=min(diff,key=lambda k:(abs(diff[k]-median),k))
base=BASE/"hiad_course_20261117"
row=next(r for r in core.read(base/"course_runtime/full_manifest.json")["samples"] if r["image"]==im)
with Image.open(base/"data"/im) as f: rgb=np.array(f.convert("RGB").resize((448,448),Image.Resampling.BILINEAR))
with Image.open(base/"data"/row["mask"]) as f: gt=np.asarray(f.convert("L").resize((448,448),Image.Resampling.NEAREST))>0
ys,xs=np.where(gt)
fig,axs=plt.subplots(2,5,figsize=(14,6.25))
for j,m in enumerate(("v2","v3")):
    with np.load(HERE/(m+"_raw.npz")) as z:
        i=z["ids"].tolist().index(im)
        w,c,k,wh=z["whole"][i,0],z["crop"][i,0],z["keep"][i],tuple(z["wh"][i])
    wu=core.render_whole(w)
    cu=core.stitch(c,wh,np.ones_like(k))
    cm=core.stitch(c,wh,k)
    final=(core.render_whole(w*k)+cm)*.5
    vals=np.stack([wu,cu,cm,final])
    vmax=float(np.quantile(vals,.997))
    axs[j,0].imshow(rgb)
    for ax,mp in zip(axs[j,1:],vals):
        ax.imshow(mp,vmin=0,vmax=vmax,cmap="inferno",interpolation="nearest")
    for ax in axs[j]:
        ax.add_patch(Rectangle((xs.min()-5,ys.min()-5),np.ptp(xs)+11,np.ptp(ys)+11,fill=False,edgecolor="#46f7ff",linewidth=1.1))
        ax.set_xticks([]);ax.set_yticks([])
    axs[j,0].set_ylabel("DINOv2-S" if j==0 else "DINOv3-B",fontsize=13,fontweight="bold")
for ax,title in zip(axs[0],["Source & defect","Whole before mask","Crops before mask","Crops after mask","Final fusion"]):
    ax.set_title(title,fontsize=12)
fig.suptitle(f"Macaroni2  /  {Path(im).name}  /  reference seed 0",x=.045,ha="left",fontsize=17)
fig.text(.045,.032,"Cyan box encloses the annotated defect. Colors share one scale across each row (0 to its pooled 99.7th percentile).",fontsize=10)
fig.subplots_adjust(left=.045,right=.99,top=.89,bottom=.085,wspace=.05,hspace=.07)
fig.savefig(HERE/"example.png",dpi=135)
print(im,median,diff[im])
