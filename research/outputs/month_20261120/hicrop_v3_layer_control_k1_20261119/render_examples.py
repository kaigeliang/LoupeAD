"""Compare layers on the four macaroni2 images selected in the previous run."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from produce import core, ROOT, DATA, legacy

prior = ROOT.parent / "hicrop_dinov3_k1_20261119"
archives = [prior/"main",ROOT/"main"]
cls = "macaroni2"
selected = core.read(prior/"examples.json")
assert selected["seal_sha"] == core.sha(archives[0]/"seal.json") and selected["seed"] == 0
indices=[]
for base in archives:
    receipt = base/cls/"complete.json"
    assert core.sha(receipt) == core.read(base/"seal.json")["classes"][cls]
    indices.append(core.read(receipt))
class_spec = core.read(legacy.MF)["classes"][cls]
rows={r["image"]:r for r in core.read(legacy.BASE/"course_runtime/full_manifest.json")["samples"]}
def maps(name):
    hs=[]
    for base,index in zip(archives,indices):
        path=base/cls/(legacy.key(name)+".npz")
        assert core.sha(path)==index["hashes"][name]
        with np.load(path) as z:
            hs.append(core.stitch(z["crop"][0],tuple(z["wh"]),z["keep"]))
    return [*hs,(hs[0]+hs[1])*.5]
cal = class_spec["seeds"]["0"]["1"]["calibration"]
limits = np.quantile(np.stack([np.stack(maps(n))[:,::8,::8] for n in cal]),.995,axis=(0,2,3))
w = 230
h = 230
out=Image.new("RGB",(4*w,42+4*(h+25)+30),"white")
draw=ImageDraw.Draw(out)
font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",15)
for i,title in enumerate(("Query + GT outline","Last layer","Third-to-last layer","Mean of both maps")):
    draw.text((3+w*i,12),title,fill="black",font=font)
for i,name in enumerate(selected["ids"]):
    assert name in class_spec["test"]
    row=rows[name]
    rgb=np.array(Image.open(DATA/name).convert("RGB").resize((448,448)))
    query=rgb.copy()
    if row["label"]:
        path=DATA/row["mask"]
        assert core.sha(path)==row["mask_audit"]["sha256"]
        mask=np.array(Image.open(path).convert("L").resize((448,448),Image.Resampling.NEAREST))
        contours=cv2.findContours((mask>0).astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(query,contours,-1,(255,30,60),3)
    tiles=[query]
    for heat,cap in zip(maps(name),limits):
        colors=cv2.cvtColor(cv2.applyColorMap(np.uint8(255*np.clip(heat/cap,0,1)),cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
        tiles.append(cv2.addWeighted(rgb,.30,colors,.70,0))
    top=40+i*(h+25)
    for j,tile in enumerate(tiles):
        out.paste(Image.fromarray(tile).resize((w,h)),(j*w,top))
    draw.text((4,top+h+2),("Anomalous" if row["label"] else "Normal")+"  "+Path(name).name,fill="black",font=font)
draw.text((4,out.height-25),"Display limits use each map's 99.5th percentile on normal calibration images.",fill="black",font=font)
out.save(ROOT/"macaroni2_layer_comparison.jpg",quality=90)
