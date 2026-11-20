"""Draw score-independent macaroni2 examples, including normals, from sealed seed-0 outputs."""
import hashlib
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import cv2
import numpy as np
from PIL import Image, ImageDraw
from produce import core, DATA, legacy, ROOT

cls = "macaroni2"
grid = ROOT / "main"
manifest = core.read(legacy.MF)["classes"][cls]
seal = core.read(grid/"seal.json")
assert core.sha(grid/cls/"complete.json") == seal["classes"][cls]
index = core.read(grid/cls/"complete.json")
rows = {r["image"]: r for r in core.read(legacy.BASE/"course_runtime/full_manifest.json")["samples"]}
def read_maps(name):
    path=grid/cls/(legacy.key(name)+".npz")
    assert core.sha(path)==index["hashes"][name]
    with np.load(path) as z:
        return core.render_whole(z["whole"][0]),core.stitch(z["crop"][0],tuple(z["wh"]),z["keep"])
normal_cal = manifest["seeds"]["0"]["1"]["calibration"]
scale = float(np.quantile(np.stack([mp[::8,::8] for name in normal_cal for mp in read_maps(name)]),.995))
n = 200
out=Image.new("RGB",(n*4,n*4+112),"white")
draw=ImageDraw.Draw(out)
for j, title in enumerate(["Query","GT outline","Whole (v3)","HiCrop (v3)"]):
    draw.text((j*n+4,4),title,fill="black")
examples=[]
for label in (0,1):
    pool=sorted((i for i in manifest["test"] if rows[i]["label"]==label),key=lambda s: hashlib.sha256(s.encode()).digest())
    examples+=pool[:2]
for i, name in enumerate(examples):
    y=25+i*(n+19)
    rgb=np.array(Image.open(DATA/name).convert("RGB").resize((448,448)))
    row=rows[name]
    gt=rgb.copy()
    if row["label"]:
        mask=np.array(Image.open(DATA/row["mask"]).convert("L").resize((448,448),Image.Resampling.NEAREST))
        contours=cv2.findContours((mask>0).astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(gt,contours,-1,(255,30,60),3)
    tiles=[rgb,gt]
    for mp in read_maps(name):
        heat=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(mp/scale,0,1)*255),cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
        tiles.append(cv2.addWeighted(rgb,.30,heat,.70,0))
    for j,tile in enumerate(tiles):
        out.paste(Image.fromarray(tile).resize((n,n)),(j*n,y))
    draw.text((4,y+n),("anomalous" if row["label"] else "normal")+"  "+Path(name).name,fill="black")
out.save(ROOT/"macaroni2_seed0.jpg",quality=92)
core.save(ROOT/"examples.json",dict(ids=examples, seed=0, common_color_limit=scale, palette="inferno",seal_sha=core.sha(grid/"seal.json")))
