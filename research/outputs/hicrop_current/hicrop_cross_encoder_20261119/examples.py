"""Illustrate the median mask coverage within four named categories at a fixed draw."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from run import HERE, BASE, core, legacy, dataset

SIDE = 224
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)


def cell(ds, category):
    spec, root, _, _ = dataset(ds)
    if ds == "visa":
        rows = {r["image"]: r for r in core.read(legacy.BASE / "course_runtime/full_manifest.json")["samples"]}
        folders = [BASE / "hicrop_dinov3_k1_20261119/main", BASE / "hicrop_v3_layer_control_k1_20261119/main"]
    else:
        rows = core.read(HERE / "mvtec/ground_truth.json")
        folders = [HERE / ds / "v3"]
    items = []
    for name in spec[category]["test"]:
        if not rows[name]["label"]:
            continue
        with Image.open(root / rows[name]["mask"]) as im:
            gt = np.array(im.convert("L").resize((448,448), Image.Resampling.NEAREST)) > 0
        with np.load(folders[0] / category / (legacy.key(name)+".npz")) as z:
            keep = cv2.resize(z["keep"].astype("uint8"), (448,448), interpolation=cv2.INTER_NEAREST)
        if gt.any():
            items.append((float(keep[gt].mean()), name))
    fraction, name = sorted(items)[len(items)//2]
    with Image.open(root / name) as im:
        rgb = np.array(im.convert("RGB").resize((448,448), Image.Resampling.BILINEAR))
    with Image.open(root / rows[name]["mask"]) as im:
        gt = np.array(im.convert("L").resize((448,448),Image.Resampling.NEAREST)) > 0
    taps = []
    for folder in folders:
        path=folder / category / (legacy.key(name)+".npz")
        assert core.sha(path)==core.read(folder / category / "complete.json")["hashes"][name]
        with np.load(path) as z:
            assert z["image"].item()==name
            taps.extend([z["crop"][0]] if ds=="visa" else list(z["grids"][0,0]))
            wh, keep = z["wh"], z["keep"]
    masked, full = [np.mean([core.stitch(g,wh,support) for g in taps], axis=0)
                    for support in (keep, np.ones_like(keep))]
    vmax = max(float(masked.max()), float(full.max()), 1e-8)
    maps = [cv2.cvtColor(cv2.applyColorMap(np.uint8(m/vmax*255),cv2.COLORMAP_INFERNO),
                         cv2.COLOR_BGR2RGB) for m in (masked,full)]
    outlined=rgb.copy()
    contours,_=cv2.findContours(gt.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outlined,contours,-1,(0,250,255),3)
    support=cv2.resize(keep.astype("uint8"),(448,448),interpolation=cv2.INTER_NEAREST)
    foreground=np.where(support[:,:,None],rgb,np.uint8(rgb*.16))
    return [outlined,foreground,*maps], dict(dataset=ds,category=category,image=name,retained=fraction)


if __name__=="__main__":
    classes=[("visa","candle"),("visa","pcb1"),("mvtec","leather"),("mvtec","tile")]
    canvas=Image.new("RGB",(4*SIDE,len(classes)*(SIDE+30)+32),"white")
    draw=ImageDraw.Draw(canvas)
    for i,label in enumerate(("RGB + defect outline","PCA foreground","Masked heatmap","Full-image heatmap")):
        draw.text((i*SIDE+5,6),label,fill="black",font=font)
    records=[]
    for j,(ds,c) in enumerate(classes):
        imgs,record=cell(ds,c)
        y=32+j*(SIDE+30)
        draw.text((5,y+5),f"{ds} / {c}     Defect pixels retained: {100*record['retained']:.1f}%",fill="black",font=font)
        for i,img in enumerate(imgs):
            canvas.paste(Image.fromarray(img).resize((SIDE,SIDE),Image.Resampling.LANCZOS),(i*SIDE,y+30))
        records.append(record)
    canvas.save(HERE/"support_examples.jpg",quality=90)
    core.save(HERE/"support_examples.json",records)
