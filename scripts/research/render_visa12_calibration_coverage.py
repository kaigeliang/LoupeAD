"""Compare selected calibration and held-out normal RGB/heatmap panels."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_macaroni2_hotspots import MAP_KEYS, paint_page
from audit_visa12_hifusion_support import selected_maps
from evaluate_visa12_hifusion import ARCHIVE_SCORE_SHA, added_group, archive_group
from run_visa12_hifusion import SEEDS, load_protocol


def rgb(core, root, image, samples):
    path = root/image
    assert samples[image]["label"] == 0 and core.sha(path) == samples[image]["image_audit"]["sha256"]
    with Image.open(path) as src:
        return np.asarray(src.convert("RGB").resize((448, 448), Image.Resampling.BILINEAR))


def paint_comparison(path, items, title, category):
    intermediate = path.with_suffix(".png")
    paint_page(intermediate, items, title)
    with Image.open(intermediate) as original:
        canvas = original.copy()
    intermediate.unlink()
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, canvas.height-32, canvas.width, canvas.height), fill="#131923")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    draw.text((18, canvas.height-27), f"VisA {category} normals | Frozen calibration-based pixel thresholds",
              font=font, fill="#a8b4c3")
    canvas.save(path, optimize=True, quality=91)


def contact_sheet(path, images, loader):
    side, gutter, cols, h = 176, 10, 10, 44
    canvas = Image.new("RGB", (cols*(side+gutter)+gutter, 5*(side+28)+h), "#131923")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    draw.text((gutter, 12), "Macaroni2 | 50 sealed threshold-calibration RGB images, sorted by ID",
              font=font, fill="white")
    for j, im in enumerate(sorted(images)):
        x, y = gutter+(j%cols)*(side+gutter), h+(j//cols)*(side+28)
        arr = Image.fromarray(loader(im)).resize((side, side), Image.Resampling.LANCZOS)
        canvas.paste(arr, (x,y))
        draw.text((x, y+side+2), Path(im).name, font=font, fill="white")
    canvas.save(path, optimize=True, quality=88)


def main(args):
    core, full, old, specs = load_protocol(args.frozen, args.manifest, args.archive_manifest)
    categories = ("chewinggum", "candle") if args.cohort == "original" else ("macaroni2", "pcb1")
    root = args.source
    original = args.cohort == "original"
    sealpath = root / ("score_receipt.json" if original else "run_receipt.json")
    seal = core.read(sealpath)
    previous = core.read(args.previous/"receipt.json")
    cuts_path = args.previous/args.cohort/"thresholds.json"
    assert core.sha(cuts_path) == previous["threshold_sha256_before_test"][args.cohort]
    cuts = core.read(cuts_path)
    assert cuts["map_receipt_sha256"] == core.sha(sealpath)
    assert not original or core.sha(sealpath) == ARCHIVE_SCORE_SHA
    coverage = core.read(args.coverage)["classes"]
    samples = {s["image"]:s for s in full["samples"]}
    rgb_root = root / ("assets/rgb" if original else "rgb")
    args.output.mkdir()
    loader = archive_group if original else added_group
    for category in categories:
        spec = specs[category]
        lookup = {im:i for i,im in enumerate(spec["normal_fit"]+spec["normal_threshold"]+spec["test"])}
        d = coverage[category]
        cut = {x["seed"]:x for x in cuts["rows"] if x["category"]==category}
        chosen = {}
        for split in ("calibration", "test"):
            k = (5 if split == "calibration" else 3) if category == "macaroni2" else 2
            for j,item in enumerate(d["top5"][split][:k],1):
                chosen[item["image"]] = f"{split} rank {j}"
        images = {im: rgb(core,rgb_root,im,samples) for im in chosen}
        ratios = {im:{} for im in chosen}
        active = {im:{} for im in chosen}
        for seed in SEEDS:
            raw, ids, params, _, digest = loader(core, root, seal, category, seed, spec)
            assert digest==cut[seed]["group_receipt_sha256"]
            for im in chosen:
                for arm,m in selected_maps(raw[ids[lookup[im]]], params["scales"]).items():
                    x = m.astype(np.float64)
                    threshold = cut[seed]["cutoffs"][arm]
                    ratios[im][arm,seed] = x/threshold
                    active[im][arm,seed] = x>threshold
        items = [(images[im],ratios[im],active[im],dict(image=im,selection=tag)) for im,tag in chosen.items()]
        for item in items:
            assert set(item[1])==set(MAP_KEYS)
        if category=="macaroni2":
            paint_comparison(args.output/f"{category}_calibration.jpg",items[:5],"Macaroni2 | Highest calibration normal responses",category)
            paint_comparison(args.output/f"{category}_test.jpg",items[5:],"Macaroni2 | Highest held-out normal responses",category)
            contact_sheet(args.output/f"{category}_calibration_rgb.jpg",spec["normal_threshold"],
                          lambda im:rgb(core,rgb_root,im,samples))
        else:
            paint_comparison(args.output/f"{category}_comparison.jpg",items,
                       f"{category.capitalize()} | Calibration and held-out normal responses",category)
        print(f"RENDERED {category}",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort",choices=("original","added"),required=True)
    for arg in ("frozen","manifest","archive-manifest","source","previous","coverage","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    main(p.parse_args())
