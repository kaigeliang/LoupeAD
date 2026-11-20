"""Describe the sealed localization output for each labeled MVTec defect subtype."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from evaluate import csv_out, truth
from public_mvtec_score import ROOT
from score import HERE, core


def run(category):
    cv2.setNumThreads(1)
    dest = HERE / "diagnostics/localization_public_k1s42"
    dest.mkdir(parents=True, exist_ok=True)
    base = ROOT / "predictions" / category
    seal = core.read(ROOT / "metrics/seal.json")[category]
    assert core.sha(base / "complete.json") == seal
    rec = core.read(base / "complete.json")
    assert all(core.sha(base / n) == h for n, h in rec["files"].items())
    pos = next(j for j, c in enumerate(rec["cells"]) if (c["k"], c["seed"]) == (1, 42))
    with np.load(base / "scores.npz") as z:
        ids, methods = z["ids"].tolist(), z["methods"].tolist()
        image_scores = z["scores"][:, pos, methods.index("hicrop")]
    heat = np.load(base / "heat.npy", mmap_mode="r")[:, pos, 2]
    rgb, labels = truth("mvtec")
    masks = []
    for n in ids:
        gt = np.zeros((448, 448), np.uint8)
        if labels[n][0]:
            _, path, check = labels[n]
            assert core.sha(rgb / path) == check
            with Image.open(rgb / path) as im:
                gt[:] = np.asarray(im.convert("L").resize((448, 448), Image.Resampling.NEAREST)) > 0
        masks.append(gt)
    background = np.concatenate([m[g == 0] for m, g in zip(heat, masks, strict=True)])
    cut = np.quantile(background, .95, method="higher")
    realized = np.mean(background >= cut)
    del background
    rows = []
    for i, (n, h, gt) in enumerate(zip(ids, heat, masks, strict=True)):
        count, components, stats, _ = cv2.connectedComponentsWithStats(gt, connectivity=8)
        hits = np.bincount(components[h >= cut], minlength=count)[1:]
        coverage = hits / stats[1:, cv2.CC_STAT_AREA]
        rows.append(dict(category=category, path=n, defect_type=Path(n).parent.name,
                         image_score=float(image_scores[i]), n_regions=count-1,
                         region_sum=float(coverage.sum()), mean_region_recall=float(coverage.mean()) if len(coverage) else "",
                         peak_hits=int(bool(gt.flat[np.argmax(h)])), heat_max=float(h.max())))
    csv_out(dest / (category + ".csv"), rows)
    group_rows, exemplars = [], []
    for label in sorted({r["defect_type"] for r in rows}, key=lambda x: (x != "good", x)):
        group = [r for r in rows if r["defect_type"] == label]
        regions = sum(r["n_regions"] for r in group)
        metric = "image_score" if label == "good" else "mean_region_recall"
        idx = sorted(group, key=lambda r: (r[metric], r["path"]))
        selection = [idx[(len(idx)-1)//2], idx[-1]] if label == "good" else [idx[(len(idx)-1)//2]]
        exemplars.extend(selection)
        group_rows.append(dict(defect_type=label, images=len(group), regions=regions,
                               mean_region_recall=sum(r["region_sum"] for r in group)/regions if regions else None,
                               peak_hit_fraction=sum(r["peak_hits"] for r in group)/len(group) if regions else None))
    width, height = 206, 166
    sheet = Image.new("RGB", (width*4, (height+25)*len(exemplars)+24), "white")
    draw = ImageDraw.Draw(sheet)
    for j, title in enumerate(("normal support", "test image", "HiCrop heat", "mask boundary")):
        draw.text((j*width+6, 3), title, fill="black")
    ref = rec["cells"][pos]["references"][0]
    limits = np.percentile(heat, [2, 99.8])
    for row, r in enumerate(exemplars):
        i = ids.index(r["path"])
        def thumbnail(n):
            with Image.open(rgb / n) as im:
                return np.asarray(im.convert("RGB").resize((width, height), Image.Resampling.BILINEAR))
        sample = thumbnail(r["path"])
        field = cv2.resize(heat[i], (width, height))
        norm = np.uint8(255*np.clip((field-limits[0])/(limits[1]-limits[0]), 0, 1))
        overlay = cv2.addWeighted(sample, .45, cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)[:,:,::-1], .55, 0)
        edge = sample.copy()
        outline = cv2.resize(masks[i], (width, height), interpolation=cv2.INTER_NEAREST)
        contours = cv2.findContours(outline, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(edge, contours, -1, (255,30,240), 2)
        y = 24 + row*(height+25)
        for j, data in enumerate((thumbnail(ref), sample, overlay, edge)):
            sheet.paste(Image.fromarray(data), (j*width, y))
        cap = f"{r['defect_type']}  {Path(r['path']).name}"
        if r["n_regions"]:
            cap += f"     region recall {100*r['mean_region_recall']:.1f}%"
        draw.text((6, y+height+2),cap,fill="black")
    sheet.save(dest / (category + ".jpg"), quality=90)
    core.save(dest / (category + ".json"), dict(reference=ref, class_fpr=float(realized), threshold=float(cut),
              groups=group_rows, images=len(rows), seed=42, k=1, prediction=seal, source=core.sha(__file__),
              exemplars=[r["path"] for r in exemplars], rows=core.sha(dest / (category + ".csv"))))


if __name__ == "__main__":
    for c in ("transistor", "cable"):
        run(c)
