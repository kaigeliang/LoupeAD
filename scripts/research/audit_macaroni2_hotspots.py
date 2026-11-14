"""Overlay locked Hi/Lo hotspot masks on matched macaroni2 normal RGB."""
import argparse
from collections import defaultdict
import gzip
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit_visa12_hifusion_support import ARMS, selected_maps
from evaluate_visa12_hifusion import added_group
from run_visa12_hifusion import SEEDS, load_protocol

CATEGORY = "macaroni2"
SIDE = 252
CYAN, ORANGE = (38, 211, 250), (255, 148, 45)
MAP_KEYS = [(a, s) for a in ARMS for s in SEEDS]


def pairing(x, y):
    nx, ny = int(x.sum()), int(y.sum())
    overlap = int(np.count_nonzero(x & y))
    return dict(iou=overlap / (nx + ny - overlap) if nx and ny else None,
                overlap_of_smaller=overlap / min(nx, ny) if nx and ny else None)


def top_mask(m):
    pick = np.argpartition(m.ravel(), -2007)[-2007:]
    mask = np.zeros(m.size, dtype=bool)
    mask[pick] = True
    return mask.reshape(m.shape)


def describe_masks(maps, active, ratios):
    arm_pairs = [(a, b) for a, b in combinations(MAP_KEYS, 2) if a[1] == b[1]]
    seed_pairs = [(a, b) for a, b in combinations(MAP_KEYS, 2) if a[0] == b[0]]
    top = {key: top_mask(m) for key, m in maps.items()}
    result = {}
    for name, pairs in (("hi_lo", arm_pairs), ("hi_seeds", [p for p in seed_pairs if p[0][0] == ARMS[0]]),
                        ("lo_seeds", [p for p in seed_pairs if p[0][0] == ARMS[1]])):
        result[name] = [
            dict(keys=[list(a), list(b)], locked=pairing(active[a], active[b]), top1=pairing(top[a], top[b]),
                 peak_distance_px=float(np.linalg.norm(np.subtract(
                    np.unravel_index(maps[a].argmax(), maps[a].shape),
                    np.unravel_index(maps[b].argmax(), maps[b].shape)))))
            for a, b in pairs
        ]
    centers = {}
    for k, m in maps.items():
        y, x = np.unravel_index(m.argmax(), m.shape)
        _, _, boxes, _ = cv2.connectedComponentsWithStats(active[k].astype(np.uint8))
        largest = boxes[1:][np.argmax(boxes[1:, 4])].tolist() if len(boxes) > 1 else None
        centers[f"{k[0]}_s{k[1]}"] = dict(peak_xy=[int(x), int(y)], peak_over_cutoff=float(ratios[k].max()),
                                          largest_component_xywh_area=largest)
    result["peaks"] = centers
    persistent = {a: np.sum([active[a, s] for s in SEEDS], axis=0) >= 2 for a in ARMS}
    result["persistent_hi_lo"] = pairing(*persistent.values())
    result["all_six_intersection_pixels"] = int(np.logical_and.reduce(list(active.values())).sum())
    return result


def overlay(rgb, ratio, active, tint):
    # Show near-threshold signal on the same scale in every panel.
    alpha = np.clip((ratio - .82) / .38, 0, 1.)[..., None] * .78
    out = np.rint(rgb * (1 - alpha) + np.asarray(tint) * alpha).astype(np.uint8)
    contours, _ = cv2.findContours(active.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 235), 2, cv2.LINE_AA)
    y, x = np.unravel_index(ratio.argmax(), ratio.shape)
    cv2.drawMarker(out, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
    return out


def paint_page(path, items, title):
    gap, left, header, footer, row_h = 8, 18, 109, 35, SIDE + 55
    width = 2 * left + 7 * SIDE + gap * 6
    canvas = Image.new("RGB", (width, header + len(items) * row_h + footer), "#131923")
    draw = ImageDraw.Draw(canvas)
    fonts = {}
    for name, weight, size in (("title", "Bold", 27), ("head", "Bold", 18), ("text", "Regular", 15)):
        font_dir = Path("/usr/share/fonts/truetype/dejavu")
        filename = "DejaVuSans-Bold.ttf" if weight == "Bold" else "DejaVuSans.ttf"
        fonts[name] = ImageFont.truetype(str(font_dir / filename), size)
    draw.text((left, 14), title, font=fonts["title"], fill="white")
    draw.text((left, 52), "Color starts at 0.82× threshold and saturates at 1.20×. White outlines mark > threshold; + marks the peak.",
              font=fonts["text"], fill="#c0cad5")
    columns = [("RGB", "#dde5ec"), *[(f"{'Hi' if a == ARMS[0] else 'Lo'}  •  seed {s}",
                                     CYAN if a == ARMS[0] else ORANGE) for a, s in MAP_KEYS]]
    for i, (label, tint) in enumerate(columns):
        draw.text((left+i*(SIDE+gap), 80), label, font=fonts["head"], fill=tint)
    for j, item in enumerate(items):
        rgb, ratios, masks, rec = item
        y = header + j * row_h
        name = Path(rec["image"]).name
        draw.text((left, y), f"{name}  {rec['selection']}", font=fonts["text"], fill="white")
        images = [rgb]
        for k in MAP_KEYS:
            images.append(overlay(rgb, ratios[k], masks[k], CYAN if k[0] == ARMS[0] else ORANGE))
        for i, array in enumerate(images):
            x = left + i * (SIDE + gap)
            canvas.paste(Image.fromarray(array).resize((SIDE, SIDE), Image.Resampling.LANCZOS), (x, y + 24))
            if i:
                k = MAP_KEYS[i-1]
                draw.text((x, y + SIDE + 27), f"{int(masks[k].sum()):,} FP pixels", font=fonts["text"], fill="#c0cad5")
    draw.text((left, canvas.height - 27), "All images: VisA macaroni2 test normals • frozen normal-calibrated pixel thresholds",
              font=fonts["text"], fill="#a8b4c3")
    canvas.save(path, optimize=True)


def summarize(rows):
    result = {}
    for kind in ("hi_lo", "hi_seeds", "lo_seeds", "persistent_hi_lo"):
        all_locked, all_top = [], []
        for r in rows:
            if kind == "persistent_hi_lo":
                all_locked.append(r[kind]["iou"])
            else:
                for pair in r[kind]:
                    all_locked.append(pair["locked"]["iou"])
                    all_top.append(pair["top1"]["iou"])
        valid = [v for v in all_locked if v is not None]
        result[kind] = dict(comparisons=len(all_locked), both_nonempty=len(valid),
                            locked_iou_median=median(valid) if valid else None,
                            locked_nonintersecting=sum(v == 0 for v in valid),
                            top1_iou_median=median(all_top) if all_top else None)
    return result


def main(args):
    core, full, _, specs = load_protocol(args.frozen, args.manifest, args.archive_manifest)
    prev = core.read(args.previous/"receipt.json")
    cutoffs = args.previous/"added/thresholds.json"
    testfile = args.previous/"added/test.json.gz"
    for path in (cutoffs, testfile):
        assert core.sha(path) == prev["artifacts"][f"added/{path.name}"]
    with gzip.open(testfile, "rt") as f:
        tests = json.load(f)
    assert tests["threshold_sha256"] == core.sha(cutoffs)
    assert core.sha(args.source/"run_receipt.json") == tests["map_receipt_sha256"]
    seal = core.read(args.source/"run_receipt.json")
    cuts = {r["seed"]: r for r in core.read(cutoffs)["rows"] if r["category"] == CATEGORY}
    tests = {r["seed"]: r for r in tests["rows"] if r["category"] == CATEGORY}
    spec = specs[CATEGORY]
    ids = tests[17]["normal_ids"]
    assert len(ids) == 100 and all(r["normal_ids"] == ids for r in tests.values())
    index = {im: i for i, im in enumerate(spec["test"])}
    sample = {s["image"]: s for s in full["samples"] if s["class_name"] == CATEGORY}
    receipts = {}
    groups = {}
    for seed in SEEDS:
        raw, ix, params, _, receipt = added_group(core, args.source, seal, CATEGORY, seed, spec)
        groups[seed] = raw, ix, params["scales"]
        receipts[seed] = receipt
        assert receipt == cuts[seed]["group_receipt_sha256"]
    counts = {im: {a: [tests[s]["normal_fp_pixels"][a][j] for s in SEEDS] for a in ARMS}
              for j, im in enumerate(ids)}
    total = {im: sum(sum(v) for v in cell.values()) for im, cell in counts.items()}
    ranking = sorted(ids, key=lambda im: (-total[im], im))
    selected = {im: f"rank {j}" for j, im in enumerate(ranking[:5], 1)}
    low_active = min((im for im in ids if all(v > 0 for x in counts[im].values() for v in x)),
                     key=lambda im: (total[im], im))
    tiny = min((im for im in ids if total[im] > 0), key=lambda im: (total[im], im))
    zero = min(im for im in ids if total[im] == 0)
    selected.update({low_active: "low all-six active", tiny: "smallest nonzero", zero: "zero all six"})
    args.output.mkdir()
    rows, panels = [], {}
    for im in ids:
        assert sample[im]["role"] == "test" and sample[im]["label"] == 0
        maps, ratios, active = {}, {}, {}
        for s, (raw, ix, scales) in groups.items():
            for a, m in selected_maps(raw[ix[100+index[im]]], scales).items():
                maps[a, s] = m
                ratios[a, s] = m.astype(np.float64) / cuts[s]["cutoffs"][a]
                active[a, s] = m.astype(np.float64) > cuts[s]["cutoffs"][a]
                assert int(active[a, s].sum()) == counts[im][a][SEEDS.index(s)]
        row = dict(image=im, counts=counts[im], total=total[im], selection=selected.get(im),
                   **describe_masks(maps, active, ratios))
        rows.append(row)
        if im in selected:
            path = args.source/"rgb"/im
            assert core.sha(path) == sample[im]["image_audit"]["sha256"]
            with Image.open(path) as src:
                rgb = np.asarray(src.convert("RGB").resize((448, 448), Image.Resampling.BILINEAR))
            panels[im] = (rgb, ratios, active, row)
    chosen = [panels[im] for im in selected]
    paint_page(args.output/"macaroni2_top_hotspots.jpg", chosen[:5], "Macaroni2  |  Five highest false-positive normal images")
    paint_page(args.output/"macaroni2_controls.jpg", chosen[5:], "Macaroni2  |  Low and zero false-positive normal controls")
    out = dict(rows=rows, selection=selected, all_normals=summarize(rows),
               top_five=summarize([x[3] for x in chosen[:5]]),
               top_five_fp_share=sum(total[im] for im in ranking[:5])/sum(total.values()),
               fixed_threshold_sha256=core.sha(cutoffs), test_sha256=core.sha(testfile),
               score_group_sha256=receipts, source_sha256=core.sha(Path(__file__)),
               new_model_forwards=0, training_updates=0)
    core.save(args.output/"hotspots.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "manifest", "archive-manifest", "source", "previous", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    main(p.parse_args())
