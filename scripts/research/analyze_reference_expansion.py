#!/usr/bin/env python3
"""Read-only spatial audit of a sealed PASS case bundle; never runs a model.

GT fractions allocate token scores geometrically, not causally. This is an
exposed-development diagnostic, not a new algorithm or an independent test.
"""
import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, label

TOL = 2e-5  # Numerical resolution / old-new near-ties, never a scientific gate.


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mean_weighted(x, w):
    return float(np.sum(x * w) / w.sum()) if w.sum() else None


def top_ids(x):
    # Fixed row-major tie-break; scores agree with partition even at boundary ties.
    return np.lexsort((np.arange(x.size), -x.ravel()))[:10]


def decompose(d4, d8, frac):
    x, y, f = d4.ravel(), d8.ravel(), frac.ravel()
    a, b = top_ids(d4), top_ids(d8)
    out = {"score4_rebuilt": float(x[a].mean()), "score8_rebuilt": float(y[b].mean()),
           "fixed_T4_change": float((y[a] - x[a]).mean()),
           "top_migration": float(y[b].mean() - y[a].mean()),
           "top_overlap": int(np.intersect1d(a, b).size),
           "T4_ids": a.tolist(), "T8_ids": b.tolist()}
    for name, w in (("gt_fraction", f), ("outside_fraction", 1 - f)):
        out[name + "_contribution4"] = float(np.mean(x[a] * w[a]))
        out[name + "_contribution8"] = float(np.mean(y[b] * w[b]))
        out[name + "_fixed_change"] = float(np.mean((y[a] - x[a]) * w[a]))
        out[name + "_migration"] = float(np.mean(y[b] * w[b]) - np.mean(y[a] * w[a]))
    out["decomposition_residual"] = (out["score8_rebuilt"] - out["score4_rebuilt"]
                                     - out["fixed_T4_change"] - out["top_migration"])
    if abs(out["decomposition_residual"]) > 1e-12:
        raise ValueError("Fixed-set / migration decomposition identity failed")
    for k in (4, 8):
        if abs(out[f"gt_fraction_contribution{k}"] + out[f"outside_fraction_contribution{k}"] - out[f"score{k}_rebuilt"]) > 1e-12:
            raise ValueError("GT / outside contribution identity failed")
    for k, z in ((4, x), (8, y)):
        zsort = np.sort(z)[::-1]
        out[f"top{k}_boundary_exact_tie"] = bool(zsort[9] == zsort[10])
    return out


def hits(m, g, threshold):
    return {"anyhit": bool(np.any((m > threshold) & g)),
            "coverage": float(np.mean(m[g] > threshold)) if g.any() else None}


def nearest_source(c, arrays, k, token):
    ref = int(arrays[f"winner{k}"].ravel()[token])
    idx = int(arrays["indices_by_ref"][ref, token])
    return {"reference_index": ref, "reference": c["references"][ref],
            "angle": c["angles"][idx // 1024], "patch_row": (idx % 1024) // 32,
            "patch_col": idx % 32, "distance": float(arrays["distances_by_ref"][ref, token])}


def validate(c, a):
    shapes = {**{n: (32, 32) for n in ("d4_pre", "d8_pre", "d4", "d8", "keep", "gt_frac32", "winner4", "winner8")},
              **{n: (448, 448) for n in ("map4", "map8", "gt448")},
              "rgb448": (448, 448, 3), "distances_by_ref": (8, 1024), "indices_by_ref": (8, 1024)}
    for n, s in shapes.items():
        if a[n].shape != s or not np.isfinite(a[n]).all():
            raise ValueError(f"{c['key']}: invalid shape / nonfinite {n}")
    types = {**{n: np.float32 for n in ("d4_pre", "d8_pre", "map4", "map8", "distances_by_ref")},
             **{n: np.float64 for n in ("d4", "d8", "gt_frac32")}, "rgb448": np.uint8,
             **{n: np.int64 for n in ("winner4", "winner8", "indices_by_ref")}}
    if any(a[n].dtype != t for n, t in types.items()):
        raise ValueError("Input dtype does not match frozen bundle schema")
    if a["gt_native"].ndim != 2 or len(c["references"]) != 8 or c["angles"] != list(range(0, 360, 45)):
        raise ValueError("Invalid native GT, references or rotation order")
    for n in ("gt448", "gt_native", "keep"):
        if a[n].dtype != np.bool_:
            raise ValueError(f"{n} must be bool")
    expected = cv2.resize(a["gt_native"].astype(np.float64), (32, 32), interpolation=cv2.INTER_AREA)
    if not np.allclose(a["gt_frac32"], expected, rtol=0, atol=1e-12):
        raise ValueError("gt_frac32 is not native GT INTER_AREA fraction")
    if not c["label"] and (a["gt448"].any() or a["gt_native"].any()):
        raise ValueError("Normal case has nonempty GT")
    if np.any((a["indices_by_ref"] < 0) | (a["indices_by_ref"] >= 8192)):
        raise ValueError("Invalid rotated-reference token index")
    for k in (4, 8):
        w = a[f"winner{k}"].ravel()
        ds = a["distances_by_ref"][:k]
        if not np.issubdtype(w.dtype, np.integer) or np.any((w < 0) | (w >= k)):
            raise ValueError("Invalid winner index")
        if not np.array_equal(ds.min(0).reshape(32, 32), a[f"d{k}_pre"]):
            raise ValueError("Per-reference distances disagree with pre-mask distance")
        if not np.array_equal(ds[w, np.arange(1024)], ds.min(0)):
            raise ValueError("Winner does not attain minimum distance")
        if not np.array_equal(np.where(a["keep"], a[f"d{k}_pre"], 0), a[f"d{k}"]):
            raise ValueError("Post-mask distance differs from fixed keep")


def case_metrics(c, a):
    validate(c, a)
    r = {n: c[n] for n in ("key", "image", "class_name", "seed", "label", "transition")}
    r.update({n: float(c[n]) for n in ("threshold4", "threshold8", "map_threshold4", "map_threshold8")})
    r.update(decompose(a["d4"], a["d8"], a["gt_frac32"]))
    f = a["gt_frac32"]
    r.update(gt_pixels448=int(a["gt448"].sum()), gt_pixels_native=int(a["gt_native"].sum()),
             gt_token_count=int((f > 0).sum()), gt_fraction_sum=float(f.sum()),
             gt448_fraction_sum=float(a["gt448"].sum() / 196),
             native_gt_lost_at448=bool(a["gt_native"].any() and not a["gt448"].any()),
             keep_gt_fraction=mean_weighted(a["keep"], f))
    for k in (4, 8):
        r[f"score{k}_historical"] = float(c[f"score{k}_historical"])
        r[f"score{k}_parity_error"] = abs(r[f"score{k}_rebuilt"] - r[f"score{k}_historical"])
        r[f"image_alarm{k}"] = bool(r[f"score{k}_rebuilt"] > c[f"threshold{k}"])
        for name, w in (("gt", f), ("outside", 1 - f)):
            for suffix in ("", "_pre"):
                r[f"{name}_mean{k}{suffix}"] = mean_weighted(a[f"d{k}{suffix}"], w)
        for j in (4, 8):
            r[f"image{k}_eta{j}_alarm"] = bool(r[f"score{k}_rebuilt"] > c[f"threshold{j}"])
            p = f"map{k}_eta{j}_"
            r.update({p + n: v for n, v in hits(a[f"map{k}"], a["gt448"], c[f"map_threshold{j}"]).items()})
            r[p + "positive_pixels"] = int((a[f"map{k}"] > c[f"map_threshold{j}"]).sum())
    r["score_change"] = r["score8_rebuilt"] - r["score4_rebuilt"]
    r["threshold_change"] = c["threshold8"] - c["threshold4"]
    r["margin_change"] = r["score_change"] - r["threshold_change"]
    for suffix in ("", "_pre"):
        change = a["d8" + suffix] - a["d4" + suffix]
        r["monotonic_max_increase" + suffix] = float(max(0, change.max()))
        r["monotonic_violations" + suffix] = int((change > TOL).sum())
    gt_drop = r["gt_mean4"] is not None and r["gt_mean4"] - r["gt_mean8"] > TOL
    out_drop = r["outside_mean4"] is not None and r["outside_mean4"] - r["outside_mean8"] > TOL
    r["descriptive_label"] = ("both" if gt_drop and out_drop else "gt_fraction_weakening_only" if gt_drop
                              else "outside_fraction_cooling_only" if out_drop else "unknown")
    old, new = a["distances_by_ref"][:4].min(0), a["distances_by_ref"][4:].min(0)
    for name, mask in (("new_winner", a["winner8"].ravel() >= 4),
                       ("near_tie", np.abs(old - new) <= TOL), ("new_strict", old - new > TOL)):
        r[name + "_gt_token_proportion"] = mean_weighted(mask, (f > 0).ravel())
        r[name + "_gt_area_weighted"] = mean_weighted(mask, f.ravel())
        r[name + "_kept_gt_area_weighted"] = mean_weighted(mask, (f * a["keep"]).ravel())
    if (f > 0).any():
        token = int(np.argmax(np.where(f > 0, a["d4"], -np.inf)))
        r.update(strongest_gt_token_row=token // 32, strongest_gt_token_col=token % 32,
                 strongest_gt_token_fraction=float(f.ravel()[token]), strongest_gt_token_kept=bool(a["keep"].ravel()[token]),
                 strongest_gt_token_source4=nearest_source(c, a, 4, token), strongest_gt_token_source8=nearest_source(c, a, 8, token))
    return r


def component_metrics(c, a):
    rows = []
    for space, g in (("448", a["gt448"]), ("native", a["gt_native"])):
        ids, n = label(g, np.ones((3, 3), dtype=np.uint8))
        maps = {k: a[f"map{k}"] if space == "448" else cv2.resize(a[f"map{k}"], (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR) for k in (4, 8)}
        for i in range(1, n + 1):
            component = ids == i
            r = {n: c[n] for n in ("key", "class_name", "image", "seed", "transition")}
            r.update(space=space, component_id=i, pixels=int(component.sum()))
            if space == "native":
                r["visible_after_nearest448"] = bool(np.asarray(Image.fromarray(component).resize((448, 448), Image.Resampling.NEAREST)).any())
            for k in (4, 8):
                r[f"peak{k}"] = float(maps[k][component].max())
                for j in (4, 8):
                    r.update({f"map{k}_eta{j}_" + n: v for n, v in hits(maps[k], component, c[f"map_threshold{j}"]).items()})
            rows.append(r)
    return rows


def write_csv(path, rows):
    columns = sorted({k for r in rows for k in r})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, allow_nan=False) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)


def atlas(path, selected, arrays):
    if not selected:
        return
    # Per-row common 4/8 scale; blue=drop and red=increase, delta scale printed.
    canvas = Image.new("RGB", (448 * 4, 488 * len(selected)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, c in enumerate(selected):
        a = arrays[c["key"]]
        scale = max(float(a["map4"].max()), float(a["map8"].max()), 1e-12)
        delta = a["map8"].astype(float) - a["map4"].astype(float)
        ds = max(float(np.abs(delta).max()), 1e-12)
        heat = [np.stack((a[f"map{k}"] / scale, np.zeros((448, 448)), 1 - a[f"map{k}"] / scale), -1) for k in (4, 8)]
        diff = np.stack((np.maximum(delta, 0) / ds, np.zeros_like(delta), np.maximum(-delta, 0) / ds), -1)
        pictures = [a["rgb448"].copy()] + [(255 * np.clip(x, 0, 1)).astype(np.uint8) for x in heat + [diff]]
        edge = a["gt448"] & ~binary_erosion(a["gt448"])
        for col, pic in enumerate(pictures):
            pic[edge] = (0, 255, 0)
            canvas.paste(Image.fromarray(pic), (col * 448, row * 488 + 40))
        draw.text((3, row * 488 + 2), f"{c['class_name']} {c['image']} seed={c['seed']} {c['transition']}", fill="black")
        draw.text((3, row * 488 + 18), f"RGB | K4 map | K8 map (shared max {scale:.6g}) | K8-K4 (abs max {ds:.6g}); green=GT", fill="black")
    canvas.save(path)


def diverse_first(cases, n):
    first = {}
    for c in cases:
        first.setdefault(c["class_name"], c)
    selected = list(first.values())[:n]
    keys = {c["key"] for c in selected}
    return selected + [c for c in cases if c["key"] not in keys][:max(0, n - len(selected))]


def analyze(bundle, out):
    bundle = bundle.resolve()
    b = json.loads(bundle.read_text())
    if b.get("status") != "PASS" or not b.get("cases"):
        raise ValueError("Requires nonempty sealed PASS bundle")
    cases = sorted(b["cases"], key=lambda c: (c["class_name"], c["image"], c["seed"]))
    if len({c["key"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case key")
    arrays, fingerprints, rows, components = {}, {}, [], []
    for c in cases:
        p = (bundle.parent / c["npz"]).resolve()
        fingerprints[c["key"]] = {"path": str(p), "sha256": sha(p)}
        if fingerprints[c["key"]]["sha256"] != c["npz_sha256"]:
            raise ValueError(f"{c['key']}: NPZ SHA256 differs from sealed bundle")
        with np.load(p, allow_pickle=False) as z:
            arrays[c["key"]] = {n: z[n] for n in z.files}
        rows.append(case_metrics(c, arrays[c["key"]]))
        components.extend(component_metrics(c, arrays[c["key"]]))
    if any(r[f"score{k}_parity_error"] > TOL for r in rows for k in (4, 8)):
        raise ValueError("Historical score parity exceeds fixed 2e-5 tolerance")
    if any(r["monotonic_violations"] or r["monotonic_violations_pre"] for r in rows):
        raise ValueError("Nested-reference monotonicity violated")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "case_metrics.csv", rows)
    write_csv(out / "component_metrics.csv", components)
    losses = diverse_first([c for c in cases if c["transition"] == "TP_to_FN"], 6)
    controls = [c for t in ("FN_to_TP", "FP_to_TN", "TN_to_FP") for c in diverse_first([x for x in cases if x["transition"] == t], 2)]
    atlas(out / "atlas_losses.png", losses, arrays)
    atlas(out / "atlas_controls.png", controls, arrays)
    transitions = sorted({"TP_to_FN", "FN_to_TP", "FP_to_TN", "TN_to_FP"} | {r["transition"] for r in rows})
    classes = sorted({r["class_name"] for r in rows})
    summary = {"status": "COMPLETE", "utc": datetime.now(timezone.utc).isoformat(), "case_count": len(rows),
               "unique_images": len({(r["class_name"], r["image"]) for r in rows}), "source_sha256": sha(__file__), "bundle_sha256": sha(bundle),
               "input_npz": fingerprints, "python": platform.python_version(), "numpy": np.__version__, "numeric_tolerance": TOL,
               "transition_counts": {t: sum(r["transition"] == t for r in rows) for t in transitions},
               "class_counts": dict(Counter(r["class_name"] for r in rows)),
               "component_counts": dict(Counter(r["space"] for r in components)),
               "class_transition_counts": {cl: {t: sum(r["class_name"] == cl and r["transition"] == t for r in rows) for t in transitions} for cl in classes},
               "descriptive_counts": dict(Counter(r["descriptive_label"] for r in rows)),
               "transition_spatial_counts": {t: {"n": sum(r["transition"] == t for r in rows),
                   "K4_no_GT_hit": sum(r["transition"] == t and r["label"] and not r["map4_eta4_anyhit"] for r in rows),
                   "K4_GT_hit_to_K8_loss_own_thresholds": sum(r["transition"] == t and r["map4_eta4_anyhit"] and not r["map8_eta8_anyhit"] for r in rows),
                   "K4_GT_hit_to_K8_loss_fixed_eta4": sum(r["transition"] == t and r["map4_eta4_anyhit"] and not r["map8_eta4_anyhit"] for r in rows)} for t in transitions},
               "atlas_selection": {"losses": [c["key"] for c in losses], "controls": [c["key"] for c in controls]},
               "output_sha256": {p.name: sha(p) for p in sorted(out.iterdir())},
               "limitations": ["GT-fraction score allocation is geometric, not defect causality or token purity.",
                   "Reference match coordinates are in rotated images; reflected border tokens are not physical correspondence proof.",
                   "Maps are reconstructed; scalar parity does not establish historical map identity.",
                   "Selected exposed-development cases are not a full benchmark or independent confirmation."]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


def self_test():
    x, y, f = np.zeros(1024), np.zeros(1024), np.zeros(1024)
    x[:10], y[:10], y[10:20], f[:5] = 4, 1, 2, 1
    r = decompose(x.reshape(32, 32), y.reshape(32, 32), f.reshape(32, 32))
    assert r["fixed_T4_change"] == -3 and r["top_migration"] == 1
    assert r["score8_rebuilt"] - r["score4_rebuilt"] == -2 and r["decomposition_residual"] == 0
    assert r["gt_fraction_contribution4"] == 2 and r["gt_fraction_contribution8"] == 0
    assert r["gt_fraction_fixed_change"] == -1.5 and r["gt_fraction_migration"] == -.5
    c = {"references": list("abcdefgh"), "angles": list(range(0, 360, 45))}
    a = {"winner8": np.full((32, 32), 5), "indices_by_ref": np.full((8, 1024), 3 * 1024 + 2 * 32 + 7), "distances_by_ref": np.ones((8, 1024))}
    s = nearest_source(c, a, 8, 0)
    assert (s["reference"], s["angle"], s["patch_row"], s["patch_col"]) == ("f", 135, 2, 7)
    assert label(np.eye(2, dtype=bool), np.ones((3, 3)))[1] == 1
    assert hits(np.array([[.5]]), np.array([[True]]), .5) == {"anyhit": False, "coverage": 0.0}
    assert hits(np.ones((2, 2)), np.zeros((2, 2), bool), .5)["coverage"] is None
    native = np.zeros((900, 800), bool); native[0, 0] = True
    raster = np.asarray(Image.fromarray(native).resize((448, 448), Image.Resampling.NEAREST))
    frac = cv2.resize(native.astype(float), (32, 32), interpolation=cv2.INTER_AREA)
    assert not raster.any() and frac.sum() > 0
    a = {**{n: np.zeros((32, 32), np.float32) for n in ("d4_pre", "d8_pre")},
         **{n: np.zeros((32, 32), np.float64) for n in ("d4", "d8")},
         **{n: np.zeros((448, 448), np.float32) for n in ("map4", "map8")},
         **{n: np.zeros((32, 32), np.int64) for n in ("winner4", "winner8")},
         "gt448": raster, "gt_native": native, "gt_frac32": frac, "keep": np.ones((32, 32), bool),
         "rgb448": np.zeros((448, 448, 3), np.uint8), "distances_by_ref": np.zeros((8, 1024), np.float32),
         "indices_by_ref": np.zeros((8, 1024), np.int64)}
    c.update(key="tiny", label=1)
    validate(c, a)
    a["gt_frac32"] = raster.reshape(32, 14, 32, 14).mean((1, 3))
    try:
        validate(c, a)
    except ValueError:
        pass
    else:
        raise AssertionError("448-derived fractions silently erase native tiny GT")
    print("PASS: decomposition, tie ordering, token coordinates, 8-connectivity, strict threshold, empty GT, native tiny GT retained")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.bundle and args.out:
        analyze(args.bundle, args.out)
    else:
        p.error("Use --self-test or --bundle PATH --out NEW_DIRECTORY")
