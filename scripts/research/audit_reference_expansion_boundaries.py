#!/usr/bin/env python3
"""Supplement a sealed reference-expansion analysis without changing its files.

TOL is a sensitivity-screen scale, not a demonstrated pixelwise error bound,
confidence interval, significance threshold, or scientific effect-size gate.
"""
import argparse
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

TOL = 2e-5
TRANSITIONS = ("TP_to_FN", "FN_to_TP", "FP_to_TN", "TN_to_FP")
DESCRIPTIONS = ("both", "gt_fraction_weakening_only", "outside_fraction_cooling_only", "unknown")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def match_number(previous, value, name):
    if value is None:
        require(previous[name] == "", f"Expected empty original CSV field: {name}")
    else:
        observed = float(previous[name])
        require(np.isfinite(observed) and abs(observed - value) <= 1e-12,
                f"Original CSV / NPZ disagreement: {name}")


def top_boundary(values):
    ordered = np.sort(values.ravel().astype(np.float64))[::-1]
    gap = float(ordered[9] - ordered[10])
    return {"rank10": float(ordered[9]), "rank11": float(ordered[10]), "gap": gap,
            "exact_tie": gap == 0, "sensitive_at_2tol": gap <= 2 * TOL}


def peak_boundary(peak, eta):
    if peak is None:
        return {"peak": None, "margin": None, "hit": None, "boundary_at_tol": None, "state": "NO_GT"}
    margin = float(peak - eta)
    return {"peak": peak, "margin": margin, "hit": margin > 0,
            "boundary_at_tol": abs(margin) <= TOL,
            "state": "BOUNDARY" if abs(margin) <= TOL else "CLEAR_HIT" if margin > 0 else "CLEAR_MISS"}


def audit_case(c, a, previous):
    for name in ("key", "image", "class_name", "transition"):
        require(str(c[name]) == previous[name], f"CSV metadata mismatch: {name}")
    for name in ("seed", "label"):
        require(int(c[name]) == int(previous[name]), f"CSV metadata mismatch: {name}")
    r = {n: c[n] for n in ("key", "image", "class_name", "seed", "label", "transition")}
    r["descriptive_label_original"] = previous["descriptive_label"]
    require(r["descriptive_label_original"] in DESCRIPTIONS, "Unknown frozen descriptive label")
    f = a["gt_frac32"]
    # INTER_AREA accumulation can exceed one by roundoff; verify native equality below without clipping.
    require(f.shape == (32, 32) and np.isfinite(f).all(), "Invalid GT fractions")
    for space in ("448", "native"):
        g = a["gt" + ("448" if space == "448" else "_native")]
        require(g.ndim == 2 and g.dtype == np.bool_, "Invalid GT mask")
        require(bool(c["label"]) or not g.any(), "Normal case has GT")
    require(a["gt448"].shape == (448, 448), "Invalid GT448 geometry")
    expected = cv2.resize(a["gt_native"].astype(np.float64), (32, 32), interpolation=cv2.INTER_AREA)
    require(np.allclose(f, expected, rtol=0, atol=1e-12), "Native GT area fractions disagree")
    r["native_gt_lost_at448"] = bool(a["gt_native"].any() and not a["gt448"].any())
    r["has_fixed_gt_support"] = bool(f.sum())
    for k in (4, 8):
        d = a[f"d{k}"]
        require(d.shape == (32, 32) and np.isfinite(d).all(), "Invalid distances")
        require(a[f"map{k}"].shape == (448, 448) and np.isfinite(a[f"map{k}"]).all(), "Invalid map")
        r.update({f"top{k}_" + n: v for n, v in top_boundary(d).items()})
        ids = np.lexsort((np.arange(1024), -d.ravel()))[:10]
        require(ids.tolist() == json.loads(previous[f"T{k}_ids"]), "Frozen Top10 IDs disagree")
        match_number(previous, float(d.ravel()[ids].mean()), f"score{k}_rebuilt")
        for suffix in ("", "_pre"):
            values = a[f"d{k}{suffix}"]
            require(values.shape == (32, 32) and np.isfinite(values).all(), "Invalid pre/post distance")
            value = float(np.sum(values * f) / f.sum()) if f.sum() else None
            r[f"fixed_gt_mean{k}{suffix}"] = value
            match_number(previous, value, f"gt_mean{k}{suffix}")
        for j in (4, 8):
            match_number(previous, float(c[f"map_threshold{j}"]), f"map_threshold{j}")
            for space, g in (("448", a["gt448"]), ("native", a["gt_native"])):
                m = a[f"map{k}"] if space == "448" else cv2.resize(a[f"map{k}"], (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
                peak = float(m[g].max()) if g.any() else None
                state = peak_boundary(peak, c[f"map_threshold{j}"])
                r.update({f"gt{space}_map{k}_eta{j}_" + n: v for n, v in state.items()})
                if space == "448":
                    require((previous[f"map{k}_eta{j}_anyhit"] == "True") == bool(state["hit"]), "CSV GT hit disagrees")
    r["top_either_sensitive_at_2tol"] = r["top4_sensitive_at_2tol"] or r["top8_sensitive_at_2tol"]
    for suffix in ("", "_pre"):
        drop = r["fixed_gt_mean4" + suffix] - r["fixed_gt_mean8" + suffix] if f.sum() else None
        r["fixed_gt_drop" + suffix] = drop
        for name, threshold in (("positive", 0), ("gt_tol", TOL), ("gt_2tol", 2 * TOL)):
            r[f"fixed_gt_drop{suffix}_{name}"] = drop > threshold if drop is not None else None
    for space in ("448", "native"):
        for setting, j4, j8 in (("own_eta", 4, 8), ("fixed_eta4", 4, 4), ("fixed_eta8", 8, 8)):
            p4, p8 = f"gt{space}_map4_eta{j4}_", f"gt{space}_map8_eta{j8}_"
            loss = bool(r[p4 + "hit"] and not r[p8 + "hit"]) if r[p4 + "hit"] is not None else None
            prefix = f"gt{space}_{setting}_hit_loss"
            r[prefix] = loss
            r[prefix + "_clear_at_tol"] = (loss and r[p4 + "state"] == "CLEAR_HIT" and r[p8 + "state"] == "CLEAR_MISS") if loss is not None else None
            r[prefix + "_boundary_at_tol"] = (loss and (r[p4 + "boundary_at_tol"] or r[p8 + "boundary_at_tol"])) if loss is not None else None
    return r


def stats(values):
    x = np.asarray([v for v in values if v is not None], dtype=float)
    return {"n": int(x.size), **({k: float(fn(x)) for k, fn in (("mean", np.mean), ("median", np.median), ("min", np.min), ("max", np.max))} if x.size else {})}


def grouped(rows, boolean_keys):
    return {"n": len(rows), "unique_images": len({(r["class_name"], r["image"]) for r in rows}),
            "label_counts": {str(i): sum(int(r["label"]) == i for r in rows) for i in (0, 1)},
            "descriptive_counts": {d: sum(r["descriptive_label_original"] == d for r in rows) for d in DESCRIPTIONS},
            "boolean_counts": {k: {"eligible": sum(r.get(k) is not None for r in rows), "true": sum(r.get(k) is True for r in rows)} for k in boolean_keys},
            "fixed_gt_drop": stats([r["fixed_gt_drop"] for r in rows]),
            "fixed_gt_drop_pre": stats([r["fixed_gt_drop_pre"] for r in rows])}


def analyze(bundle_path, csv_path, out, summary_path=None):
    require(not out.exists(), f"Refusing existing output directory: {out}")
    bundle_path, csv_path = bundle_path.resolve(), csv_path.resolve()
    summary_path = (summary_path or csv_path.with_name("summary.json")).resolve()
    b, old = json.loads(bundle_path.read_text()), json.loads(summary_path.read_text())
    require(b.get("status") == "PASS" and b.get("cases"), "Expected nonempty PASS bundle")
    require(old.get("status") == "COMPLETE", "Original analysis is not COMPLETE")
    require(old["bundle_sha256"] == sha(bundle_path), "Original analysis belongs to another bundle")
    require(old["output_sha256"][csv_path.name] == sha(csv_path), "Original analysis CSV SHA256 mismatch")
    with csv_path.open(newline="") as stream:
        prior_rows = list(csv.DictReader(stream))
    prior = {r["key"]: r for r in prior_rows}
    cases = sorted(b["cases"], key=lambda c: (c["class_name"], c["image"], c["seed"]))
    require(len(prior) == len(prior_rows) == len(cases) == len({c["key"] for c in cases}), "Duplicate/missing case")
    require(set(prior) == {c["key"] for c in cases}, "CSV and bundle case sets differ")
    rows, hashes = [], {}
    for c in cases:
        path = (bundle_path.parent / c["npz"]).resolve()
        hashes[c["key"]] = sha(path)
        require(hashes[c["key"]] == c["npz_sha256"], f"NPZ SHA256 mismatch: {c['key']}")
        with np.load(path, allow_pickle=False) as z:
            a = {n: z[n] for n in ("d4", "d8", "d4_pre", "d8_pre", "map4", "map8", "gt448", "gt_native", "gt_frac32")}
        rows.append(audit_case(c, a, prior[c["key"]]))
    transitions = sorted(set(TRANSITIONS) | {r["transition"] for r in rows})
    boolean_keys = sorted({k for r in rows for k, v in r.items() if isinstance(v, (bool, np.bool_))})
    group = lambda subset: grouped(subset, boolean_keys)
    report = {"status": "COMPLETE", "utc": datetime.now(timezone.utc).isoformat(), "source_sha256": sha(__file__),
              "bundle_sha256": sha(bundle_path), "analysis_csv_sha256": sha(csv_path), "analysis_summary_sha256": sha(summary_path),
              "original_analyzer_sha256_recorded": old.get("source_sha256"), "npz_sha256": hashes,
              "python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__, "tolerance": TOL,
              "all": group(rows), "by_label": {str(i): group([r for r in rows if int(r["label"]) == i]) for i in (0, 1)},
              "by_transition": {t: group([r for r in rows if r["transition"] == t]) for t in transitions},
              "by_transition_and_label": {t: {str(i): group([r for r in rows if r["transition"] == t and int(r["label"]) == i]) for i in (0, 1)} for t in transitions},
              "interpretation": ["Top10 gap <= 2*TOL flags membership sensitivity to hypothetical independent +/-TOL token perturbations.",
                  "GT peak within eta +/-TOL is boundary-sensitive; CLEAR status is only at this sensitivity-screen scale.",
                  "TOL is not an empirically validated pixel/token error bound, confidence interval, or scientific significance criterion.",
                  "Fixed GT means use native-mask INTER_AREA fractions before/after the frozen keep mask; fractions are geometric allocations, not causal evidence.",
                  "Normal cases have no GT and are excluded from GT denominators. Image-seed cases and unique images are reported separately.",
                  "Native and 448 GT support are separate; maps are reconstructed and no new model, score, threshold, or scientific experiment is introduced."]}
    out.mkdir(parents=True, exist_ok=False)
    destination = out / "numerical_boundary_cases.csv"
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader(); writer.writerows(rows)
    report["output_sha256"] = {destination.name: sha(destination)}
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def self_test():
    a = np.zeros(1024); a[:10] = 1; a[10] = 1 - TOL
    assert top_boundary(a)["sensitive_at_2tol"] and not top_boundary(a)["exact_tie"]
    a[10] = 1 - 3 * TOL
    assert not top_boundary(a)["sensitive_at_2tol"]
    assert peak_boundary(.5 + .5 * TOL, .5)["state"] == "BOUNDARY"
    assert peak_boundary(.5 - 2 * TOL, .5)["state"] == "CLEAR_MISS"
    assert peak_boundary(.5 + 2 * TOL, .5)["state"] == "CLEAR_HIT"
    assert peak_boundary(.5, .5)["hit"] is False and peak_boundary(None, .5)["hit"] is None
    assert stats([None, .1, .3])["n"] == 2
    print("PASS: near/exact Top10 ties, clear ranking gap, GT threshold boundaries, strict hit, empty GT")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path)
    p.add_argument("--analysis-csv", type=Path)
    p.add_argument("--analysis-summary", type=Path, help="Defaults to summary.json beside the original CSV")
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.bundle and args.analysis_csv and args.out:
        analyze(args.bundle, args.analysis_csv, args.out, args.analysis_summary)
    else:
        p.error("Use --self-test or --bundle PATH --analysis-csv PATH --out NEW_DIRECTORY")
