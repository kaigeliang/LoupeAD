"""Make the paired tables from complete, hash-receipted cache replays."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

# Keep final aggregation runnable on the local CPU with numpy alone.
VISA_SHA = "b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c"
MVTEC_SHA = "4387fd2a526b34063cc6944af1c93487aefc76948669bfb28b0e4f3c05fdd6eb"
SEEDS = (0, 1, 2)
SHOTS = (1, 2, 4, 8)
CUTS = (.005, .01, .05)
AREA = ("tiny_le_0.1pct", "small_0.1_to_0.5pct", "medium_0.5_to_2pct", "large_gt_2pct")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def frozen_sources():
    return {x: sha(HERE / x) for x in ("PROTOCOL.md", "common.py")}


HERE = Path(__file__).resolve().parent
OUTS = HERE / "results"


def write_csv(path, rows):
    keys = list(dict.fromkeys(f for row in rows for f in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def unseal(name, script, script_name=None):
    folder = HERE / "replay_receipts" / name
    p = folder / "production_receipt.json"
    r = read(p)
    assert r["status"] == "REPLAY_COMPLETE" and r["new_encoder_forwards"] == 0
    assert r["pipeline_sha256"] == sha(HERE / script)
    assert r["protocol"] == frozen_sources()
    listed = r.get("class_k_files", r.get("class_files"))
    assert len(listed) == len(set(listed))
    data = [read(folder / item) for item in listed]
    assert all(x["source_hashes"] == r["source_hashes"] for x in data)
    return data, {"production_receipt_sha256": sha(p), "cell_sha256": {n: sha(folder/n) for n in listed}, **r}


def boots(n):
    return np.random.default_rng(20261119).integers(0, n, size=(10000, n))


def interval(x):
    q = np.quantile(x, [.025, .975])
    return [float(y) for y in q]


def summarize_union():
    raw, prov = unseal("union", "candidate_union.py")
    assert prov["source_hashes"]["manifest"] == VISA_SHA
    names = sorted({f["class"] for f in raw})
    assert len(raw) == len(names)*len(SHOTS) == 48
    records = [r for f in raw for r in f["cells"]]
    index = {(r["k"], r["class"], r["seed"], r["arm"]): r for r in records}
    assert len(index) == len(records) == 288
    pairrows, metrics, shares = [], [], []
    source_counts = []
    resample = boots(len(names))
    max_anchor = 0.
    max_bins = max(r["pixel_ap_bin_delta"] for r in records)
    assert max_bins < .001
    for k in SHOTS:
        anchor = HERE.parent / "hifusion_query_reference_factorial_20261118" / f"k{k}_results.json"
        a = read(anchor)
        assert a["manifest_sha256"] == VISA_SHA and a["k"] == k
        assert {f["factorial_seal_sha256"] for f in raw if f["k"] == k} == {a["producer_seal_sha256"]}
        anchored = {(r["class"],r["seed"]): r for r in a["records"] if r["arm"] == "q1r1"}
        for cls in names:
            for s in SEEDS:
                matched, union = [index[k, cls, s, arm] for arm in ("matched","union")]
                row = {"class": cls, "k": k, "seed": s}
                for f in ("pixel_ap", "image_auroc"):
                    max_anchor = max(max_anchor, abs(matched[f] - anchored[cls, s][f]))
                    row[f"matched_{f}"] = matched[f]
                    row[f"union_{f}"] = union[f]
                    row[f"union_minus_matched_{f}"] = union[f] - matched[f]
                pairrows.append(row)
                for q, vals in union["source_counts_in_union"].items():
                    total = sum(vals[x] for x in ("whole_only","lo_only","equal"))
                    assert total > 0 and vals["equal"] <= vals["within_2e_5"] <= total
                    source_counts.append({"class": cls, "seed": s, "k": k, "query": q, "tokens": total,
                                          **vals, **{x+"_fraction": v/total for x,v in vals.items()}})
        pairs = [r for r in pairrows if r["k"] == k]
        for f in ("pixel_ap", "image_auroc"):
            arms = np.array([[[r[f"{a}_{f}"] for a in ("matched","union")] for r in pairs if r["class"]==cls] for cls in names])
            assert arms.shape == (12,3,2)
            point = arms.mean(axis=(0,1))
            delta = np.diff(arms.mean(axis=1), axis=-1).ravel()
            lo, hi = interval(delta[resample].mean(axis=1))
            metrics.append({"k": k, "metric": f, "matched": float(point[0]), "union": float(point[1]),
                            "union_minus_matched": float(delta.mean()), "ci95_low": lo, "ci95_high": hi,
                            "classes_union_higher": int((delta>0).sum()), "classes_equal": int((delta==0).sum()),
                            "matched_seed_sd": float(arms.mean(axis=0)[:,0].std(ddof=1)),
                            "union_seed_sd": float(arms.mean(axis=0)[:,1].std(ddof=1))})
        for q in ("whole_queries", "lo_queries"):
            rows = [r for r in source_counts if r["k"]==k and r["query"]==q]
            sums = {x:sum(r[x] for r in rows) for x in ("tokens","whole_only","lo_only","equal","within_2e_5")}
            shares.append({"k": k, "query": q, **sums, **{x+"_fraction":sums[x]/sums["tokens"] for x in sums if x!="tokens"}})
    assert max_anchor < 2e-7, max_anchor
    write_csv(OUTS/"union_paired_classes.csv", pairrows)
    write_csv(OUTS/"union_source_by_class_seed.csv", source_counts)
    write_csv(OUTS/"union_macro.csv", metrics)
    write_csv(OUTS/"union_source_pooled.csv", shares)
    save(OUTS/"union_receipt.json", {"status":"COMPLETE", "paired_cells":144, "matched_original_q1r1_max_metric_abs":max_anchor,
         "pixel_ap_bin_max_abs_delta":max_bins, "source":prov})
    return metrics, shares


def summarize_area():
    groups, prov = {}, {}
    for name, script, n in (("visa","area_replay.py",12),("mvtec","area_replay.py",15),("visa840","area_replay_visa840_v1.py",12)):
        groups[name], prov[name] = unseal("area_"+name, script)
        assert len(groups[name]) == n
        assert prov[name]["source_hashes"]["manifest"] == (MVTEC_SHA if name=="mvtec" else VISA_SHA)
    compare = {r["class"]:r["image_component_inventory"] for r in groups["visa"]}
    assert all(r["image_component_inventory"] == compare[r["class"]] for r in groups["visa840"])
    assert all(prov["visa840"]["source_hashes"][f] == prov["visa"]["source_hashes"][f] for f in ("manifest","ground_truth","evaluator","geometry"))
    raw = [{"dataset":"mvtec" if name=="mvtec" else "visa", **r} for name, data in groups.items() for f in data for r in f["cells"]]
    rows = {(r["dataset"],r["k"],r["class"],r["seed"],r["arm"],r["fpr"],r["area_bin"]):r for r in raw}
    assert len(rows)==len(raw)==7236
    audit_path = HERE / "replay_receipts/exact_840_audit.json"
    audit = read(audit_path)
    assert audit["status"] == "PASS" and audit["audit_script_sha256"] == sha(HERE / "audit_exact_840.py")
    assert audit["class_replay_sha256"] == prov["visa840"]["cell_sha256"][audit["class"] + ".json"]
    max_bins = max(abs(r["coverage"]-r["coverage_65536"]) for r in raw if r["coverage"] is not None)
    max_bracket = max(r["fpr_bracket"][1]-r["fpr_bracket"][0] for r in raw)
    summary, pairs, class_pairs = [], [], []
    for dataset, shots in (("visa",SHOTS),("mvtec",(4,))):
        names=sorted({r["class"] for r in raw if r["dataset"]==dataset})
        resample = boots(len(names))
        for k in shots:
            arms = ["Whole","HiCrop","HiFusion"] + (["Whole840"] if k==4 and dataset=="visa" else [])
            for fpr in CUTS:
                for area in AREA:
                    counts = []
                    images = []
                    cov = []
                    for cls in names:
                        select = [[rows[dataset,k,cls,s,a,fpr,area] for a in arms] for s in SEEDS]
                        totals = {(r["components"],r["images"],r["negative_pixels"]) for rr in select for r in rr}
                        assert len(totals)==1
                        n, nf, _ = next(iter(totals))
                        counts.append(n)
                        images.append(nf)
                        if n:
                            cov.append(np.array([[r["coverage"] for r in rr] for rr in select]).mean(axis=0))
                        else:
                            assert all(r["coverage"] is None for rr in select for r in rr)
                            cov.append(np.zeros(len(arms)))
                    weights = np.array(counts)
                    assert weights.sum()>0
                    cmat = np.stack(cov)
                    avg = np.average(cmat, axis=0, weights=weights)
                    nc, ni = int(weights.sum()), int(sum(images))
                    for i,a in enumerate(arms):
                        summary.append({"dataset":dataset,"k":k,"fpr":fpr,"area_bin":area,"arm":a,"coverage":float(avg[i]),
                                        "components":nc,"images":ni,"classes_with_components":int((weights>0).sum())})
                    comps=[(1,0),(2,0),(2,1)] + ([(3,0),(3,1),(2,3)] if len(arms)==4 else [])
                    for a,b in comps:
                        delta = cmat[:,a]-cmat[:,b]
                        den = weights[resample].sum(axis=1)
                        nboot = (delta*weights)[resample].sum(axis=1)
                        low,high = interval(nboot[den>0]/den[den>0])
                        meta={"dataset":dataset,"k":k,"fpr":fpr,"area_bin":area,"arm_a":arms[a],"arm_b":arms[b]}
                        pairs.append({**meta,"coverage_delta":float(avg[a]-avg[b]),"ci95_low":low,"ci95_high":high,
                                      "components":nc,"images":ni,"bootstrap_draws_valid":int((den>0).sum())})
                        for cls,n,w,img in zip(names,counts,delta,images):
                            class_pairs.append({**meta,"class":cls,"components":n,"images":img,
                                                "coverage_delta_seedmean":float(w) if n else None})
    flattened = [{**r,"fpr_bracket_low":r["fpr_bracket"][0],"fpr_bracket_high":r["fpr_bracket"][1]} for r in raw]
    write_csv(OUTS/"area_class_seed.csv", flattened)
    write_csv(OUTS/"area_paired_classes.csv", class_pairs)
    write_csv(OUTS/"area_macro.csv", summary)
    write_csv(OUTS/"area_paired.csv", pairs)
    save(OUTS/"area_receipt.json", {"status":"COMPLETE","class_seed_operating_point_area_rows":len(raw),
         "coverage_double_bin_max_abs_delta":max_bins,"boundary_fpr_bracket_max_width":max_bracket,
         "visa_and_whole840_component_inventories_equal":True,
         "exact_audit_sha256":sha(audit_path),"exact_audit_coverage_max_abs_delta":audit["max_abs_diff"],"source":prov})
    return summary, pairs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["union","area","all"], default="all", nargs="?")
    a = p.parse_args()
    OUTS.mkdir(exist_ok=True)
    if a.stage in ("union","all"):
        summarize_union()
    if a.stage in ("area","all"):
        summarize_area()
