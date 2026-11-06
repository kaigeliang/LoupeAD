"""Exact CPU evaluation of sealed ContextMixture stage A; never fits a model.

No runner/core imports. The CLI is deliberately limited to the four frozen
development cohorts. All real GT reads occur after identity and score sealing
checks. Pixel metrics share one exact stable sort, with no histogram or clipping.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import sys
import tempfile
import time

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "6"
import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score

ARMS = ["AD_official", "W_map_top1", "CropFusion_K", "LoFusion_K",
        "ContextMixture", "UniformMixture", "HardContext", "DetailMin",
        "PrototypeMean", "LeakyPrior", "LoDetail", "ResidualOnly"]
NEW_ARMS = ARMS[4:]
SIMPLE = ["UniformMixture", "HardContext", "DetailMin", "PrototypeMean"]
COMPARATORS = ["AD_official", "CropFusion_K", "LoFusion_K"] + SIMPLE
COHORTS = {("visa", "candle"): (100, 32), ("visa", "pcb1"): (100, 32),
           ("mvtec_ad", "capsule"): (23, 32), ("mvtec_ad", "carpet"): (28, 32)}
# Canonical stage-A roles and expected asset identities extracted from frozen
# selection_manifest.json SHA 9ce3c5ffa178cb5aff48d1f3fbc94f5ef91e41a0dc0cb9f0ef2cfd89b873ad2e.
SCOPE_IDENTITY_SHA256 = "41d34b310eded4e0409f449ee6c295af6a869b825914fc9626b40bdf3a03a826"
BASE = Path("/data/disk1/home/kgliang033/projects")
DATA = {"visa_old": BASE / "aiaa3201/data/visa_course/raw",
        "visa_new": BASE / "aiaa3201-member-b-baselines/data/visa12/raw",
        "mvtec_ad": BASE / "aiaa3201-mvtec-ad-baselines/data/mvtec_ad/raw"}
REQUIRED_SEALED = {"scores.json", "thresholds.json", "maps.json", "assets.json",
                   "scales.json", "contract.json"}
OUTPUTS = ["evaluation.json", "image_evaluation.json", "paired_changes.json",
           "rescues_attribution.json", "image_bootstrap.json"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def data_path(dataset, relative):
    require(not Path(relative).is_absolute() and ".." not in Path(relative).parts,
            "Dataset asset must be relative")
    if dataset == "mvtec_ad":
        return DATA[dataset] / relative
    require(dataset == "visa", "Unknown dataset")
    old = DATA["visa_old"] / relative
    return old if old.exists() else DATA["visa_new"] / relative


class Budget:
    def __init__(self, out, deadline):
        self.out, self.deadline = Path(out), float(deadline)
        require(math.isfinite(self.deadline), "Nonfinite deadline")
        self.last_disk_check = -float("inf")

    def check(self, force_disk=False):
        now = time.time()
        if now > self.deadline:
            raise RuntimeError("Stage A workflow deadline exceeded")
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = rss if sys.platform == "darwin" else rss * 1024
        if rss_bytes > 64 * 2**30:
            raise RuntimeError("Evaluator exceeded 64 GiB peak RAM")
        if force_disk or now - self.last_disk_check > 5:
            # Do not follow external baseline symlinks into their historical run.
            size = sum(p.stat().st_size for p in self.out.rglob("*")
                       if p.is_file() and not p.is_symlink())
            if size > 30 * 2**30:
                raise RuntimeError("Stage A output exceeded 30 GiB disk")
            self.last_disk_check = now


def record_key(row):
    return row["dataset"], row["class_name"], row["image"]


def scope_identity_sha(scope):
    items = []
    for sc in sorted(scope, key=lambda x: (x["dataset"], x["class_name"])):
        paths = sc["reference"] + sc["calibration"] + sc["test"]
        fields = ("image_sha256", "size_wh", "label", "mask", "mask_sha256")
        items.append({**{k: sc[k] for k in ("dataset", "class_name", "reference", "calibration", "test")},
                      "expected_assets": {im: {k: sc["expected_assets"][im].get(k) for k in fields} for im in paths}})
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def validate_sealed(out):
    """No mask/RGB reads in this function, including on failure."""
    out = Path(out)
    seal = read(out / "score_seal.json")
    require(seal.get("status") == "SEALED_BEFORE_GT_EVALUATION", "Missing score seal")
    require(REQUIRED_SEALED <= set(seal["files"]), "Seal omits required identity files")
    budget = Budget(out, seal["workflow_deadline_unix"])
    budget.check(True)
    for name, expected in seal["files"].items():
        require(not Path(name).is_absolute() and ".." not in Path(name).parts, "Unsafe sealed path")
        require(sha(out / name) == expected, "Sealed file changed: " + name)
        budget.check()
    contract = read(out / "contract.json")
    require(contract.get("stage") == "development_replay", "Only stage A is authorized")
    require(contract.get("arms") == ARMS, "Twelve fixed arms/order mismatch")
    scope = contract["scope"]
    require(scope_identity_sha(scope) == SCOPE_IDENTITY_SHA256, "Frozen stage A role/asset identity mismatch")
    require(len(scope) == len(COHORTS), "Unexpected cohort count")
    require({(x["dataset"], x["class_name"]) for x in scope} == set(COHORTS), "Stage A classes mismatch")
    wanted_maps, wanted_scores, assets = set(), {}, {}
    for sc in scope:
        ds, cls = sc["dataset"], sc["class_name"]
        expected = sc["expected_assets"]
        roles = [sc[x] for x in ("reference", "calibration", "test")]
        require([len(roles[0]), len(roles[1])] == [4, 20], "Normal source budget mismatch")
        require(sum(map(len, roles)) == len(set(sum(roles, []))), "Repeated or intersecting roles")
        hashes = []
        for role, paths in zip(("reference", "calibration", "test"), roles):
            for image in paths:
                a = expected[image]
                require(a["label"] in (0, 1), "Invalid image label")
                require(len(a["size_wh"]) == 2 and all(int(z) == z and z > 0 for z in a["size_wh"]), "Invalid dimensions")
                require(len(a["image_sha256"]) == 64, "Missing expected RGB SHA")
                hashes.append(a["image_sha256"])
                if role != "test":
                    require(a["label"] == 0, "Non-normal fitting/calibration image")
                if a["label"] == 0:
                    require(a.get("mask") is None and a.get("mask_sha256") is None, "Normal must have zero GT")
                else:
                    require(bool(a.get("mask")) and len(a.get("mask_sha256", "")) == 64, "Missing anomaly GT identity")
                key = (ds, cls, image)
                assets[key] = a
                if role in ("calibration", "test"):
                    wanted_scores[key] = role
                if role == "test":
                    wanted_maps.add(key)
        require(len(set(hashes)) == len(hashes), "Repeated source content across roles")
        labels = [expected[x]["label"] for x in sc["test"]]
        require((labels.count(0), labels.count(1)) == COHORTS[ds, cls], "Stage A test label counts changed")
    scores, maps = read(out / "scores.json"), read(out / "maps.json")
    thresholds = read(out / "thresholds.json")
    lookup = {record_key(r): r for r in scores}
    map_lookup = {record_key(r): r for r in maps}
    require(len(lookup) == len(scores) and set(lookup) == set(wanted_scores), "Missing/duplicate/extra scores")
    require(len(map_lookup) == len(maps) and set(map_lookup) == wanted_maps, "Missing/duplicate/extra test maps")
    require(set(thresholds) == {f"{ds}/{cls}" for ds, cls in COHORTS}, "Threshold class mismatch")
    for key, row in lookup.items():
        require(row["role"] == wanted_scores[key], "Score role mismatch")
        require(set(row["scores"]) == set(ARMS), "Score arm mismatch")
        require(all(math.isfinite(float(row["scores"][a])) for a in ARMS), "Nonfinite image score")
    for sc in scope:
        ds, cls = sc["dataset"], sc["class_name"]
        th = thresholds[f"{ds}/{cls}"]
        require(set(th) == set(ARMS), "Threshold arms mismatch")
        for arm in ARMS:
            value = float(th[arm])
            expected = float(np.quantile([lookup[ds, cls, im]["scores"][arm] for im in sc["calibration"]], .95, method="linear"))
            require(math.isfinite(value) and np.isclose(value, expected, atol=1e-12, rtol=1e-12), "q95 changed or not recomputable")
    # Verify every test-map payload before opening any real GT.
    for row in maps:
        payloads = [("path", "sha256"), ("baseline_path", "baseline_sha256")]
        if "diagnostics_path" in row:
            payloads.append(("diagnostics_path", "diagnostics_sha256"))
        for name, hash_key in payloads:
            path = Path(row[name])
            path = path if path.is_absolute() else out / path
            require(sha(path) == row[hash_key], "Map payload changed: " + str(path))
            budget.check()
    return contract, seal, lookup, map_lookup, assets, thresholds, budget


def postprocess(fine, keep, original_hw):
    require(fine.dtype == np.float64 and fine.ndim == 2 and np.isfinite(fine).all(), "Fine map must be finite FP64")
    require(keep.dtype == np.bool_ and keep.ndim == 2, "Keep grid must be bool HxW")
    h, w = map(int, original_hw)
    resized = torch.nn.functional.interpolate(torch.from_numpy(np.ascontiguousarray(fine))[None, None],
                                              size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
    mask = cv2.resize(keep.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return gaussian_filter(resized * mask, sigma=4)


def top_indices(m):
    """Score ties are equal; diagnostic membership is deterministic without GT."""
    flat = np.asarray(m).ravel()
    n = max(1, int(math.floor(flat.size * .01)))
    cut = np.partition(flat, flat.size - n)[flat.size - n]
    above = np.flatnonzero(flat > cut)
    tied = np.flatnonzero(flat == cut)
    return np.concatenate((above, tied[:n - len(above)]))


def top1(m):
    return float(np.asarray(m).ravel()[top_indices(m)].mean())


def map_diagnostics(m, gt):
    require(m.shape == gt.shape and m.dtype == np.float64 and np.isfinite(m).all(), "Invalid rendered map")
    idx = top_indices(m)
    peak = m == m.max()
    return {"peak_gt_any": bool(gt[peak].any()), "peak_gt_all": bool(gt[peak].all()),
            "peak_tie_count": int(peak.sum()), "top1_gt_intersection": bool(gt.ravel()[idx].any()),
            "top1_gt_fraction": float(gt.ravel()[idx].mean()),
            "gt_peak": float(m[gt].max()) if gt.any() else None,
            "rendered_top1": float(m.ravel()[idx].mean())}


def attribution(m, r, c, gt, fine_shape):
    require(np.allclose(m, r + c, rtol=1e-8, atol=1e-10), "Rendered M != R+C")
    idx = top_indices(m)
    rm, cm = float(r.ravel()[idx].sum()), float(c.ravel()[idx].sum())
    total = rm + cm
    rf, cf = (rm / total, cm / total) if total > 0 else (None, None)
    peaks = r == r.max()
    any_gt, all_gt = bool(gt[peaks].any()), bool(gt[peaks].all())
    intersection = bool(gt.ravel()[idx].any())
    fh, fw = fine_shape
    yy, xx = np.indices((fh, fw))
    boundary = np.zeros((fh, fw), bool)
    for j in (1, 2, 3):
        boundary |= np.abs(yy + .5 - (j * fh // 4)) <= 2
        boundary |= np.abs(xx + .5 - (j * fw // 4)) <= 2
    original_band = cv2.resize(boundary.astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    return {"R_peak_gt_any": any_gt, "R_peak_gt_all": all_gt, "R_peak_tie_count": int(peaks.sum()),
            "M_top1_gt_intersection": intersection, "R_top1_contribution": rf, "C_top1_contribution": cf,
            "zero_total_contribution": total == 0,
            "R_supported": bool(any_gt and intersection and rf is not None and rf >= .5),
            "KL_dominated": bool(cf is not None and cf >= .5), "noGT_hotspot": not intersection,
            "boundary_band_finecells": 2, "top1_boundary_fraction": float(original_band.ravel()[idx].mean()),
            "boundary_rule": "cell-center distance <=2 to interior region boundaries; nearest to original",
            "caveat": "GT-outside evidence is not automatically background; labels may coexist"}


def exact_pixel_metrics(values, labels, check=lambda: None):
    """One exact score sort for AP and AUROC; score ties grouped as sklearn.

    Memory is linear in pixels. Summation is chunked after sorting to avoid
    materializing multiple full-size float64 cumulative arrays.
    """
    values, labels = np.asarray(values), np.asarray(labels)
    require(values.ndim == labels.ndim == 1 and len(values) == len(labels), "Pixel vectors mismatch")
    require(labels.dtype == np.bool_, "Pixel labels must be bool")
    require(np.isfinite(values).all(), "Nonfinite pixel values")
    positive, total = int(np.count_nonzero(labels)), int(len(labels))
    negative = total - positive
    require(positive > 0 and negative > 0, "Pixel metrics require both labels")
    check()
    order = np.argsort(values, kind="stable")
    check()
    # Descending order without allocating another full integer array.
    order = order[::-1]
    tp_prev = fp_prev = 0
    ap = auc = 0.0
    start, chunk = 0, 2_000_000
    while start < total:
        end = min(start + chunk, total)
        # Keep a score tie group intact across a chunk boundary.
        if end < total:
            boundary_score = values[order[end - 1]]
            if values[order[end]] == boundary_score:
                # Binary search avoids a Python loop across millions of zero
                # background scores in a single tied group.
                lo, hi = end, total
                while lo < hi:
                    mid = (lo + hi) // 2
                    if values[order[mid]] == boundary_score:
                        lo = mid + 1
                    else:
                        hi = mid
                end = lo
        selected = order[start:end]
        sv = values[selected]
        sy = labels[selected]
        ends = np.r_[np.flatnonzero(sv[:-1] != sv[1:]), len(sv) - 1]
        tp = np.cumsum(sy, dtype=np.int64)[ends] + tp_prev
        seen = np.arange(start + 1, end + 1, dtype=np.int64)[ends]
        fp = seen - tp
        dtp = np.diff(np.r_[tp_prev, tp])
        dfp = np.diff(np.r_[fp_prev, fp])
        ap += float(np.sum((dtp / positive) * (tp / seen)))
        auc += float(np.sum((dfp / negative) * ((np.r_[tp_prev, tp[:-1]] + tp) / (2.0 * positive))))
        tp_prev, fp_prev = int(tp[-1]), int(fp[-1])
        start = end
        check()
    return {"pixel_ap": ap, "pixel_auroc": auc, "positive_pixels": positive, "negative_pixels": negative}


def load_gt(dataset, asset):
    w, h = asset["size_wh"]
    if asset["label"] == 0:
        return np.zeros((h, w), bool)
    path = data_path(dataset, asset["mask"])
    require(sha(path) == asset["mask_sha256"], "GT mask SHA mismatch")
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    require(image is not None and image.shape == (h, w), "GT shape/decode mismatch")
    gt = image > 0
    require(gt.any(), "Anomaly mask has no positive pixels")
    return gt


def load_map(out, entry, arm, asset):
    field = "path" if arm in NEW_ARMS else "baseline_path"
    path = Path(entry[field])
    if not path.is_absolute():
        path = out / path
    with np.load(path, allow_pickle=False) as z:
        if arm in NEW_ARMS:
            require(tuple(z["original_hw"].tolist()) == tuple(asset["size_wh"][::-1]), "Map original size mismatch")
            keep, hw = z["keep_grid"], z["original_hw"]
            fine = z[arm]
            require(fine.shape == (7 * keep.shape[0], 7 * keep.shape[1]), "Fine/whole grid mismatch")
            m = postprocess(fine, keep, hw)
            extra = None
            if arm == "ContextMixture":
                require(z["R"].shape == z["C"].shape == fine.shape, "R/C fine-grid mismatch")
                require(np.allclose(fine, z["R"] + z["C"], rtol=1e-8, atol=1e-10), "Fine M != R+C")
                extra = postprocess(z["R"], keep, hw), postprocess(z["C"], keep, hw), fine.shape
            return m, extra
        m = z["AD_official" if arm == "W_map_top1" else arm]
        require(m.dtype == np.float64 and m.shape == tuple(asset["size_wh"][::-1]), "Baseline map dtype/shape mismatch")
        return m, None


def image_metrics(rows):
    y = np.array([r["label"] for r in rows], dtype=np.int64)
    pred = np.array([r["pred"] for r in rows], dtype=bool)
    scores = np.array([r["score"] for r in rows], dtype=np.float64)
    normal, anomaly = int((y == 0).sum()), int((y == 1).sum())
    require(normal > 0 and anomaly > 0, "Image metrics need normal and anomaly")
    fp, fn = int(((y == 0) & pred).sum()), int(((y == 1) & ~pred).sum())
    return {"normal": normal, "anomaly": anomaly, "fp": fp, "fn": fn,
            "fpr": fp / normal, "recall": 1 - fn / anomaly,
            "image_auroc": float(roc_auc_score(y, scores))}


def aggregate(summary, dataset=None):
    rows = [r for r in summary if dataset is None or r["dataset"] == dataset]
    result = []
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        require(bool(rs), "Empty macro group")
        result.append({"dataset": dataset or "all", "arm": arm, "class_count": len(rs),
                       **{k: float(np.mean([r[k] for r in rs])) for k in ("pixel_ap", "pixel_auroc", "image_auroc", "fpr", "recall")},
                       **{k: int(sum(r[k] for r in rs)) for k in ("fp", "fn", "normal", "anomaly")}})
    return result


def gates(global_macro, pilot_macro):
    lookup = {r["arm"]: r for r in global_macro}
    main, official = lookup["ContextMixture"], lookup["AD_official"]
    terms = {"pixel_ap_over_best_simple_2pp": main["pixel_ap"] >= max(lookup[x]["pixel_ap"] for x in SIMPLE) + .02,
             "pixel_ap_over_crop_2pp": main["pixel_ap"] >= lookup["CropFusion_K"]["pixel_ap"] + .02,
             "recall_not_below_official": main["recall"] >= official["recall"],
             "fpr_at_most_official_plus_2pp": main["fpr"] <= official["fpr"] + .02}
    ds = sorted({r["dataset"] for r in pilot_macro})
    p = {(r["dataset"], r["arm"]): r for r in pilot_macro}
    practical = {"nonincreasing_fp_each_dataset": {d: p[d, "ContextMixture"]["fp"] <= p[d, "AD_official"]["fp"] for d in ds},
                 "pooled_fn_strictly_lower": main["fn"] < official["fn"]}
    return {"scientific_terms": terms, "scientific_pass": all(terms.values()), "practical_terms": practical,
            "practical_pass": all(practical["nonincreasing_fp_each_dataset"].values()) and practical["pooled_fn_strictly_lower"],
            "scope": "Stage A development replay point estimates; not significance, robustness or unseen confirmation",
            "stage_b_authorized": False, "secondary_arm_can_replace_main": False}


def paired_changes(rows, attrs):
    lookup = {(r["dataset"], r["class_name"], r["image"], r["arm"]): r for r in rows}
    pairs = []
    for row in rows:
        if row["arm"] != "ContextMixture":
            continue
        key = record_key(row)
        for comparator in COMPARATORS:
            other = lookup[(*key, comparator)]
            if row["pred"] == other["pred"]:
                continue
            event = ("rescued" if row["pred"] else "lost") if row["label"] else ("new_fp" if row["pred"] else "removed_fp")
            pairs.append({"dataset": key[0], "class_name": key[1], "image": key[2], "label": row["label"],
                          "comparator": comparator, "event": event,
                          "candidate_score": row["score"], "candidate_threshold": row["threshold"],
                          "comparator_score": other["score"], "comparator_threshold": other["threshold"],
                          "candidate_diagnostics": row.get("map_diagnostics"), "comparator_diagnostics": other.get("map_diagnostics"),
                          "attribution": attrs[key]})
    counts = []
    for comparator in COMPARATORS:
        rs = [r for r in pairs if r["comparator"] == comparator]
        supported = sum(r["event"] == "rescued" and r["attribution"]["R_supported"] for r in rs)
        lost = sum(r["event"] == "lost" for r in rs)
        counts.append({"comparator": comparator, **{event: sum(r["event"] == event for r in rs) for event in ("new_fp", "removed_fp", "rescued", "lost")},
                       "R_supported_rescues": supported, "R_supported_minus_all_new_FN": supported - lost,
                       "local_evidence_net_miss_reduction_claim_allowed": supported - lost > 0,
                       "KL_dominated_rescues": sum(r["event"] == "rescued" and r["attribution"]["KL_dominated"] for r in rs),
                       "noGT_hotspot_rescues": sum(r["event"] == "rescued" and r["attribution"]["noGT_hotspot"] for r in rs)})
    return pairs, counts


def bootstrap(rows, check=lambda: None, repeats=2000, seed=20261106):
    rng = np.random.default_rng(seed)
    lookup = {(r["dataset"], r["class_name"], r["image"], r["arm"]): r for r in rows}
    classes = sorted({(r["dataset"], r["class_name"]) for r in rows})
    per_class = {}
    for ds, cls in classes:
        base = [r for r in rows if r["dataset"] == ds and r["class_name"] == cls and r["arm"] == "ContextMixture"]
        stats = {comp: {} for comp in COMPARATORS}
        for label in (0, 1):
            group = [r for r in base if r["label"] == label]
            n = len(group)
            require(n > 0, "Empty bootstrap stratum")
            sampled = rng.integers(0, n, size=(repeats, n))
            for comp in COMPARATORS:
                # Error-count differences candidate minus comparator.
                delta = np.array([(r["pred"] != label) - (lookup[ds, cls, r["image"], comp]["pred"] != label) for r in group], dtype=np.int64)
                count = delta[sampled].sum(axis=1)
                stats[comp]["fp" if label == 0 else "fn"] = count
                stats[comp]["fpr" if label == 0 else "recall"] = count / n if label == 0 else -count / n
        per_class[ds, cls] = stats
        check()
    result = []
    for dataset in ["all"] + sorted({x[0] for x in classes}):
        selected = [x for x in classes if dataset == "all" or x[0] == dataset]
        for comp in COMPARATORS:
            intervals = {}
            for metric in ("fp", "fn", "fpr", "recall"):
                stack = np.stack([per_class[x][comp][metric] for x in selected])
                values = stack.sum(axis=0) if metric in ("fp", "fn") else stack.mean(axis=0)
                intervals[metric] = {"lower": float(np.quantile(values, .025)), "upper": float(np.quantile(values, .975)), "bootstrap_mean": float(values.mean())}
            result.append({"dataset": dataset, "comparator": comp, "candidate_minus_comparator": intervals})
    return {"seed": seed, "repeats": repeats, "resampling_unit": "source image, stratified by class and label; paired arms",
            "conditional_on": "fixed K4 reference and fixed 20-cal thresholds; no reference/calibration uncertainty",
            "pixel_significance": "NOT_ESTIMATED", "intervals": result}


def evaluate(out):
    out = Path(out)
    for name in OUTPUTS + ["evaluation_seal.json"]:
        require(not (out / name).exists(), "Refuse to overwrite evaluation: " + name)
    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    contract, seal, scores, maps, assets, thresholds, budget = validate_sealed(out)
    # All GT access is below this boundary.
    rows, row_lookup, summaries, attrs = [], {}, [], {}
    for sc in contract["scope"]:
        ds, cls = sc["dataset"], sc["class_name"]
        for im in sc["test"]:
            key = ds, cls, im
            for arm in ARMS:
                value, threshold = float(scores[key]["scores"][arm]), float(thresholds[f"{ds}/{cls}"][arm])
                row = {"dataset": ds, "class_name": cls, "image": im, "arm": arm,
                       "label": assets[key]["label"], "score": value, "threshold": threshold,
                       "margin": value - threshold, "pred": int(value > threshold)}
                rows.append(row)
                row_lookup[(*key, arm)] = row
    work = Path(tempfile.mkdtemp(prefix=".exact-evaluation-", dir=out))
    try:
        for sc in contract["scope"]:
            ds, cls = sc["dataset"], sc["class_name"]
            keys = [(ds, cls, im) for im in sc["test"]]
            sizes = [int(np.prod(assets[k]["size_wh"])) for k in keys]
            total = sum(sizes)
            gt_path, value_path = work / "labels.bool", work / "values.f64"
            gt_flat = np.memmap(gt_path, dtype=bool, mode="w+", shape=(total,))
            offsets, offset = {}, 0
            for key, size in zip(keys, sizes):
                budget.check()
                gt = load_gt(ds, assets[key])
                gt_flat[offset:offset + size] = gt.ravel()
                offsets[key] = (offset, offset + size)
                offset += size
            gt_flat.flush()
            values = np.memmap(value_path, dtype=np.float64, mode="w+", shape=(total,))
            for arm in ARMS:
                for key in keys:
                    budget.check()
                    start, end = offsets[key]
                    gt = np.asarray(gt_flat[start:end]).reshape(assets[key]["size_wh"][::-1])
                    m, extra = load_map(out, maps[key], arm, assets[key])
                    diagnostics = map_diagnostics(m, gt)
                    row = row_lookup[(*key, arm)]
                    row["map_diagnostics"] = diagnostics
                    if arm != "AD_official":
                        require(np.isclose(row["score"], diagnostics["rendered_top1"], rtol=1e-8, atol=1e-10), "Saved image score differs from rendered map: " + str((*key, arm)))
                    if arm == "ContextMixture":
                        r, c, shape = extra
                        attrs[key] = attribution(m, r, c, gt, shape)
                        entry = maps[key]
                        if "diagnostics_path" in entry:
                            attrs[key]["sealed_mode_metadata"] = {
                                "path": entry["diagnostics_path"], "sha256": entry["diagnostics_sha256"],
                                "fields": ["source_ids", "angles", "posterior", "masks", "scale_fit_sha256"],
                                "interpretation": "Reference to frozen source/angle and regional prior/posterior evidence; no mode reselection"}
                    values[start:end] = m.ravel()
                values.flush()
                budget.check(True)
                pixel = exact_pixel_metrics(values, gt_flat, budget.check)
                selected_rows = [row_lookup[(*key, arm)] for key in keys]
                summaries.append({"dataset": ds, "class_name": cls, "arm": arm,
                                  **image_metrics(selected_rows), **pixel})
                print("EXACT_EVALUATE", ds, cls, arm, flush=True)
                budget.check()
            del values, gt_flat
            value_path.unlink()
            gt_path.unlink()
        global_macro = aggregate(summaries)
        pilot_macro = sum((aggregate(summaries, ds) for ds in sorted({x["dataset"] for x in summaries})), [])
        pairs, attributions_summary = paired_changes(rows, attrs)
        uncertainty = bootstrap(rows, budget.check)
        budget.check(True)
        calibration_tails = []
        for sc in contract["scope"]:
            ds, cls = sc["dataset"], sc["class_name"]
            for arm in ARMS:
                ordered = sorted(({"image": im, "score": float(scores[ds, cls, im]["scores"][arm])} for im in sc["calibration"]), key=lambda x: (x["score"], x["image"]))
                calibration_tails.append({"dataset": ds, "class_name": cls, "arm": arm, "q95": thresholds[f"{ds}/{cls}"][arm],
                                          "complete_scores": ordered, "top_two": ordered[-2:]})
        margin_report = []
        for sc in contract["scope"]:
            for arm in ARMS:
                rr = [r for r in rows if (r["dataset"], r["class_name"], r["arm"]) == (sc["dataset"], sc["class_name"], arm)]
                margin_report.append({"dataset": sc["dataset"], "class_name": sc["class_name"], "arm": arm,
                                      "min_abs_margin": min(abs(r["margin"]) for r in rr),
                                      "absolute_2e_5_critical_rows": [{"image": r["image"], "label": r["label"], "margin": r["margin"]} for r in rr if abs(r["margin"]) <= 2e-5],
                                      "note": "Diagnostic only; no threshold adjustment"})
        evaluation = {"status": "PASS_EXACT_SEALED_EVALUATOR", "stage": "development_replay", "summary": summaries,
                      "pilot_macro": pilot_macro, "global_macro": global_macro, "gates": gates(global_macro, pilot_macro),
                      "pixel_method": "Exact common descending score sort, tie grouped, AP step integral and ROC trapezoid; all normal pixels included",
                      "top1_tie_membership": "lowest row-major flat indices among boundary ties; no GT used",
                      "calibration_tails": calibration_tails, "decision_margins": margin_report,
                      "no_test_tuning": True, "historically_exposed": True,
                      "stage_b": "NOT_AUTHORIZED_NOT_RUN", "omitted": "AUPRO, robustness, full benchmark, isolated efficiency"}
        save(out / "evaluation.json", evaluation)
        save(out / "image_evaluation.json", rows)
        save(out / "paired_changes.json", pairs)
        save(out / "rescues_attribution.json", {"summary": attributions_summary, "changed_rows": pairs,
                                               "KL_dominated_rescues": [r for r in pairs if r["event"] == "rescued" and r["attribution"]["KL_dominated"]],
                                               "noGT_hotspot_rescues": [r for r in pairs if r["event"] == "rescued" and r["attribution"]["noGT_hotspot"]],
                                               "R_supported_rescues": [r for r in pairs if r["event"] == "rescued" and r["attribution"]["R_supported"]],
                                               "automatic_advance_gate": False,
                                               "mode_metadata": "Hash-bound runner diagnostics referenced where supplied; no mode reselection",
                                               "noGT_caveat": "No GT overlap does not automatically mean background; inspect normal product structure separately"})
        save(out / "image_bootstrap.json", uncertainty)
        # Seal again against concurrent/tardy writes: metrics must refer to the
        # same immutable scores, contract and map bytes validated before GT.
        for name, expected in seal["files"].items():
            require(sha(out / name) == expected, "Sealed identity changed during evaluation: " + name)
            budget.check()
        for entry in maps.values():
            payloads = [("path", "sha256"), ("baseline_path", "baseline_sha256")]
            if "diagnostics_path" in entry:
                payloads.append(("diagnostics_path", "diagnostics_sha256"))
            for name, hash_key in payloads:
                path = Path(entry[name])
                path = path if path.is_absolute() else out / path
                require(sha(path) == entry[hash_key], "Map payload changed during evaluation")
                budget.check()
        budget.check(True)
        save(out / "evaluation_seal.json", {"status": "EVALUATION_COMPLETE", "score_seal_sha256": sha(out / "score_seal.json"),
                                            "contract_sha256": sha(out / "contract.json"), "evaluator_sha256": sha(Path(__file__)),
                                            "files": {name: sha(out / name) for name in OUTPUTS},
                                            "workflow_deadline_unix": seal["workflow_deadline_unix"], "finished_unix": time.time()})
        return evaluation
    finally:
        shutil.rmtree(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    evaluate(args.output)
