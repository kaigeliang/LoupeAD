"""Verify the sealed scores and compute paired image-level operating points."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


ROOT = Path(__file__).resolve().parent
SCORES = ROOT / "scores"
INPUT = ROOT.parent / "related_baselines_20261117"
SHOTS = (1, 4)
SEEDS = (0, 1, 2)
ARMS = ("baseline", "paired", "shuffled")
PRIMARY = ("image_auroc", "recall_at_5pct_fp_budget")
METRICS = (*PRIMARY, "achieved_fpr", "recall_at_baseline_fp_budget", "baseline_budget_fpr",
           "q95_recall", "q95_fpr")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def write_table(name, records):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def seal(cells, manifest_hash):
    expected = {f: sha(ROOT / f) for f in ("score.py", "pairing.py", "protocol.md", "rgb_hashes.json")}
    expected.update(manifest=manifest_hash,
                    weight="c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998",
                    baseline_seals={"1": "8bf7e14b3500bd028789b84e575a0c0f82c8c19df733e51ce1c24138a7cdd851",
                                    "4": "5c246951aaa1ac43bd97e6c311a62e1b4cb998fa19b977cab3cbfb79c1c563eb"})
    assert set(p.stem for p in SCORES.glob("*.csv")) == set(cells)
    assert set(p.stem for p in SCORES.glob("*.json")) == set(cells)
    receipts = {}
    for name, cell in cells.items():
        path = SCORES / f"{name}.json"
        rec = read(path)
        assert rec["category"] == name and rec["identity"] == expected
        assert rec["scores_sha256"] == sha(SCORES / f"{name}.csv")
        assert rec["images"] == len(cell["test"]) + 20 and rec["score_rows"] == rec["images"] * 6
        assert rec["roi_nn_max_abs"] <= 2e-5
        for k in SHOTS:
            for s in SEEDS:
                assert rec["references"][f"{k}/{s}"] == cell["seeds"][str(s)][str(k)]["references"]
        receipts[name] = sha(path)
    data = dict(status="SCORES_SEALED", identity=expected, receipts=receipts)
    path = ROOT / "scores_seal.json"
    if path.exists():
        assert read(path) == data
    else:
        write_json(path, data)


def roc_counts(y, scores):
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    fps = np.rint(fpr * (~y).sum()).astype(int)
    tps = np.rint(tpr * y.sum()).astype(int)
    return dict(zip(fps.tolist(), tps.tolist()))


def matched(curves, cap):
    common = set.intersection(*(set(c) for c in curves.values()))
    fp = max(i for i in common if i <= cap)
    return fp, {a: curves[a][fp] for a in ARMS}


def verify_matched(y, scores, fp, tp):
    """Independent order-statistic computation, strict threshold at the next normal."""
    normals = np.sort(scores[~y])[::-1]
    threshold = normals[fp] if fp < len(normals) else -np.inf
    alarm = scores > threshold
    assert (int(alarm[~y].sum()), int(alarm[y].sum())) == (fp, tp)


def ranks_auc(y, scores):
    normals = np.sort(scores[~y])
    positives = scores[y]
    lower = np.searchsorted(normals, positives, side="left")
    upper = np.searchsorted(normals, positives, side="right")
    return float(np.mean((lower + upper) / (2 * len(normals))))


def load_scores(name, cell):
    with (SCORES / f"{name}.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == (len(cell["test"]) + 20) * len(SHOTS) * len(SEEDS)
    groups = {}
    for k in SHOTS:
        for s in SEEDS:
            rows = [r for r in records if (int(r["k"]), int(r["seed"])) == (k, s)]
            expected = cell["seeds"][str(s)][str(k)]["calibration"] + cell["test"]
            assert [r["image"] for r in rows] == expected and len(set(expected)) == len(rows)
            assert all(r["category"] == name and r["split"] == ("calibration" if i < 20 else "test")
                       for i, r in enumerate(rows))
            groups[k,s] = {a: np.array([float(r[a]) for r in rows]) for a in ARMS}
            assert all(np.isfinite(v).all() for v in groups[k,s].values())
    return groups


def cell_metrics(name, k, s, y, score):
    negative, positive = int((~y).sum()), int(y.sum())
    thresholds = {a: float(np.quantile(score[a][:20], .95, method="linear")) for a in ARMS}
    test = {a: score[a][20:] for a in ARMS}
    curves = {a: roc_counts(y, test[a]) for a in ARMS}
    cap = negative // 20
    baseline_alarm = test["baseline"] > thresholds["baseline"]
    qcap = int(baseline_alarm[~y].sum())
    fp, hits = matched(curves, cap)
    qfp, qhits = matched(curves, qcap)
    rows = []
    for a in ARMS:
        auroc = float(roc_auc_score(y, test[a]))
        assert abs(auroc - ranks_auc(y, test[a])) < 1e-12
        verify_matched(y, test[a], fp, hits[a])
        verify_matched(y, test[a], qfp, qhits[a])
        alarm = test[a] > thresholds[a]
        rows.append(dict(category=name, k=k, seed=s, arm=a, positives=positive, negatives=negative,
                         image_auroc=auroc, recall_at_5pct_fp_budget=hits[a]/positive,
                         achieved_fpr=fp/negative, fp_budget=cap, achieved_fp=fp, matched_tp=hits[a],
                         recall_at_baseline_fp_budget=qhits[a]/positive, baseline_budget_fpr=qfp/negative,
                         baseline_fp_budget=qcap, baseline_budget_fp=qfp, baseline_budget_tp=qhits[a],
                         threshold=thresholds[a], q95_recall=float(alarm[y].mean()),
                         q95_fpr=float(alarm[~y].mean()), q95_tp=int(alarm[y].sum()),
                         q95_fp=int(alarm[~y].sum())))
    return rows


def summarize(rows, cells):
    seed_rows, summary, effects = [], [], []
    table = {(r["category"], r["k"], r["seed"], r["arm"]): r for r in rows}
    draws = np.random.default_rng(20261120).integers(len(cells), size=(10000, len(cells)))
    for k in SHOTS:
        matrices = {}
        for a in ARMS:
            per_seed = [{"k": k, "seed": s, "arm": a} for s in SEEDS]
            macro = {"k": k, "arm": a}
            for m in METRICS:
                values = 100*np.array([[table[c,k,s,a][m] for s in SEEDS] for c in sorted(cells)])
                matrices[a,m] = values
                means = values.mean(0)
                for row, value in zip(per_seed, means, strict=True):
                    row[m] = float(value)
                macro[m] = float(means.mean())
                macro[m+"_sd"] = float(means.std(ddof=1))
            seed_rows.extend(per_seed)
            summary.append(macro)
        for other in ("baseline", "shuffled"):
            for m in METRICS:
                delta = matrices["paired",m] - matrices[other,m]
                classes = delta.mean(1)
                lo, hi = np.quantile(classes[draws].mean(1), [.025,.975])
                win = classes > 1e-9
                lose = classes < -1e-9
                effects.append(dict(k=k, contrast=f"paired_minus_{other}", metric=m,
                                    delta_pp=float(delta.mean()), ci_low_pp=float(lo), ci_high_pp=float(hi),
                                    class_wins=int(sum(win)), class_ties=int(sum(~(win|lose))),
                                    class_losses=int(sum(lose)),
                                    **{f"seed{s}_pp": float(delta[:,s].mean()) for s in SEEDS}))
    return seed_rows, summary, effects


def main():
    if (INPUT / "course_manifest.json").is_file():
        path = INPUT / "course_manifest.json"
        full = INPUT / "course_runtime/full_manifest.json"
        anchor_rel = Path("results.json")
    else:
        runtime = ROOT.parent / "hiad_course_20261117/course_runtime"
        path, full = runtime / "course_manifest.json", runtime / "full_manifest.json"
        anchor_rel = Path("main/results.json")
    assert sha(path) == "b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c"
    cells = read(path)["classes"]
    seal(cells, sha(path))
    assert sha(full) == "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    labels = {r["image"]: (r["class_name"], int(r["label"])) for r in read(full)["samples"]}
    anchors = {}
    anchor_hashes = {1: "52809c385594d5c53e2d6d3f590641767a5894bdc8033dbc8c5b845fdb892449",
                     4: "1a72140ecca8a72e97954f76011129d020daf1077f332d5380bc53e8b2adfba1"}
    for k in SHOTS:
        p = ROOT.parent / f"hicrop_v3_layer_control_k{k}_20261119" / anchor_rel
        assert sha(p) == anchor_hashes[k]
        anchors[k] = {(r["class"], r["seed"]): r for r in read(p)["records"] if r["arm"] == "v3_hicrop"}
    rows, errors = [], []
    for c, cell in sorted(cells.items()):
        assert all(labels[im][0] == c for im in cell["test"])
        y = np.array([labels[im][1] for im in cell["test"]], dtype=bool)
        for (k,s), scores in load_scores(c, cell).items():
            fresh = cell_metrics(c,k,s,y,scores)
            ref = anchors[k][c,s]
            baseline = fresh[0]
            assert baseline["arm"] == "baseline"
            for left, right in (("image_auroc","image_auroc"), ("q95_recall","recall"),
                                ("q95_fpr","fpr"), ("threshold","threshold")):
                errors.append(abs(baseline[left] - ref[right]))
            rows.extend(fresh)
    assert len(rows) == 216 and max(errors) <= 1e-10
    seeds, summary, effects = summarize(rows, cells)
    primary = [r for r in effects if r["metric"] in PRIMARY]
    assert len(primary) == 8
    expand = all(r["delta_pp"] > 0 for r in primary)
    write_table("class_seed_metrics.csv", rows)
    write_table("seed_metrics.csv", seeds)
    write_table("summary.csv", summary)
    write_table("paired_effects.csv", effects)
    report = dict(status="VERIFIED", test_images=sum(len(c["test"]) for c in cells.values()),
                  calibration_images=20*len(cells), class_seed_shot_cells=len(rows)//len(ARMS),
                  score_seal=sha(ROOT/"scores_seal.json"), evaluator_sha256=sha(Path(__file__)),
                  max_archived_baseline_error=max(errors), anchor_values_checked=len(errors),
                  reduced_5pct_fp_budgets=sum(r["achieved_fp"] != r["fp_budget"] for r in rows if r["arm"]=="baseline"),
                  primary_positive_comparisons=sum(r["delta_pp"] > 0 for r in primary),
                  primary_comparisons=len(primary), expand_2_8=expand)
    write_json(ROOT / "evaluation.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
