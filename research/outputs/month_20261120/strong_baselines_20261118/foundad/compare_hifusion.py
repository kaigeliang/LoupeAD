"""Pair sealed FoundAD course results with the no-extra-fit HiFusion arm."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


SHOTS = (1, 2, 4)
FIELDS = ("image_auroc", "pixel_auroc", "pixel_ap", "aupro_030", "recall", "fpr")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def index(rows):
    result = {(r["class"], r["k"]): r for r in rows}
    assert len(result) == len(rows)
    return result


def compare(run, course):
    mf, full = course / "course_manifest.json", course / "full_manifest.json"
    image, pixel = course / "hifusion_image_results.json", course / "hifusion_pixel_results.json"
    fpath = run / "results.json"
    scores_path = run / "scores_sealed.json"
    smoke = read(run / "smoke.json")
    seal = read(scores_path)
    found, hi_i, hi_p = map(read, (fpath, image, pixel))
    m = read(mf)
    expected_sha = sha(mf)
    assert found["status"] == "COMPLETE_SELF_CHECKED" and found["seed"] == 0
    assert found["full_manifest_sha256"] == sha(full)
    assert found["pixel_bins"] == [65536, 131072] and hi_p["pixel_grid"] == 448
    assert found["pixel_evaluator_sha256"] == sha(course / "crop6_evaluate.py")
    assert all(r["manifest_sha256"] == expected_sha for r in (found, hi_i, hi_p, seal, smoke))
    assert found["scores_seal_sha256"] == sha(scores_path)
    assert hi_i["score_seal_sha256"] == hi_p["score_seal_sha256"]
    assert seal["status"] == "SCORES_SEALED" and smoke["status"] == "PASS"
    assert seal["shots"] == list(SHOTS) and seal["seed"] == 0 and seal["batch_size"] == smoke["batch_size"]
    assert hi_i["threshold"] == "q95 normal20 linear strict >"
    expected_keys = {(c, k) for c in m["classes"] for k in SHOTS}
    fi = index(found["cells"])
    ii = index([c for c in hi_i["cells"] if c["seed"] == 0 and c["k"] in SHOTS])
    pi = index([c for c in hi_p["cells"] if c["seed"] == 0 and c["k"] in SHOTS and c["arm"] == "HiFusion"])
    assert set(fi) == set(ii) == set(pi) == expected_keys and len(expected_keys) == 36
    assert set(seal["classes"]) == set(m["classes"])
    assert found["bin_review_count"] == 0 and not any(r["bin_review_required"] for r in pi.values())
    rows = []
    for cls, k in sorted(expected_keys, key=lambda x: (x[1], x[0])):
        fr, ip, pp = fi[cls, k], ii[cls, k]["arms"]["HiFusion"], pi[cls, k]["metrics"]
        sr = seal["classes"][cls]
        assert sr["queries"] == len(m["classes"][cls]["test"]) + 20
        assert fr["score_sha256"] == sr["score_sha256"] and fr["seed"] == 0
        assert sr["checkpoints"] == smoke["checkpoints"] and sr["script_sha256"] == smoke["script_sha256"]
        h = {**ip, **pp, "recall": ip["tp"] / ip["positives"], "fpr": ip["fp"] / ip["negatives"]}
        rows.append({"class": cls, "k": k, "seed": 0, **{
            f"{method}_{metric}": val
            for metric in FIELDS
            for method, val in (("foundad", fr[metric]), ("hifusion", h[metric]), ("hifusion_minus_foundad", h[metric] - fr[metric]))
        }})
    with (run / "paired_hifusion.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    result = {}
    for k in SHOTS:
        sub = [r for r in rows if r["k"] == k]
        result[k] = {}
        for method in ("foundad", "hifusion", "hifusion_minus_foundad"):
            result[k][method] = {f: statistics.mean(r[f"{method}_{f}"] for r in sub) for f in FIELDS}
        for metric in FIELDS:
            assert abs(result[k]["foundad"][metric] - found["summary"]["visa12"][str(k)][metric]) < 1e-12
        result[k]["pixel_ap_hifusion_wins_of_12"] = sum(r["hifusion_minus_foundad_pixel_ap"] > 0 for r in sub)
    payload = {"status": "PAIRED_36_CELLS", "seed": 0, "manifest_sha256": expected_sha,
               "foundad_results_sha256": sha(fpath), "hifusion_image_results_sha256": sha(image),
               "hifusion_pixel_results_sha256": sha(pixel), "foundad_max_histogram_delta": found["bin_max_delta"],
               "hifusion_max_histogram_delta": max(r["bin_max_delta"] for r in pi.values()), "summary": result}
    (run / "paired_hifusion_summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("course", type=Path)
    a = p.parse_args()
    compare(a.run, a.course)
