"""Independently check the histogram operating point with exact float32 scores."""
from area_replay_visa840_v1 import AREA, CUTS, LIMITS
from common import *


def main():
    manifest, rows, source, rgb, _, ev, hashes = setup("visa840")
    cls, seed = "candle", 0
    ids = manifest["classes"][cls]["test"]
    bins = [([], []) for _ in AREA]
    backgrounds = np.empty(len(ids) * 448 ** 2, dtype=np.float32)
    counts = np.zeros(len(AREA), dtype=int)
    end = 0
    for im in ids:
        gt = mask(rgb, rows[im])
        lab, num, sizes, weights = ev.components(gt)
        groups = np.searchsorted(LIMITS, sizes[1:], side="left")
        counts += np.bincount(groups, minlength=len(AREA))
        with np.load(source / cls / key(im), allow_pickle=False) as z:
            assert z["image"].item() == im
            mp = z[f"s{seed}_r840"]
        bg = mp[~gt]
        backgrounds[end:end + len(bg)] = bg
        end += len(bg)
        groups_per_pixel = groups[lab[gt] - 1]
        vals = mp[gt]
        for j, (val, weight) in enumerate(bins):
            sel = groups_per_pixel == j
            val.append(vals[sel])
            weight.append(weights[sel])
    backgrounds = backgrounds[:end]
    data = read(Path("area_visa840/candle.json"))
    positive = [(np.concatenate(x), np.concatenate(w)) for x,w in bins]
    audits = []
    for fpr in CUTS:
        target = fpr * end
        kth = end - int(np.ceil(target))
        backgrounds.partition(kth)
        cutoff = backgrounds[kth]
        gt = int((backgrounds > cutoff).sum())
        eq = int((backgrounds == cutoff).sum())
        acceptance = (target - gt) / eq
        assert 0. <= acceptance <= 1.
        records = {r["area_bin"]:r for r in data["cells"] if r["seed"]==seed and r["fpr"]==fpr}
        for j, area in enumerate(AREA):
            row = records[area]
            assert row["negative_pixels"] == end and row["components"] == counts[j]
            if not counts[j]:
                continue
            x, w = positive[j]
            exact = (w[x > cutoff].sum() + acceptance * w[x == cutoff].sum()) / counts[j]
            diff = abs(exact - row["coverage"])
            assert diff <= .002, (fpr, area, diff)
            audits.append({"fpr":fpr,"area_bin":area,"exact_coverage":float(exact),"hist_coverage":row["coverage"],
                           "coverage_abs_error":float(diff), "exact_score_boundary":float(cutoff),
                           "exact_score_boundary_acceptance":float(acceptance)})
    receipt = {"status":"PASS","dataset":"visa","k":4,"arm":"Whole840","class":cls,"seed":seed,
               "negative_pixels":end,"audit_script_sha256":sha(Path(__file__)),
               "class_replay_sha256":sha(Path("area_visa840/candle.json")),
               "max_abs_diff":max(r["coverage_abs_error"] for r in audits),"checks":audits}
    save(Path("exact_840_audit.json"), receipt)
    print(receipt["status"], receipt["max_abs_diff"], flush=True)


if __name__ == "__main__":
    main()
