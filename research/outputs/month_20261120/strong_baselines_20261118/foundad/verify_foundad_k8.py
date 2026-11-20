"""Independently check sealed course image metrics and scored RGB identities."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

import numpy as np

from course_foundad_k8 import OUTPUT, SHOTS, protocol


def verify():
    ev = protocol()
    manifest = ev.load_manifest()
    assert ev.sha(ev.FULL) == ev.FULL_SHA
    full = {row["image"]: row for row in ev.json.loads(ev.FULL.read_text())["samples"]}
    result = ev.json.loads((OUTPUT / "results.json").read_text())
    seal = ev.json.loads((OUTPUT / "scores_sealed.json").read_text())
    assert result["scores_seal_sha256"] == ev.sha(OUTPUT / "scores_sealed.json")
    index = {(row["class"], row["k"]): row for row in result["cells"]}
    done = Counter()
    max_abs = 0.
    queries = set()

    def verify_rgb(name):
        return ev.sha(ev.DATA / "data" / name) == full[name]["image_audit"]["sha256"]

    for cls, cm in manifest.items():
        calibration = cm["seeds"]["0"]["4"]["calibration"]
        test = cm["test"]
        assert len(calibration) == 20 and all(full[name]["label"] == 0 for name in calibration)
        assert not queries.intersection(calibration + test)
        queries.update(calibration + test)
        label = np.array([bool(full[name]["label"]) for name in test])
        with np.load(OUTPUT / "scores" / f"{cls}.npz", allow_pickle=False) as z:
            assert z["ids"].tolist() == calibration + test and z["shots"].tolist() == list(SHOTS)
            scores = z["scores"].astype(np.float64)
        for j, k in enumerate(SHOTS):
            v = sorted(scores[j, :20])
            q95 = v[18] + .05 * (v[19] - v[18])
            values = scores[j, 20:]
            p, n = values[label], values[~label]
            pairs = p[:, None] - n[None, :]
            auc = (np.count_nonzero(pairs > 0) + .5 * np.count_nonzero(pairs == 0)) / pairs.size
            actual = (q95, auc, np.mean(p > q95), np.mean(n > q95))
            record = index[cls, k]
            expected = tuple(record[f] for f in ("threshold", "image_auroc", "recall", "fpr"))
            max_abs = max(max_abs, max(abs(x - y) for x, y in zip(actual, expected)))
            done[cls] += 1
    assert len(index) == sum(done.values()) == len(manifest) * len(SHOTS) and max_abs < 1e-12
    assert set(seal["classes"]) == set(done)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(verify_rgb, sorted(queries)))
    receipt = {"status": "PASS", "verified_query_rgb_sha256": len(queries),
               "image_metric_cells": sum(done.values()), "image_metric_max_abs": max_abs,
               "manifest_sha256": ev.MANIFEST_SHA, "full_manifest_sha256": ev.FULL_SHA}
    ev.write_json(OUTPUT / "image_identity_audit.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    verify()
