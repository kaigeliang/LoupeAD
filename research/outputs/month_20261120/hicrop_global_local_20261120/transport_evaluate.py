"""Join the frozen structural scores to the two-encoder image scores before reading labels."""
import argparse
from pathlib import Path

import numpy as np

from evaluate import IMG, aggregate, csv_out, image_stats, truth
from score import CROSS, HERE, METHODS, SEEDS, core, manifest


SHOTS = (1, 2, 4, 8)
ARMS = ("hicrop_global", "hicrop_transport", "hicrop_nn", "transport", "symmetric_nn")


def score(dataset, spec, manifest_hash, dest):
    source = HERE / "transport_scores" / dataset
    audit = HERE / "visa_rgb_allshots.json" if dataset == "visa" else CROSS / "mvtec/image_hashes.json"
    receipts = {}
    all_seals = {}
    for path in HERE.glob(f"seal_{dataset}_*.json"):
        for name, checksum in core.read(path).items():
            if name in all_seals:
                assert all_seals[name] == checksum
            all_seals[name] = checksum
    for cat, meta in spec.items():
        path = source / f"{cat}.npz"
        index = core.read(source / f"{cat}.json")
        expected = {"method": core.sha(HERE / "transport_protocol.md"), "source": core.sha(HERE / "transport.py"),
                    "hashes": core.sha(audit), "manifest": manifest_hash}
        assert all(index["identity"][key] == value for key, value in expected.items())
        assert index["category"] == cat and index["hash"] == core.sha(path)
        assert 0 <= index["max_marginal_error"] < .0011
        with np.load(path) as data:
            names = data["ids"].tolist()
            assert tuple(data["shots"]) == SHOTS and tuple(data["seeds"]) == SEEDS
            assert tuple(data["fields"]) == ("transport", "symmetric_nn", "forward_nn", "reverse_nn")
            structural = data["scores"].astype(np.float64)
        assert structural.shape == (len(names), len(SHOTS), len(SEEDS), 4)
        assert np.isfinite(structural).all() and (structural >= 0).all()
        for ki, k in enumerate(SHOTS):
            base = HERE / "predictions" / dataset / cat / f"k{k}"
            identity = base / "complete.json"
            assert core.sha(identity) == all_seals[str(identity.relative_to(HERE))]
            parent = core.read(identity)
            assert parent["query_ids"] == names == meta["seeds"]["0"][str(k)]["calibration"] + meta["test"]
            assert index["refs"][f"{k}/0"] == parent["references"][0]
            for s in SEEDS:
                assert index["refs"][f"{k}/{s}"] == parent["references"][s] == meta["seeds"][str(s)][str(k)]["references"]
            assert core.sha(base / "scores.npz") == parent["files"]["scores.npz"]
            with np.load(base / "scores.npz") as data:
                assert data["ids"].tolist() == names and tuple(data["fields"]) == METHODS
                old = data["scores"]
            local = old[:, :, METHODS.index("local_soft")]
            whole = old[:, :, METHODS.index("whole_subspace")]
            signal = local * whole
            ot, nn = structural[:, ki, :, 0], structural[:, ki, :, 1]
            baseline = old[:, :, METHODS.index("hicrop_global")]
            assert np.allclose(baseline, np.sqrt(signal), rtol=1e-12, atol=1e-12)
            values = np.stack([baseline, np.cbrt(signal*ot), np.cbrt(signal*nn), ot, nn], axis=-1)
            output = dest / f"{cat}_k{k}.npz"
            np.savez(output, ids=names, fields=ARMS, scores=values)
            receipts[output.name] = {"scores": core.sha(output), "structure": index["hash"],
                                    "readout": core.sha(identity)}
    core.save(dest / "seal.json", dict(cells=receipts, protocol=core.sha(HERE / "transport_protocol.md"),
                                       evaluator=core.sha(__file__)))


def evaluate(dataset, spec, dest):
    seal = core.read(dest / "seal.json")
    _, labels = truth(dataset)
    rows = []
    for cat, meta in spec.items():
        ids = meta["test"]
        y = np.array([labels[n][0] for n in ids], dtype=bool)
        for k in SHOTS:
            path = dest / f"{cat}_k{k}.npz"
            assert core.sha(path) == seal["cells"][path.name]["scores"]
            with np.load(path) as data:
                assert data["ids"].tolist()[20:] == ids and tuple(data["fields"]) == ARMS
                values = data["scores"]
            for s in SEEDS:
                stats = image_stats(y, values[:,s,:])
                for method, numbers in zip(ARMS, stats, strict=True):
                    rows.append(dict(dataset=dataset, category=cat, k=k, seed=s, method=method, **numbers))
    csv_out(dest / "per_class_seed.csv", rows)
    draws = aggregate(rows, ("dataset", "k", "method", "seed"), IMG)
    csv_out(dest / "per_seed.csv", draws)
    summary = aggregate(draws, ("dataset", "k", "method"), IMG)
    for row in summary:
        group = [r for r in draws if (r["k"], r["method"]) == (row["k"], row["method"])]
        assert len(group) == len(SEEDS)
        row.update({m+"_sd":float(np.std([r[m] for r in group], ddof=1)) for m in IMG})
    csv_out(dest / "summary.csv", summary)
    core.save(dest / "verified.json", dict(seal=core.sha(dest / "seal.json"), cells=len(spec)*len(SHOTS)*len(SEEDS),
                                            summary=core.sha(dest / "summary.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("visa", "mvtec"))
    args = parser.parse_args()
    spec, checksum = manifest(args.dataset)
    output = HERE / "metrics" / ("transport_" + args.dataset)
    output.mkdir(parents=True, exist_ok=True)
    score(args.dataset, spec, checksum, output)
    evaluate(args.dataset, spec, output)
