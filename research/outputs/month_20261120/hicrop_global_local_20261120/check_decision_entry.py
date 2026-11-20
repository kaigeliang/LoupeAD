"""Check the deployable RGB-to-score entry against the sealed public VisA predictions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(gpu, receipt):
    pub = ROOT / "public"
    rgb = ROOT.parent / "hiad_course_20261117/data"
    category = "candle"
    data = json.loads((pub / "manifest.json").read_bytes())["classes"][category]
    pred = pub / "predictions" / category
    spec = json.loads((pred / "complete.json").read_bytes())
    seal = json.loads((pub / "metrics/seal.json").read_bytes())
    assert digest(pred / "complete.json") == seal["classes"][category]
    assert all(digest(pred / name) == value for name, value in spec["files"].items())
    cell = next(c for c in data["cells"] if (c["k"], c["seed"]) == (1, 42))
    j = spec["cells"].index(cell)
    queries = [data["test"][0], data["test"][-1]]
    paths = [*cell["references"], *queries]
    assert all(digest(rgb / p) == data["sha256"][p] for p in paths)
    maps = np.load(pred / "heat.npy", mmap_mode="r")
    with np.load(pred / "scores.npz") as archive:
        names = archive["ids"].tolist()
        methods = archive["methods"].tolist()
        scores = archive["scores"]
    observations = []
    with tempfile.TemporaryDirectory(dir=ROOT / "scratch") as directory:
        destination = Path(directory) / "result"
        subprocess.run([sys.executable, str(ROOT / "predict_decision.py"), "--gpu", gpu,
                        "--seed", "0", "--category", category, "--output", str(destination),
                        "--reference", *[str(rgb / n) for n in cell["references"]],
                        "--query", *[str(rgb / n) for n in queries]], check=True)
        result = json.loads((destination / "predictions.json").read_bytes())
        assert result["reference_group_sizes"] == [1]
        assert [r["sha256"] for r in result["references"]] == [data["sha256"][n] for n in cell["references"]]
        for name, row in zip(queries, result["queries"], strict=True):
            i = names.index(name)
            assert row["input_sha256"] == data["sha256"][name]
            assert digest(destination / row["prediction"]) == row["sha256"]
            with np.load(destination / row["prediction"]) as native:
                visual = float(native["visual_score"])
                combined = float(native["image_score"])
                assert visual == row["visual_score"] and combined == row["score"]
                za, zb = [float(native[n]) for n in ("z_free", "z_ref")]
                mean_logit = (za + zb) * .5
                expected = visual * np.exp(-.5 * np.logaddexp(0., -mean_logit))
                target = maps[i, j, spec["methods"].index("hicrop")]
                rms = np.linalg.norm(native["heatmap"] - target) / np.linalg.norm(target)
            visual_expected = float(scores[i, j, methods.index("hicrop")])
            combined_release = float(scores[i, j, methods.index("hicrop_verdict")])
            assert np.isclose(combined, expected, rtol=1e-6, atol=1e-12)
            assert rms < 1e-3 and np.isclose(visual, visual_expected, rtol=5e-4)
            observations.append(dict(query=name, visual=visual, archive_visual=visual_expected,
                                     visual_relative=abs(visual / visual_expected - 1),
                                     heatmap_relative_rms=float(rms), combined=combined,
                                     combined_release=combined_release,
                                     combined_relative=abs(combined / combined_release - 1),
                                     z_free=za, z_ref=zb))
    receipt.write_text(json.dumps(dict(dataset="visa", category=category, k=1, author_seed=42,
                                      normal_references=cell["references"], examples=observations,
                                      snapshot=result["decision_revision"],
                                      entry=digest(ROOT / "predict_decision.py")), indent=2) + "\n")
    print("RGB_DECISION_ENTRY_VERIFIED", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.gpu, args.output)
