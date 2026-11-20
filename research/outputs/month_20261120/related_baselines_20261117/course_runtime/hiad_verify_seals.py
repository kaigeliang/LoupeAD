"""Verify the atomic seals for the original or the low-detail TAI matrix."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def verify(root, arm, require_full):
    manifest = json.loads((root / "course_runtime/course_manifest.json").read_text())
    expected = {
        f"{category}_s{seed}_k{shot}": (index % 4, cls["seeds"][str(seed)][str(shot)]["calibration"] + cls["test"])
        for index, (category, cls, seed, shot) in enumerate(
            (category, cls, seed, shot)
            for category, cls in manifest["classes"].items()
            for seed in manifest["seeds"]
            for shot in manifest["shots"]
        )
    }
    log_files = (root / "logs").glob("hiad-gpu?.log" if arm == "original" else "hiad-low-gpu?.log")
    directories = [root / ("outputs" if arm == "original" else "outputs_low_detail")]
    if arm == "original" and (root / "outputs_original_resume").exists():
        directories.append(root / "outputs_original_resume")
        log_files = list(log_files) + list((root / "logs").glob("hiad-resume-gpu?.log"))
    paths = sorted(path for directory in directories for path in directory.glob("*/scores.npz"))
    seals = {}
    for log_file in log_files:
        for gpu, cls, seed, shot, digest in re.findall(
            r"^TAI_HIAD_COMPLETE (\d) (\w+) (\d) (\d) ([a-f0-9]{64})$",
            log_file.read_text(errors="replace"),
            re.MULTILINE,
        ):
            key = f"{cls}_s{seed}_k{shot}"
            assert key in expected and int(gpu) == expected[key][0], (log_file, key, gpu)
            assert key not in seals, (log_file, key, "duplicate seal")
            seals[key] = digest
    receipt = {}
    for path in paths:
        key = path.parent.name
        assert key in expected and key not in receipt, path
        if key not in seals and not require_full:
            continue  # producer may still be hashing its newly renamed file
        with path.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        assert actual == seals[key], path
        with np.load(path, allow_pickle=False) as data:
            expected_ids = expected[key][1]
            assert data["ids"].tolist() == expected_ids, path
            scores, maps = data["scores"], data["maps"]
            assert scores.dtype == maps.dtype == np.float32, path
            assert scores.shape == (len(expected_ids),) and maps.shape == (len(expected_ids), 448, 448), path
            assert np.isfinite(scores).all() and np.isfinite(maps).all(), path
        receipt[key] = actual
    if require_full:
        assert receipt.keys() == expected.keys() == seals.keys(), "incomplete sealed matrix"
    return {"arm": arm, "verified": len(receipt), "expected": len(expected), "sha256": receipt}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("original", "low"))
    parser.add_argument("--require-full", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(Path(__file__).resolve().parent.parent, args.arm, args.require_full), indent=2))
