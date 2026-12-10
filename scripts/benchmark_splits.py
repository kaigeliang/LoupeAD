"""Reference selections shared by the published course benchmarks."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=2)
def _manifest(dataset: str) -> dict:
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "splits" / f"{dataset}.json"
    return json.loads(path.read_text())


def _dataset_for_category(category: str, dataset: str) -> str:
    if dataset != "auto":
        return dataset
    return next((name for name in ("visa", "mvtec") if category in _manifest(name)["classes"]), "custom")


def validate_test_split(
    category: str, test_images: list[Path], labels: np.ndarray, dataset: str = "auto",
    *, allow_subset: bool = False,
) -> None:
    """Verify test identities and labels, requiring complete coverage except for explicit subset runs."""
    dataset = _dataset_for_category(category, dataset)
    if dataset == "custom":
        return
    classes = _manifest(dataset)["classes"]
    if category not in classes:
        raise ValueError(f"{category} is absent from the published {dataset} split")

    def identity(path: Path, anomaly: bool) -> tuple[str, str, bool]:
        # MVTec reuses file numbers across defect folders. VisA's 1cls folders are good/bad.
        return (path.parent.name if dataset == "mvtec" else "", path.name, bool(anomaly))

    expected = {identity(Path(row["image"]), row["anomaly"]) for row in classes[category]["test"]}
    observed = {identity(path, bad) for path, bad in zip(test_images, labels, strict=True)}
    missing, extra = sorted(expected - observed), sorted(observed - expected)
    if extra or (missing and not allow_subset) or len(test_images) != len(observed):
        raise ValueError(f"{category}: official test set mismatch; missing {len(missing)} {missing[:1]}, "
                         f"unexpected {len(extra)} {extra[:1]}, duplicate files {len(test_images) - len(observed)}")


def reference_draws(
    category: str, cal_normals: list[Path], ref_pool: list[Path], shots: list[int],
    seeds: list[int], dataset: str = "auto",
) -> dict[tuple[int, int], list[Path]]:
    """Resolve (shot, seed) to exact train/good files, or draw for a custom dataset."""
    if not shots or min(shots) < 1 or not seeds:
        raise ValueError("Specify positive shot counts and at least one seed")
    dataset = _dataset_for_category(category, dataset)
    if dataset == "custom":
        max_k = max(shots)
        if len(ref_pool) < max_k:
            raise ValueError(f"{category}: only {len(ref_pool)} non-calibration training images for {max_k} shots")
        result = {}
        for seed in seeds:
            digest = hashlib.sha256(f"{seed}:{category}".encode()).digest()
            rng = np.random.default_rng(int.from_bytes(digest[:4], "little"))
            refs = [ref_pool[i] for i in rng.choice(len(ref_pool), size=max_k, replace=False)]
            for k in shots:
                result[k, seed] = refs[:k]
        return result

    manifest = _manifest(dataset)
    if category not in manifest["classes"]:
        raise ValueError(f"{category} is absent from the published {dataset} split")
    entries = manifest["classes"][category]
    expected_cal = [Path(name).name for name in entries["calibration"]]
    if [p.name for p in cal_normals] != expected_cal:
        raise ValueError(f"{category}: reserved calibration files differ from the published {dataset} split")
    # VisA's 1cls preparation copies raw files into train/good with their original basename.
    available = {p.name: p for p in ref_pool}
    excluded = set(expected_cal)
    cells = dict(zip(map(tuple, manifest["cells"]), entries["references"], strict=True))
    result = {}
    for seed in seeds:
        for k in shots:
            if (k, seed) not in cells:
                raise ValueError(f"{dataset} has no published {k}-shot seed-{seed} draw; use --dataset custom for new draws")
            names = [Path(name).name for name in cells[k, seed]]
            if len(set(names)) != k or len(names) != k or excluded.intersection(names):
                raise ValueError(f"{category}: invalid published references for {k}-shot seed {seed}")
            missing = [name for name in names if name not in available]
            if missing:
                raise FileNotFoundError(f"{category}: missing published train/good reference(s): {', '.join(missing)}")
            result[k, seed] = [available[name] for name in names]
    return result
