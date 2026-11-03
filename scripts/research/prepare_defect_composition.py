"""Freeze identities for the bounded multi-defect interaction diagnostic.

Selection uses existing dataset-role metadata only. The archive is read solely
to verify selected RGB/GT file bytes; this script never decodes image or mask
pixels, inspects defect shape/content, reads model scores, or runs a model.
The native-anomaly GT is privileged diagnostic input, not deployment input.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
DEFAULT_SOURCE = ROOT / "research/course/visa12_v1/manifest.json"
DEFAULT_OUTPUT = ROOT / "research/outputs/defect_composition_v1/input_manifest.json"
SEED = 17
EXPECTED_COUNTS = {"reference": 24, "synthetic_background": 24,
                   "normal_calibration": 48, "native_anomaly": 24}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def selected_identities(source: dict) -> list[tuple[str, dict]]:
    """Return prescribed selections, retaining RNG/stored/lexical order."""
    records = source["samples"]
    by_id = {row["image"]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("Source manifest contains duplicate image IDs")
    selected = []
    for category in CLASSES:
        train = sorted(row["image"] for row in records
                       if row["class_name"] == category
                       and row["role"] == "train" and row["label"] == 0)
        if len(train) < 4:
            raise ValueError(f"Insufficient train references: {category}")
        # A fresh generator for each class is part of the fixed selection rule.
        references = np.random.default_rng(SEED).choice(train, 4, replace=False).tolist()
        normal_fit = source["p3_normal_split"][category]["normal_fit"][:4]
        normal_threshold = source["p3_normal_split"][category]["normal_threshold"][:8]
        native = sorted(row["image"] for row in records
                        if row["class_name"] == category
                        and row["role"] == "test" and row["label"] == 1)[:4]
        for role, ids, count in (("reference", references, 4),
                                 ("synthetic_background", normal_fit, 4),
                                 ("normal_calibration", normal_threshold, 8),
                                 ("native_anomaly", native, 4)):
            if len(ids) != count or any(not isinstance(name, str) for name in ids):
                raise ValueError(f"Wrong sample count or ID type: {category}/{role}")
            for name in ids:
                row = by_id[name]
                if row["class_name"] != category or row["exposure"] != "old_six_development":
                    raise ValueError(f"Unexpected class or exposure: {name}")
                expected_label = int(role == "native_anomaly")
                expected_split = "test" if expected_label else "train"
                if row["label"] != expected_label or row["official_split"] != expected_split:
                    raise ValueError(f"Unexpected official split/label: {name}")
                expected_source_role = {"reference": "train", "native_anomaly": "test"}.get(role, "calibration")
                if row["role"] != expected_source_role:
                    raise ValueError(f"Unexpected source role: {name}")
                selected.append((role, row))
    ids = [row["image"] for _, row in selected]
    if len(ids) != len(set(ids)) or dict(Counter(role for role, _ in selected)) != EXPECTED_COUNTS:
        raise ValueError("Selection is not the required 120 disjoint IDs")
    return selected


def verify_member(archive: tarfile.TarFile, name: str, expected: dict) -> dict:
    """Hash an exact regular archive member; no extraction or pixel decoding."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != name:
        raise ValueError(f"Unsafe archive member: {name}")
    member = archive.getmember(name)
    if not member.isfile() or member.size != expected["bytes"]:
        raise ValueError(f"Wrong member type/size: {name}")
    handle = archive.extractfile(member)
    if handle is None:
        raise ValueError(f"Cannot read archive member: {name}")
    with handle:
        observed = sha256(handle.read())
    if observed != expected["sha256"]:
        raise ValueError(f"Frozen source byte SHA256 mismatch: {name}")
    return {"sha256": observed, "bytes": member.size}


def prepare(source_path: Path, archive_path: Path) -> dict:
    source_path = source_path.resolve()
    source_relative = source_path.relative_to(ROOT).as_posix()
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    selected = selected_identities(source)
    samples = []
    with tarfile.open(archive_path, "r:") as archive:
        selected_members = {row["image"] for _, row in selected}
        selected_members.update(row["mask"] for _, row in selected if row["mask"])
        occurrences = Counter(m.name for m in archive.getmembers() if m.name in selected_members)
        if set(occurrences) != selected_members or any(n != 1 for n in occurrences.values()):
            raise ValueError("Missing or duplicate selected archive members")
        for role, row in selected:
            image = verify_member(archive, row["image"], row["image_audit"])
            mask = None
            if role == "native_anomaly":
                if not row["mask"] or row["mask_audit"] is None:
                    raise ValueError(f"Missing native diagnostic GT metadata: {row['image']}")
                mask = verify_member(archive, row["mask"], row["mask_audit"])
            elif row["mask"] is not None or row["mask_audit"] is not None:
                raise ValueError(f"Unexpected mask for normal image: {row['image']}")
            samples.append({"role": role, "image": row["image"], "class_name": row["class_name"],
                            "sample_id": row["sample_id"], "source_role": row["role"],
                            "official_split": row["official_split"], "exposure": row["exposure"],
                            "label": row["label"], "image_sha256": image["sha256"],
                            "image_bytes": image["bytes"], "native_size_wh": row["image_audit"]["size_wh"],
                            "mask": row["mask"], "mask_sha256": mask["sha256"] if mask else None,
                            "mask_bytes": mask["bytes"] if mask else None})
    hashes = [sample["image_sha256"] for sample in samples]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Selected image bytes repeat across identities; do not replace samples adaptively")
    return {
        "schema": "defect-composition-input-manifest-v1",
        "source_manifest": source_relative, "source_manifest_sha256": sha256(source_bytes),
        "selection_script": Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "selection_script_sha256": sha256(Path(__file__).read_bytes()),
        "numpy_version": np.__version__, "seed": SEED, "classes": list(CLASSES),
        "selection_rules": {
            "reference": "Per class: sort source samples with role=train and label=0 by image ID; fresh np.random.default_rng(17).choice(sorted_ids, 4, replace=False); retain choice order.",
            "synthetic_background": "Per class: stored p3_normal_split[class].normal_fit[:4]; retain stored order.",
            "normal_calibration": "Per class: stored p3_normal_split[class].normal_threshold[:8]; retain stored order.",
            "native_anomaly": "Per class: sort source samples with role=test and label=1 by image ID, then [:4].",
            "sample_order": "Class order, then reference/synthetic_background/normal_calibration/native_anomaly role order.",
            "no_content_selection": "No model scores, decoded pixels, GT shape, defect count, size or location enter selection. No replacement after inspecting results."
        },
        "counts": EXPECTED_COUNTS | {"total_images": len(samples), "verified_gt_files": 24},
        "checks": {"all_image_ids_unique": True, "all_image_byte_hashes_unique": True,
                   "roles_pairwise_id_disjoint": True, "roles_pairwise_image_byte_disjoint": True,
                   "selected_archive_members_unique": True, "source_byte_hashes_verified": 144,
                   "all_normals_official_train": True, "all_native_anomalies_official_test": True,
                   "all_exposure_old_six_development": True,
                   "physical_specimen_or_acquisition_group_disjointness": "UNVERIFIED"},
        "archive": {"name": archive_path.name, "bytes": archive_path.stat().st_size,
                    "whole_archive_sha256_recomputed": False,
                    "access": "Read selected member bytes for hashes only; no extraction, image/GT decoding or content inspection."},
        "evidence_scope": "Previously exposed development only; native GT is privileged mechanism-diagnostic input, not a deployment input or independent confirmation.",
        "preparation": {"image_decodes": 0, "mask_decodes": 0, "model_forwards": 0,
                        "gpu_calls": 0, "training_updates": 0,
                        "existing_gt_metadata_read": "Mask path, source byte size and SHA256 only; GT geometry does not affect selection."},
        "samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Refusing to overwrite an existing input manifest")
    result = prepare(args.source_manifest, args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"status": "PREPARED_HASH_VERIFIED", "counts": result["counts"],
                      "manifest_sha256": sha256(args.out.read_bytes())}))


if __name__ == "__main__":
    main()
