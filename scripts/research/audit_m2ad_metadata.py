#!/usr/bin/env python3
"""Audit pinned public M2AD metadata without fetching images or mask files.

This verifies logical manifest identities, not distinct physical specimens or
file availability inside the large image archives. It never uses detectable.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
from typing import BinaryIO
import urllib.request
import zipfile


REPO = "ChengYuQi99/M2AD"
REVISION = "05abc5d03167354a7ef98541236b5c0bd00abadf"
NETWORK_LIMIT = 5_000_000
EXPANDED_LIMIT = 64 * 1024 * 1024
MEMBER = "meta_unsupervised.json"
VIEWS = tuple(f"{i:03d}" for i in range(0, 360, 30))
LIGHTS = tuple(f"{i:02d}" for i in range(1, 11))
FIELDS = {
    "img_path", "view", "illumination", "object_name", "object_anomaly",
    "image_anomaly", "cls_name", "mask_path", "seg_path", "detectable",
}
IMAGE_PATH = re.compile(
    r"(?P<category>[A-Za-z][A-Za-z0-9_-]*)/(?P<status>Good|NG)/"
    r"(?P<specimen>[A-Za-z0-9][A-Za-z0-9_-]*)/A(?P<view>[0-9]{3})_I(?P<light>[0-9]{2})\.png"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bounded_read(stream: BinaryIO, limit: int) -> bytes:
    """Apply a hard body limit even when Content-Length is missing or false."""
    if limit <= 0:
        raise ValueError("size limit must be positive")
    chunks = []
    size = 0
    while True:
        chunk = stream.read(min(65536, limit + 1 - size))
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)
        size += len(chunk)
        if size > limit:
            raise ValueError(f"input exceeds {limit} byte limit")


def validate_relative_path(value: str) -> None:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("invalid relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in ("", ".", "..") for p in value.split("/")):
        raise ValueError("unsafe relative path")
    if ":" in value:
        raise ValueError("URI/drive paths are not allowed")


def logical_identity(path: str) -> tuple[str, str, str]:
    validate_relative_path(path)
    match = IMAGE_PATH.fullmatch(path)
    if match is None:
        raise ValueError(f"unexpected M2AD image path: {path!r}")
    return match["category"], match["status"], match["specimen"]


def unpack_metadata(data: bytes) -> tuple[dict, dict]:
    if len(data) > NETWORK_LIMIT:
        raise ValueError("archive exceeds download limit")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
        if len(members) != 1:
            raise ValueError("expected exactly one metadata JSON member")
        member = members[0]
        validate_relative_path(member.filename)
        if member.filename != MEMBER or member.is_dir():
            raise ValueError("archive is not the expected metadata-only archive")
        if stat.S_ISLNK(member.external_attr >> 16) or member.flag_bits & 1:
            raise ValueError("symlink/encrypted metadata member is not allowed")
        if member.file_size > EXPANDED_LIMIT:
            raise ValueError("metadata exceeds decompressed size limit")
        with archive.open(member) as stream:
            raw = bounded_read(stream, EXPANDED_LIMIT)
        if len(raw) != member.file_size:
            raise ValueError("metadata length mismatch")
    metadata = json.loads(raw)
    if not isinstance(metadata, dict):
        raise ValueError("metadata root must be an object")
    return metadata, {"member": MEMBER, "bytes": len(raw), "sha256": sha256(raw)}


def audit_metadata(metadata: dict) -> dict:
    if set(metadata) != {"train", "test"}:
        raise ValueError("expected exactly train/test splits")
    groups: dict = defaultdict(set)
    light_groups: dict = defaultdict(set)
    masks: dict = defaultdict(set)
    split_ids: dict = {"train": set(), "test": set()}
    image_ids: set[str] = set()
    category_counts: dict = {}
    schema_variants: Counter = Counter()
    for split in ("train", "test"):
        categories = metadata[split]
        if not isinstance(categories, dict) or not categories:
            raise ValueError("each split must contain categories")
        category_counts[split] = {}
        for category, rows in sorted(categories.items()):
            if not isinstance(rows, list) or not rows:
                raise ValueError("each category must contain metadata rows")
            local_ids: set = set()
            status_rows: Counter = Counter()
            for row in rows:
                if not isinstance(row, dict) or not FIELDS.issubset(row):
                    raise ValueError("required metadata fields missing")
                schema_variants[tuple(sorted(row))] += 1
                identity = logical_identity(row["img_path"])
                match = IMAGE_PATH.fullmatch(row["img_path"])
                assert match is not None
                if identity[0] != category or row["cls_name"] != category:
                    raise ValueError("category/path mismatch")
                if row["object_name"] != identity[2]:
                    raise ValueError("specimen/path mismatch")
                if row["view"] != match["view"] or row["illumination"] != match["light"]:
                    raise ValueError("view/illumination path mismatch")
                if row["view"] not in VIEWS or row["illumination"] not in LIGHTS:
                    raise ValueError("unexpected capture condition")
                # Object labels are read only to validate dataset roles. Do not
                # inspect image_anomaly/detectable values or follow mask paths.
                if type(row["object_anomaly"]) is not int or row["object_anomaly"] != (identity[1] == "NG"):
                    raise ValueError("object role label/path mismatch")
                if split == "train" and identity[1] != "Good":
                    raise ValueError("anomalous object in normal training split")
                if identity in split_ids["test" if split == "train" else "train"]:
                    raise ValueError("logical specimen overlaps train/test")
                if row["img_path"] in image_ids:
                    raise ValueError("duplicate image identity")
                for field in ("mask_path", "seg_path"):
                    if not isinstance(row[field], str):
                        raise ValueError("mask/seg path must be a string")
                    if row[field]:
                        validate_relative_path(row[field])
                image_ids.add(row["img_path"])
                split_ids[split].add(identity)
                local_ids.add(identity)
                status_rows[identity[1]] += 1
                groups[(split, identity)].add((row["view"], row["illumination"]))
                light_key = (split, identity, row["view"])
                light_groups[light_key].add(row["illumination"])
                masks[light_key].add(row["mask_path"])
            category_counts[split][category] = {
                "image_rows": len(rows), "logical_specimens": len(local_ids),
                "normal_specimens": sum(x[1] == "Good" for x in local_ids),
                "anomalous_specimens": sum(x[1] == "NG" for x in local_ids),
                "rows_by_status": dict(sorted(status_rows.items())),
            }
    expected = {(view, light) for view in VIEWS for light in LIGHTS}
    complete = sum(captures == expected for captures in groups.values())
    complete_lights = sum(lights == set(LIGHTS) for lights in light_groups.values())
    train_directories = {(c, n) for c, _s, n in split_ids["train"]}
    test_directories = {(c, n) for c, _s, n in split_ids["test"]}
    return {
        "status": "METADATA_AUDITED_PHYSICAL_IDENTITY_UNVERIFIED",
        "schema": [{"fields": list(keys), "rows": count} for keys, count in sorted(schema_variants.items())],
        "counts": {
            "image_rows": len(image_ids), "logical_specimens": len(groups),
            "specimens_by_split": {split: len(ids) for split, ids in split_ids.items()},
            "categories": category_counts,
        },
        "logical_train_test_disjointness": {"status": "PASS", "overlap": 0,
            "identity_definition": "category/Good-or-NG/specimen-directory"},
        "physical_train_test_disjointness": {"status": "UNVERIFIED",
            "cross_split_category_directory_id_collisions_ignoring_status": len(train_directories & test_directories),
            "reason": "No verified mapping of Good/NG directories to distinct physical specimens; directory-name overlap or non-overlap is not proof of physical identity."},
        "capture_stacks": {
            "status": "PASS" if complete == len(groups) else "INCOMPLETE",
            "expected_views": list(VIEWS), "expected_lights": list(LIGHTS),
            "complete_12_by_10_logical_specimens": complete,
            "incomplete_logical_specimens": len(groups) - complete,
            "complete_10_light_specimen_view_groups": complete_lights,
            "incomplete_light_groups": len(light_groups) - complete_lights,
            "mask_path_consistent_across_light_groups": sum(len(paths) == 1 for paths in masks.values()),
            "scope": "Manifest claims only; image/mask bytes and archive contents were not accessed."},
        "numerical_photometric_calibration": {"status": "UNVERIFIED",
            "reason": "Audited schema has illumination identifiers but no numerical radiometric/directional calibration. No claim about uninspected archives."},
        "exposure": {
            "all_manifest_rows_parsed": True, "normal_anomalous_object_roles_read": True,
            "image_anomaly_and_detectable_values_used": False,
            "detectable_used_for_selection_or_ground_truth": False,
            "mask_and_segmentation_path_strings_read": True,
            "images_downloaded": 0, "mask_or_segmentation_files_downloaded": 0,
            "model_forwards": 0, "sample_or_category_selection": "NONE",
            "note": "The JSON contains public test object/image labels and model-derived detectable fields. Bytes were downloaded/parsed; only path roles/object labels and schema are audited, never image labels or detectable values."},
        "blockers": [
            "Physical specimen mapping across Good/NG and train/test is unverified.",
            "Numerical acquisition/photometric calibration is unverified.",
            "Manifest completeness does not verify image availability or light-specific defect visibility.",
        ],
    }


def fetch_cached(url: str, path: Path) -> bytes:
    """Cache bounded source bytes exclusively; existing bytes are never replaced."""
    if path.is_symlink():
        raise ValueError("source cache may not be a symlink")
    if path.exists():
        with path.open("rb") as stream:
            return bounded_read(stream, NETWORK_LIMIT)
    request = urllib.request.Request(url, headers={"User-Agent": "M2AD-metadata-audit/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        length = response.headers.get("Content-Length")
        if length is not None and int(length) > NETWORK_LIMIT:
            raise ValueError("HTTP response exceeds download size limit")
        data = bounded_read(response, NETWORK_LIMIT)
    with path.open("xb") as stream:
        stream.write(data)
    return data


def collect_sources(cache_dir: Path, revision: str) -> tuple[dict, list[dict], dict]:
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("a full 40-character commit revision is required")
    if cache_dir.is_symlink():
        raise ValueError("cache directory may not be a symlink")
    cache_dir.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/api/datasets/{REPO}"
    sources = []

    def get(name: str, url: str) -> bytes:
        raw = fetch_cached(url, cache_dir / f"{revision}_{name}")
        sources.append({"name": name, "url": url, "revision": revision,
                        "bytes": len(raw), "sha256": sha256(raw)})
        return raw

    info = json.loads(get("api_info.json", f"{base}/revision/{revision}"))
    if info.get("sha") != revision or info.get("id") != REPO:
        raise ValueError("API identity/revision mismatch")
    tree = json.loads(get("api_tree.json", f"{base}/tree/{revision}?recursive=false&limit=100"))
    if not isinstance(tree, list):
        raise ValueError("invalid repository tree")
    entries = [entry for entry in tree if entry.get("path") == "jsons.zip"]
    if len(entries) != 1 or entries[0].get("type") != "file":
        raise ValueError("metadata archive not uniquely identified in pinned tree")
    entry = entries[0]
    if not isinstance(entry.get("size"), int) or entry["size"] > NETWORK_LIMIT:
        raise ValueError("metadata archive tree size exceeds limit")
    raw = get("jsons.zip", f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/jsons.zip")
    if len(raw) != entry["size"]:
        raise ValueError("archive size differs from pinned tree")
    if entry.get("lfs", {}).get("oid") != sha256(raw):
        raise ValueError("archive SHA256 differs from pinned LFS object")
    metadata, member = unpack_metadata(raw)
    return metadata, sources, member


def write_receipt(path: Path, receipt: dict) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite receipt: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("--out must be a new path")
    repo_root = Path(__file__).resolve().parents[2]
    if args.cache_dir.resolve().is_relative_to(repo_root):
        parser.error("source metadata cache must be outside the repository")
    metadata, sources, member = collect_sources(args.cache_dir, args.revision)
    receipt = audit_metadata(metadata)
    receipt.update({"audit_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "dataset": REPO, "revision": args.revision, "sources": sources,
                    "metadata_member": member, "network_response_limit_bytes": NETWORK_LIMIT,
                    "metadata_expanded_limit_bytes": EXPANDED_LIMIT,
                    "auditor_sha256": sha256(Path(__file__).read_bytes())})
    write_receipt(args.out, receipt)
    print(json.dumps({"status": receipt["status"], "out": str(args.out), "counts": receipt["counts"]["specimens_by_split"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
