#!/usr/bin/env python3
"""Audit ONLY declared normal-fit donors for exact cross-H-view patch sampling.

No encoder, feature arrays, test query rows, masks, or scores are read. Run with
Python + Pillow; --output must not exist. A JSON selection container is parsed,
but only its donors list is inspected. Boxes absent from that list are derived
from the frozen crop6 formula, not represented as independently verified cache
metadata. Example:
  python audit_context_sampling.py --selection /path/selection.json \
      --raw-root /path/raw --output /new/cache_geometry_audit.json
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import combinations
import json
from pathlib import Path, PurePosixPath
import platform
import time

from PIL import Image, __version__ as pillow_version


SIDE, PATCH, GRID = 448, 14, 32


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def round_fraction(value: Fraction) -> int:
    """Exact ties-to-even, matching the declared round(4*dimension/7) rule."""
    q, remainder = divmod(value.numerator, value.denominator)
    return q + int(2 * remainder > value.denominator or
                   (2 * remainder == value.denominator and q % 2 == 1))


def boxes_native_half_open(width: int, height: int) -> list[list[int]]:
    cw = round_fraction(Fraction(4 * width, 7))
    ch = round_fraction(Fraction(4 * height, 7))
    return [[x, y, x + cw, y + ch]
            for y in (0, height - ch) for x in (0, width - cw)]


def floor(value: Fraction) -> int:
    return value.numerator // value.denominator


def ceil(value: Fraction) -> int:
    return -floor(-value)


def axis_patch_signatures(origin: int, length: int) -> list[tuple]:
    """Exact nominal footprint, sample centers and positive bilinear support.

    PIL BILINEAR downsampling widens its triangular filter by max(1, scale).
    Source pixels have centers i+1/2. The positive support is clipped to the
    individual crop. Equal centers/scales and equal support imply equal ideal
    normalized bilinear weights. This is a rational geometry audit, not a
    reimplementation/validation of Pillow's floating-point quantization.
    """
    scale = Fraction(length, SIDE)
    radius = max(Fraction(1), scale)
    output = []
    for cell in range(GRID):
        start = Fraction(origin) + cell * PATCH * scale
        end = start + PATCH * scale
        contributors = []
        for pixel in range(cell * PATCH, (cell + 1) * PATCH):
            center = Fraction(origin) + (Fraction(pixel) + Fraction(1, 2)) * scale
            # Strict support: abs((i + 1/2) - center) < radius.
            low = max(origin, floor(center - radius - Fraction(1, 2)) + 1)
            high = min(origin + length - 1,
                       ceil(center + radius - Fraction(1, 2)) - 1)
            if high < low:
                raise ValueError("Empty bilinear sampling support")
            contributors.append((low, high))
        output.append((start, end, scale, tuple(contributors)))
    return output


def describe_pair(box_a: list[int], box_b: list[int]) -> dict:
    ax = axis_patch_signatures(box_a[0], box_a[2] - box_a[0])
    ay = axis_patch_signatures(box_a[1], box_a[3] - box_a[1])
    bx = axis_patch_signatures(box_b[0], box_b[2] - box_b[0])
    by = axis_patch_signatures(box_b[1], box_b[3] - box_b[1])
    same_scale = ax[0][2] == bx[0][2] and ay[0][2] == by[0][2]
    dx = Fraction(box_b[0] - box_a[0], 1) / (PATCH * ax[0][2])
    dy = Fraction(box_b[1] - box_a[1], 1) / (PATCH * ay[0][2])
    x_nominal = [(a, b) for a in range(GRID) for b in range(GRID)
                 if ax[a][:3] == bx[b][:3]]
    y_nominal = [(a, b) for a in range(GRID) for b in range(GRID)
                 if ay[a][:3] == by[b][:3]]
    x_exact = [(a, b) for a, b in x_nominal if ax[a] == bx[b]]
    y_exact = [(a, b) for a, b in y_nominal if ay[a] == by[b]]
    nominal = len(x_nominal) * len(y_nominal)
    exact = len(x_exact) * len(y_exact)
    same_position = sum(a == b for a, b in x_exact) * sum(a == b for a, b in y_exact)
    return {
        "same_scale": same_scale,
        "offset_in_token_steps_xy": [str(dx), str(dy)],
        "same_grid_phase_xy": [same_scale and dx.denominator == 1,
                               same_scale and dy.denominator == 1],
        "same_grid_phase_both": same_scale and dx.denominator == dy.denominator == 1,
        "nominal_same_native_patch_pairs": nominal,
        "strict_same_native_sampling_support_pairs": exact,
        "nominal_pairs_rejected_for_crop_filter_boundary": nominal - exact,
        "same_absolute_token_position_pairs_among_strict": same_position,
        "same_absolute_token_position_comparisons": GRID * GRID,
        "strict_axis_cell_correspondences_xy": [x_exact, y_exact],
    }


def self_check() -> dict:
    aligned = describe_pair([0, 0, 448, 448], [336, 0, 784, 448])
    assert aligned["strict_same_native_sampling_support_pairs"] == 256
    assert aligned["same_grid_phase_both"]
    assert aligned["same_absolute_token_position_pairs_among_strict"] == 0
    half = describe_pair([0, 0, 448, 448], [343, 0, 791, 448])
    assert half["offset_in_token_steps_xy"] == ["49/2", "0"]
    assert not half["same_grid_phase_both"]
    assert half["strict_same_native_sampling_support_pairs"] == 0
    boundary = describe_pair([0, 0, 896, 896], [672, 0, 1568, 896])
    assert boundary["nominal_same_native_patch_pairs"] == 256
    assert boundary["strict_same_native_sampling_support_pairs"] == 192
    identity = describe_pair([0, 0, 448, 448], [0, 0, 448, 448])
    assert identity["same_absolute_token_position_pairs_among_strict"] == 1024
    return {"status": "PASS", "aligned_native_scale_1_pairs": 256,
            "half_token_offset_pairs": 0,
            "aligned_scale_2_nominal_vs_filter_exact_pairs": [256, 192],
            "identity_same_position_pairs": 1024}


def provided_view_hashes(row: dict) -> tuple[str | None, list[str] | None]:
    """Recognize explicit H-view pixel hashes, never H feature-file hashes."""
    candidates = []
    for container_name, container in (("donor", row), ("H", row.get("H", {}))):
        if not isinstance(container, dict):
            continue
        for key, value in container.items():
            name = key.lower()
            if "view" in name and ("sha256" in name or "hash" in name):
                # Top-level generic views could refer to L; require H there.
                if container_name == "donor" and not (name.startswith("h_") or "high" in name):
                    continue
                if (isinstance(value, list) and len(value) == 4 and
                        all(isinstance(x, str) and len(x) == 64 for x in value)):
                    candidates.append((container_name + "." + key, value))
                else:
                    raise ValueError("Unrecognized declared H view hash format: " + key)
    if len(candidates) > 1 and any(v != candidates[0][1] for _, v in candidates[1:]):
        raise ValueError("Conflicting declared H view pixel hashes")
    return candidates[0] if candidates else (None, None)


def audit(selection: Path, raw_root: Path) -> dict:
    started = time.monotonic()
    selection_bytes = selection.read_bytes()
    # Other container fields are not accessed. No external query files read.
    donors = json.loads(selection_bytes)["donors"]
    if not isinstance(donors, list) or len(donors) != 50:
        raise ValueError("Exactly 50 declared normal-fit donors required")
    ids, hashes, records = set(), set(), []
    totals = Counter()
    for row in donors:
        if row.get("role") != "normal_fit" or row.get("condition") != "clean":
            raise ValueError("Only clean normal_fit donors accepted")
        if row.get("class_name") != "candle":
            raise ValueError("This frozen donor audit is candle-only")
        image_id = row["image_id"]
        rel = PurePosixPath(image_id)
        if rel.is_absolute() or ".." in rel.parts or "Normal" not in rel.parts:
            raise ValueError("Unsafe or unexpected normal donor path")
        source = (raw_root / image_id).resolve()
        if not source.is_relative_to(raw_root.resolve()):
            raise ValueError("Donor path escapes raw root")
        actual_hash = digest(source.read_bytes())
        if actual_hash != row["source_image_file_sha256"]:
            raise ValueError("Donor source hash mismatch: " + image_id)
        if image_id in ids or actual_hash in hashes:
            raise ValueError("Duplicate donor ID/source bytes")
        ids.add(image_id)
        hashes.add(actual_hash)
        with Image.open(source) as opened:
            rgb = opened.convert("RGB")
            if list(rgb.size) != row["native_wh"]:
                raise ValueError("Donor native size mismatch: " + image_id)
            boxes = boxes_native_half_open(*rgb.size)
            declared_boxes = row.get("boxes_native_half_open")
            if declared_boxes is not None and declared_boxes != boxes:
                raise ValueError("Declared boxes differ from frozen geometry")
            # Recreate the original declared views, without any alignment warp.
            view_hashes = [digest(rgb.crop(tuple(box)).resize(
                (SIDE, SIDE), Image.Resampling.BILINEAR).tobytes()) for box in boxes]
        hash_key, declared_view_hashes = provided_view_hashes(row)
        if declared_view_hashes is not None and declared_view_hashes != view_hashes:
            raise ValueError("Declared H view pixel hash mismatch: " + image_id)
        pairs = []
        for first, second in combinations(range(4), 2):
            pair = describe_pair(boxes[first], boxes[second])
            pair["tiles"] = [first, second]
            pairs.append(pair)
            totals["cross_view_tile_pairs"] += 1
            totals["same_grid_phase_both_tile_pairs"] += int(pair["same_grid_phase_both"])
            for key in ("nominal_same_native_patch_pairs",
                        "strict_same_native_sampling_support_pairs",
                        "nominal_pairs_rejected_for_crop_filter_boundary",
                        "same_absolute_token_position_pairs_among_strict",
                        "same_absolute_token_position_comparisons"):
                totals[key] += pair[key]
        totals["donors"] += 1
        totals["donors_with_strict_physical_patch_pairs"] += int(any(
            p["strict_same_native_sampling_support_pairs"] for p in pairs))
        totals["donors_with_same_position_strict_pairs"] += int(any(
            p["same_absolute_token_position_pairs_among_strict"] for p in pairs))
        totals["source_file_hashes_verified"] += 1
        totals["view_hashes_verified_against_selection"] += 4 if declared_view_hashes else 0
        records.append({"image_id": image_id, "declared_role": row["role"],
                        "condition": row["condition"], "native_wh": row["native_wh"],
                        "source_image_file_sha256": actual_hash,
                        "source_file_hash_status": "PASS",
                        "boxes_native_half_open": boxes,
                        "boxes_source": "DECLARED_AND_FORMULA_VERIFIED" if declared_boxes else
                            "DERIVED_FROM_FROZEN_CROP6_FORMULA_NOT_DECLARED_IN_SELECTION",
                        "reconstructed_H_view_rgb_payload_sha256": view_hashes,
                        "selection_H_view_hash_field": hash_key,
                        "selection_H_view_hash_status": "PASS" if declared_view_hashes else
                            "NOT_PROVIDED_CACHED_VIEW_IDENTITY_NOT_VERIFIED",
                        "pairs": pairs})
    return {
        "schema": "locality-intervention-cache-geometry-audit-v1",
        "status": "COMPLETE_GEOMETRY_AUDIT_ONLY",
        "claim_type": "OUR_EXPERIMENT",
        "selection_path": str(selection.resolve()), "selection_sha256": digest(selection_bytes),
        "raw_root": str(raw_root.resolve()), "script_sha256": digest(Path(__file__).read_bytes()),
        "runtime": {"python": platform.python_version(), "pillow": pillow_version,
                    "elapsed_seconds": round(time.monotonic() - started, 6)},
        "source_scope": {
            "accessed_selection_content": "donors only; whole container parsed and hashed",
            "normal_fit_role_status": "DECLARED_IN_SELECTION_NOT_INDEPENDENT_SPLIT_REAUDIT",
            "source_groups_and_training_leakage": "NOT_INDEPENDENTLY_REAUDITED",
            "feature_arrays_opened": 0, "encoder_calls": 0, "gpu_calls": 0,
            "query_images_opened": 0, "mask_files_opened": 0, "score_files_opened": 0,
        },
        "geometry_definition": {
            "view_side": SIDE, "token_side": PATCH, "grid_side": GRID,
            "boxes_formula": "cw=round(4*w/7), ch=round(4*h/7); four corners; exact rational ties-to-even",
            "formula_source": "research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/pilot_core.py:34-48",
            "matching": "Exact Fraction native footprint + sampling scale + per-output-pixel positive bilinear contributor interval, clipped separately to each crop",
            "no_alignment": "Only original declared crop-resize views reconstructed for hashes; no shifted/interpolated alignment or features used",
            "same_absolute_position": "Equal (row,col) within both 32x32 token grids, counted separately from physical correspondence",
            "pair_count_unit": "Unordered pairs of token occurrences in two distinct tiles; not unique physical patches or independent images",
        },
        "limits": [
            "Source byte hashes and native sizes verified; role/split and upstream encoder source not independently reaudited.",
            "Reconstructed RGB view hashes without declared references do not certify historical cached view identity.",
            "Rational bilinear geometry equality is not independent validation of Pillow floating-point coefficient quantization.",
            "Physical correspondence with different token positions cannot isolate context from positional-encoding effects.",
            "No feature distances, defect discrimination, anomaly performance or backbone adequacy conclusions.",
        ],
        "self_checks": self_check(), "totals": dict(totals), "donors": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refuse to overwrite audit output: " + str(args.output))
    self_check()
    result = audit(args.selection, args.raw_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print(json.dumps({"status": result["status"], "totals": result["totals"],
                      "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
