"""Extract a bounded normal-only parity package from authenticated crop6 maps.

Full containers are byte-hashed; only explicitly selected normal rows are
decoded. No labels, test scores, encoder or GPU are accessed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from prepare_crop_feature_controls import require, sha, read, save_new

READOUT_ID = "crop6-unfused-stitch448-keep-before-sigma4-top2007-max-v1"


def top(values):
    values = np.asarray(values, np.float64).ravel()
    count = max(1, len(values) // 100)
    return float(np.partition(values, len(values) - count)[-count:].mean())


def extract(plan_path, seal_path, source_root, output):
    start = time.monotonic()
    plan, seal = read(plan_path), read(seal_path)
    require(sha(plan_path) == seal["plan_sha256"], "plan identity mismatch")
    require(sha(source_root / "score_receipt.json") == seal["source_score_receipt_sha256"], "overall score seal drift")
    require(sha(source_root / "protocol.json") == plan["source_binding_sha256"]["protocol.json"], "protocol drift")
    require(sha(source_root / "assets/manifest.json") == plan["source_binding_sha256"]["resources/manifest.json"], "manifest drift")
    require(not output.exists(), "refuse to overwrite history package")
    require(not output.resolve().is_relative_to(source_root.resolve()), "output must be outside frozen source")
    output.mkdir(parents=True)
    (output / "maps").mkdir()
    records, source_checks = [], []
    try:
        require(len(seal["groups"]) == 18, "expected all18 class-seed groups")
        expected_groups = {f"{cls}_s{seed}" for cls in plan["groups"] for seed in plan["scope"]["reference_seeds"]}
        require(set(seal["groups"]) == expected_groups, "group identity mismatch")
        for group, frozen in seal["groups"].items():
            require(time.monotonic() - start < 1800, "history stage exceeds1800 seconds")
            directory = source_root / "groups" / group
            require(sha(directory / "score_receipt.json") == frozen["receipt_sha256"], "score receipt drift")
            receipt = read(directory / "score_receipt.json")
            require(receipt["status"] == "SCORES_SEALED", "unsealed historical group")
            require(sha(directory / "index.json") == frozen["index_sha256"] == receipt["artifacts"]["index.json"], "index drift")
            raw = directory / "rawmaps.npy"
            require(sha(raw) == frozen["rawmaps_sha256"] == receipt["artifacts"]["rawmaps.npy"], "map container drift/truncation")
            index = read(directory / "index.json")
            maps = np.load(raw, mmap_mode="r", allow_pickle=False)
            require(maps.dtype == np.float32 and maps.shape == (len(index), 3, 448, 448), "invalid map layout")
            cls, seed = frozen["class_name"], frozen["reference_seed"]
            require(group == f"{cls}_s{seed}", "class/seed mismatch")
            for role in ("normal_fit", "normal_threshold"):
                image_id = plan["groups"][cls][role][0]
                matches = [i for i, row in enumerate(index) if row["image"] == image_id and row["condition"] == "clean"]
                require(len(matches) == 1, "missing/duplicate clean parity identity")
                row_number = matches[0]
                row = index[row_number]
                require(row["class_name"] == cls and row["group"] == role and row["seed"] == seed, "parity role mismatch")
                require(plan["expected_images"][image_id]["role"] == role, "plan role mismatch")
                for branch, channel in (("H", 1), ("L", 2)):
                    array = np.array(maps[row_number, channel], dtype=np.float32, copy=True)
                    require(np.isfinite(array).all() and np.all(array >= 0), "invalid historical normal map")
                    relative = f"maps/{group}_{role}_{branch}.npy"
                    with (output / relative).open("xb") as stream:
                        np.save(stream, array, allow_pickle=False)
                    records.append({"image_id": image_id, "class_name": cls, "reference_seed": seed,
                                    "role": role, "condition": "clean", "branch": branch,
                                    "top": top(array), "max": float(array.max()),
                                    "map": {"path": relative, "sha256": sha(output / relative)},
                                    "map_payload_sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                                    "source_group": group, "source_row": row_number,
                                    "source_rawmap_sha256": frozen["rawmaps_sha256"]})
            source_checks.append({"group": group, **frozen, "container_bytes": raw.stat().st_size, "hash_match": True})
            print(json.dumps({"stage": "NORMAL_HISTORY", "group": group, "records": len(records)}, ensure_ascii=False), flush=True)
            del maps
        require(len(records) == 72, "expected72 normal H/L maps")
        result = {"status": "HISTORY_NORMAL_PARITY_READY", "readout_id": READOUT_ID, "normal_only": True,
                  "plan_sha256": sha(plan_path), "source_binding_sha256": plan["source_binding_sha256"],
                  "source_seal_sha256": sha(seal_path), "extractor_sha256": sha(__file__),
                  "selection": "First frozen normal_fit and first normal_threshold ID per class, all3 reference seeds,H/L; selected before any new GPU results.",
                  "records": records, "source_checks": source_checks,
                  "scope": {"normal_maps_decoded": 72, "unique_normal_images": 12, "test_map_rows_decoded": 0,
                            "full_container_bytes_hashed": sum(x["container_bytes"] for x in source_checks),
                            "GT_decodes": 0, "GPU_calls": 0}, "elapsed_seconds": time.monotonic() - start}
        save_new(output / "descriptor.json", result)
        print(json.dumps({"status": result["status"], "descriptor": str(output / "descriptor.json"), "sha256": sha(output / "descriptor.json")}))
        return result
    except Exception as exc:
        save_new(output / "failure.json", {"status": "FAILED", "error": repr(exc), "elapsed_seconds": time.monotonic() - start,
                                            "extractor_sha256": sha(__file__), "partial_records": len(records)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.plan, args.seal, args.source_root, args.output)
