"""Bounded, normal-only crop6 H/L export; torch is imported only in GPU stages.

Stages use separate NEW output directories. A successful preflight receipt is
required by parity/export; export additionally requires the 12-normal parity
receipt. This producer never imports the frozen runner or its exclusive setup.
"""
import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import zipfile

import numpy as np

sys.dont_write_bytecode = True
CLASSES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
SEEDS = (17, 29, 43)
ANGLES = tuple(range(0, 360, 45))
SCHEMA = "crop-feature-export-execution-v1"
LAYOUT = {"resources/manifest.json": "assets/manifest.json",
          "resources/source_inventory.json": "source_inventory.json"}
SHAPES = {"query": (4, 32, 32, 384), "reference": (8, 4, 32, 32, 384)}
PAYLOAD_BYTES = 14696841216


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    return sha(path)


def relative_path(value):
    p = Path(value)
    require(not p.is_absolute() and value and ".." not in p.parts, "unsafe relative path")
    return p


def source_file(root, relative, allowed_roots):
    p = (root / relative_path(relative)).resolve()
    require(any(p.is_relative_to(Path(r).resolve()) for r in allowed_roots), "source symlink escapes allowed roots: " + relative)
    require(p.is_file(), "missing source file: " + relative)
    return p


def npy_header(f):
    require(f.read(6) == b"\x93NUMPY", "not NPY")
    version = tuple(f.read(2))
    require(version in ((1, 0), (2, 0), (3, 0)), "unsupported NPY version")
    width = 2 if version == (1, 0) else 4
    n = struct.unpack("<H" if width == 2 else "<I", f.read(width))[0]
    require(n <= 16384, "oversized NPY header")
    obj = ast.literal_eval(f.read(n).decode("utf8" if version == (3, 0) else "latin1"))
    dtype = np.dtype(obj["descr"])
    require(not dtype.hasobject and not obj["fortran_order"], "object/Fortran array forbidden")
    return tuple(obj["shape"]), dtype, 8 + width + n


def npz_row(path, member, index, expected_shape, allowed_kinds):
    """Decode only the selected row; never load baseline maps/test keep rows."""
    with zipfile.ZipFile(path) as archive, archive.open(member + ".npy") as f:
        shape, dtype, offset = npy_header(f)
        require(shape == tuple(expected_shape), "NPZ member shape mismatch")
        require(dtype.kind in allowed_kinds and 0 <= index < shape[0], "invalid NPZ row/dtype")
        count = math.prod(shape[1:])
        f.seek(offset + index * count * dtype.itemsize)
        raw = f.read(count * dtype.itemsize)
        require(len(raw) == count * dtype.itemsize, "truncated NPZ row")
        return np.frombuffer(raw, dtype=dtype).copy().reshape(shape[1:])


def source_expected(manifest, protocol):
    require(tuple(manifest["class_order"]) == CLASSES, "class order changed")
    expected, groups = {}, {}
    for cls in CLASSES:
        spec = manifest["classes"][cls]
        groups[cls] = {k: spec[k] for k in ("references", "normal_fit", "normal_threshold")}
        queries = spec["normal_fit"] + spec["normal_threshold"]
        require(len(spec["normal_fit"]) == len(spec["normal_threshold"]) == 50 and len(set(queries)) == 100,
                "normal budget/overlap changed")
        refs = set()
        for seed in SEEDS:
            ids = spec["references"][str(seed)]
            require(len(ids) == len(set(ids)) == 4 and not set(ids) & set(queries), "reference budget/overlap")
            refs.update(ids)
        require(not (set(queries) | refs) & set(spec["test"]), "test identity entered normal export")
        for role, ids in (("reference", sorted(refs)), ("normal_fit", spec["normal_fit"]),
                          ("normal_threshold", spec["normal_threshold"])):
            for image in ids:
                require(image not in expected and "/Normal/" in image, "duplicate/non-normal export identity")
                expected[image] = {"class_name": cls, "role": role, "condition": "clean",
                                   "source_image_file_sha256": protocol["input_files"]["assets/rgb/" + image]}
    require(len(expected) == 671 and sum(v["role"] == "reference" for v in expected.values()) == 71,
            "fixed export population changed")
    require(len({v["source_image_file_sha256"] for v in expected.values()}) == 671, "duplicate source file content")
    return expected, groups


def historical_comparison(entries, declarations):
    references = {x["image_id"]: x for x in entries if x["role"] == "reference"}
    require(not set(declarations) - set(references), "historical hash supplied for non-reference identity")
    rows = []
    for image, entry in references.items():
        declared = declarations.get(image, {})
        if declared:
            require(set(declared) == {"H", "L", "source_receipt_sha256"}, "invalid historical hash declaration")
            require(all(isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
                        for v in declared.values()), "malformed historical SHA256")
        for branch in ("H", "L"):
            observed = entry[branch]["payload_sha256"]
            old = declared.get(branch)
            rows.append({"image_id": image, "branch": branch, "observed_payload_sha256": observed,
                         "historical_payload_sha256": old,
                         "historical_source_receipt_sha256": declared.get("source_receipt_sha256"),
                         "status": "UNAVAILABLE" if old is None else ("HASH_EQUAL" if old == observed else "HASH_DIFFERENT")})
    return {"origin_kind": "separately_authorized_new_encoding", "rows": rows,
            "interpretation": "Compared to execution-pinned historical hash declarations supplied by the coordinator; no missing hash inferred. Equal bytes do not relabel this run as recovered cache. Different bytes require the separate normal-map numerical parity gate."}


def validate_execution(execution, stage):
    require(execution["schema"] == SCHEMA, "execution schema mismatch")
    require(execution["authorization"] == {"gpu_export": True, "scope": "600_clean_normals_71_references"},
            "explicit bounded encoding authorization missing")
    require(execution["exporter_sha256"] == sha(__file__), "exporter code pin mismatch")
    r = execution["resources"]
    require(isinstance(r["gpu_uuid"], str) and r["gpu_uuid"].startswith("GPU-") and "," not in r["gpu_uuid"], "exact GPU UUID required")
    require(type(r["batch_size"]) is int and 1 <= r["batch_size"] <= 8, "batch size must be 1..8")
    require(0 < r["max_memory_fraction"] <= .45, "invalid GPU memory fraction")
    require(type(r["max_allocated_bytes"]) is int and r["max_allocated_bytes"] > 0, "explicit allocated byte cap required")
    require(type(r["allow_shared_gpu"]) is bool, "sharing flag must be boolean")
    require(r["stage_timeout_seconds"][stage] > 0 and math.isfinite(r["stage_timeout_seconds"][stage]), "invalid stage timeout")
    require(type(r["min_free_disk_bytes"]) is int and r["min_free_disk_bytes"] >= 0, "invalid disk reserve")
    require(execution["parity"] == {"atol": 2e-5, "rtol": 0}, "frozen whole-normal parity tolerance changed")


def verify_inputs(execution, execution_path, root):
    """Hashes/source metadata + normal RGB and selected keep rows, no encoder."""
    from PIL import Image
    layout = {**LAYOUT, **execution.get("source_layout", {})}
    allowed = [root] + [Path(x).resolve() for x in execution.get("allowed_source_roots", [])]
    require(all(Path(x).is_absolute() for x in execution.get("allowed_source_roots", [])), "allowed roots must be absolute")
    plan_path = Path(execution["plan"]["path"])
    if not plan_path.is_absolute():
        plan_path = execution_path.parent / plan_path
    require(sha(plan_path) == execution["plan"]["sha256"], "plan hash mismatch")
    plan = read(plan_path)
    require(plan["version"] == "crop-feature-controls-v1", "unsupported plan")
    bindings = plan["source_binding_sha256"]
    paths, verified = {}, {}
    for logical, expected_hash in bindings.items():
        relative = layout.get(logical, logical)
        require(execution["source_pins"].get(relative) == expected_hash, "execution/source pin missing: " + relative)
        p = source_file(root, relative, allowed)
        require(sha(p) == expected_hash, "source hash mismatch: " + logical)
        paths[logical] = p
        verified[relative] = expected_hash
    protocol = read(paths["protocol.json"])
    manifest = read(paths["resources/manifest.json"])
    inventory = read(paths["resources/source_inventory.json"])
    require(all(bindings[k] == v for k, v in protocol["source_sha256"].items()), "source/protocol binding mismatch")
    require(bindings["resources/manifest.json"] == protocol["input_files"]["assets/manifest.json"], "manifest seal mismatch")
    expected, groups = source_expected(manifest, protocol)
    require(expected == plan["expected_images"] and groups == plan["groups"], "plan/source population mismatch")
    historical = execution.get("historical_reference_payload_sha256", {})
    # Validate scope/declaration schema before any GPU launch; dummy descriptors
    # here check syntax only, while post-export comparison uses actual payloads.
    historical_comparison([{"image_id": image, "role": v["role"],
                            "H": {"payload_sha256": "0" * 64}, "L": {"payload_sha256": "0" * 64}}
                           for image, v in expected.items()], historical)
    weight_rel = "assets/weights/dinov2_vits14_pretrain.pth"
    require(inventory["weight_sha256"] == plan["weight_sha256"] == protocol["input_files"][weight_rel], "weight identity disagreement")
    necessary = {weight_rel: plan["weight_sha256"], "assets/parity.npz": protocol["input_files"]["assets/parity.npz"]}
    necessary["assets/third_party/AnomalyDINO/src/backbones.py"] = inventory["AnomalyDINO_backbones_sha256"]
    necessary.update({"assets/third_party/dinov2/" + k: h for k, h in inventory["dinov2_source_sha256"].items()})
    necessary.update({"assets/clean_baseline/" + cls + ".npz": protocol["input_files"]["assets/clean_baseline/" + cls + ".npz"] for cls in CLASSES})
    necessary.update({"assets/rgb/" + image: v["source_image_file_sha256"] for image, v in expected.items()})
    for relative, h in execution["source_pins"].items():
        require(relative in verified or relative in necessary, "extra source pin outside bounded producer inputs: " + relative)
        if relative in necessary:
            require(necessary[relative] == h, "execution/frozen asset pin mismatch")
    for relative, expected_hash in necessary.items():
        p = source_file(root, relative, allowed)
        require(sha(p) == expected_hash, "asset hash mismatch: " + relative)
        verified[relative] = expected_hash
    ids = manifest["parity_images"]
    require(len(ids) == len(set(ids)) == 12 and all(expected[x]["role"] == "normal_fit" for x in ids), "parity must use the 12 frozen normal-fit images")
    dimensions, keeps, keep_provenance = {}, {}, []
    for image, item in expected.items():
        with Image.open(source_file(root, "assets/rgb/" + image, allowed)) as im:
            dimensions[image] = list(im.size)
        require(min(dimensions[image]) > 0, "invalid native dimensions")
        if item["role"] == "reference":
            continue
        cls = item["class_name"]
        baseline_rel = "assets/clean_baseline/" + cls + ".npz"
        baseline = source_file(root, baseline_rel, allowed)
        index = manifest["clean_baseline_index"][cls]
        row = index.index(image)
        require(row < 100 and index[:100] == groups[cls]["normal_fit"] + groups[cls]["normal_threshold"], "normal baseline row order changed")
        recorded_id = npz_row(baseline, "images", row, (len(index),), "US").item()
        if isinstance(recorded_id, bytes):
            recorded_id = recorded_id.decode()
        require(recorded_id == image, "baseline image identity mismatch")
        keep = npz_row(baseline, "keep", row, (len(index), 32, 32), "bu")
        require(np.isin(keep, (0, 1)).all(), "nonbinary historical keep")
        keeps[image] = np.ascontiguousarray(keep, dtype=np.uint8)
        keep_provenance.append({"image_id": image, "source_relative_path": baseline_rel,
                                "source_file_sha256": verified[baseline_rel], "row": row,
                                "member": "keep.npy", "id_member": "images.npy",
                                "payload_sha256": hashlib.sha256(keeps[image].tobytes()).hexdigest()})
    seal = {"plan_sha256": execution["plan"]["sha256"], "execution_sha256": sha(execution_path),
            "exporter_sha256": sha(__file__), "source_root": str(root), "verified_source_sha256": verified,
            "expected_images_sha256": digest(expected), "native_dimensions_sha256": digest(dimensions),
            "keep_provenance_sha256": digest(keep_provenance), "normal_only": True}
    return {"plan": plan, "manifest": manifest, "protocol": protocol, "inventory": inventory,
            "paths": paths, "allowed_roots": allowed, "expected": expected, "dimensions": dimensions,
            "keeps": keeps, "keep_provenance": keep_provenance, "seal": seal,
            "input_seal_sha256": digest(seal), "historical_reference_payload_sha256": historical}


def load_geometry(path):
    spec = importlib.util.spec_from_file_location("_pinned_export_geometry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def branch_views(geometry, root, image, reference):
    import cv2
    whole, high, low, wh = geometry.load_views(root, image, "clean")
    views = {"H": [], "L": []}
    rotations = []
    for angle in ANGLES if reference else (0,):
        matrix = cv2.getRotationMatrix2D((224, 224), angle, 1.)
        rotations.append({"angle_degrees": angle, "forward_2x3": matrix.tolist(),
                          "inverse_2x3": cv2.invertAffineTransform(matrix).tolist()})
        for branch, originals in (("H", high), ("L", low)):
            for crop in originals:
                views[branch].append(crop if angle == 0 else cv2.warpAffine(
                    crop, matrix, (448, 448), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_DEFAULT))
    geometry_record = {"image_id": image, "native_wh": list(wh),
                       "crop_order": ["TL", "TR", "BL", "BR"],
                       "boxes_native_half_open": geometry.boxes(*wh),
                       "boxes_canvas_half_open": geometry.canvas_boxes(*wh), "rotations": rotations}
    return whole, views, geometry_record


def view_hashes(views):
    require(all(x.shape == (448, 448, 3) and x.dtype == np.uint8 for x in views), "invalid encoder view")
    return [hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in views]


def validate_features(array, shape):
    require(array.shape == tuple(shape) and array.dtype == np.dtype("float32") and array.flags.c_contiguous,
            "feature shape/dtype/layout mismatch")
    require(np.isfinite(array).all(), "nonfinite feature")
    norms = np.linalg.norm(array.astype(np.float64).reshape(-1, 384), axis=1)
    require(np.max(np.abs(norms - 1.)) <= 2e-5, "nonunit/zero feature row")


def save_array(root, relative, array, shape, keep=False):
    require(array.shape == tuple(shape), "wrong array shape")
    if keep:
        require(array.dtype == np.uint8 and np.isin(array, (0, 1)).all(), "invalid keep")
    else:
        validate_features(array, shape)
    p = root / relative_path(relative)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("xb") as f:
        np.save(f, array, allow_pickle=False)
    return {"path": relative, "sha256": sha(p),
            "payload_sha256": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
            "shape": list(array.shape), "dtype": str(array.dtype), "order": "C", "bytes": p.stat().st_size}


def runtime_versions(torch=None):
    import cv2
    import PIL
    value = {"python": platform.python_version(), "numpy": np.__version__,
             "Pillow": PIL.__version__, "opencv": cv2.__version__}
    if torch is not None:
        value.update(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    return value


class Encoder:
    def __init__(self, execution, source_root, allow_shared):
        r = execution["resources"]
        require(allow_shared == r["allow_shared_gpu"], "CLI/JSON sharing authorization mismatch")
        require("torch" not in sys.modules, "start GPU stage in a fresh process before importing torch")
        os.environ["CUDA_VISIBLE_DEVICES"] = r["gpu_uuid"]
        os.environ["XFORMERS_DISABLED"] = "1"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["OMP_NUM_THREADS"] = str(r.get("cpu_threads", 2))
        os.environ["OPENBLAS_NUM_THREADS"] = str(r.get("cpu_threads", 2))
        selected = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.free", "--format=csv,noheader,nounits"], text=True)
        rows = [x.split(",") for x in selected.strip().splitlines()]
        rows = [[v.strip() for v in row] for row in rows if row[0].strip() == r["gpu_uuid"]]
        require(len(rows) == 1, "selected GPU UUID not found")
        processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"], text=True)
        peers = [x.strip() for x in processes.splitlines() if x.split(",")[0].strip() == r["gpu_uuid"]]
        require(allow_shared or not peers, "active GPU requires explicit sharing authorization")
        require(float(rows[0][3]) >= r.get("min_free_gpu_memory_mib", 1024), "insufficient free GPU memory")
        import torch
        import cv2
        self.torch = torch
        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "CUDA UUID binding failed")
        self.cap = r["max_allocated_bytes"]
        total = torch.cuda.get_device_properties(0).total_memory
        self.fraction = min(r["max_memory_fraction"], self.cap / total)
        torch.cuda.set_per_process_memory_fraction(self.fraction, 0)
        torch.set_num_threads(r.get("cpu_threads", 2))
        cv2.setNumThreads(r.get("cpu_threads", 2))
        torch.manual_seed(20261023)
        np.random.seed(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        require(not any(x == "dinov2" or x.startswith("dinov2.") for x in sys.modules), "DINO import already present")
        sys.path.insert(0, str(source_root / "assets/third_party/dinov2"))
        from dinov2.hub.backbones import dinov2_vits14
        self.model = dinov2_vits14(pretrained=False)
        self.model.load_state_dict(torch.load(source_root / "assets/weights/dinov2_vits14_pretrain.pth", map_location="cpu", weights_only=True), strict=True)
        self.model.eval().requires_grad_(False).cuda()
        self.batch = r["batch_size"]
        self.views = 0
        self.versions = runtime_versions(torch)
        for k, v in execution.get("required_runtime_versions", {}).items():
            require(self.versions.get(k) == v, "runtime version mismatch: " + k)
        self.snapshot = {"selected_gpu": rows[0], "existing_compute_processes": peers,
                         "shared_gpu_authorized": allow_shared, "requested_memory_fraction": r["max_memory_fraction"],
                         "effective_allocator_fraction": self.fraction, "max_allocated_bytes": self.cap,
                         "interference": "Concurrent jobs may affect timing; no other process is changed."}
        self.check_memory()

    def check_memory(self):
        require(self.torch.cuda.max_memory_allocated() <= self.cap, "GPU allocated memory cap exceeded")

    def encode(self, views):
        torch = self.torch
        values = []
        with torch.inference_mode():
            for start in range(0, len(views), self.batch):
                x = torch.from_numpy(np.stack(views[start:start + self.batch]).transpose(0, 3, 1, 2).copy()).cuda().float() / 255
                x = (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor([.229, .224, .225])[None, :, None, None]
                encoded = torch.nn.functional.normalize(self.model.get_intermediate_layers(x)[0], dim=-1)
                values.append(encoded.cpu().numpy())
                self.views += len(x)
                self.check_memory()
                del x, encoded
        return np.ascontiguousarray(np.concatenate(values), dtype=np.float32)


def require_receipt(path, status, context, execution_hash):
    require(path is not None, "prior stage receipt is required")
    receipt = read(path)
    require(receipt["status"] == status and receipt["execution_sha256"] == execution_hash,
            "prior stage status/execution mismatch")
    require(receipt["input_seal_sha256"] == context["input_seal_sha256"] and receipt["exporter_sha256"] == sha(__file__),
            "prior stage input/code binding mismatch")
    return {"path": str(Path(path).resolve()), "sha256": sha(path)}


def do_parity(context, root, geometry, encoder):
    ids = context["manifest"]["parity_images"]
    # Authenticate IDs before decoding this normal-only feature payload.
    with np.load(root / "assets/parity.npz", allow_pickle=False) as z:
        require(z["images"].tolist() == ids, "parity file IDs changed")
        expected = z["features"]
    require(expected.shape == (12, 1024, 384) and expected.dtype == np.float32 and np.isfinite(expected).all(), "invalid parity feature array")
    lengths = np.linalg.norm(expected, axis=-1, keepdims=True)
    require(np.all(lengths > 0), "zero parity feature")
    expected = expected / lengths
    fresh, hashes = [], []
    for image in ids:
        whole, _, _, _ = geometry.load_views(root, image, "clean")
        hashes.append({"image_id": image, "whole_rgb_payload_sha256": view_hashes([whole])[0]})
        fresh.append(encoder.encode([whole])[0])
    observed = np.asarray(fresh)
    per_image = np.max(np.abs(observed - expected), axis=(1, 2))
    require(float(per_image.max()) < 2e-5, "normal whole-feature parity failed at frozen 2e-5 strict tolerance")
    return {"images": ids, "per_image_max_absolute_error": per_image.tolist(),
            "max_absolute_error": float(per_image.max()), "atol": 2e-5, "rtol": 0,
            "comparison": "fresh L2-normalized whole features versus normalized frozen raw parity features",
            "encoder_views": encoder.views, "whole_view_hashes": hashes,
            "scope_limit": "Whole normal feature parity only; H/L map numerical parity is a separate runner gate."}


def export_arrays(context, root, output, geometry, encoder):
    entries, geometry_rows, hashes, files = [], [], {"H": [], "L": []}, []
    for image, identity in context["expected"].items():
        reference = identity["role"] == "reference"
        _, views, coordinates = branch_views(geometry, root, image, reference)
        require(coordinates["native_wh"] == context["dimensions"][image], "source dimensions changed")
        geometry_rows.append(coordinates)
        key = hashlib.sha256(image.encode()).hexdigest()[:24]
        entry = {"image_id": image, **identity, "native_wh": coordinates["native_wh"]}
        shape = SHAPES["reference" if reference else "query"]
        for branch in ("H", "L"):
            hashes[branch].append({"image_id": image, "view_payload_sha256": view_hashes(views[branch])})
            array = encoder.encode(views[branch]).reshape(shape)
            entry[branch] = save_array(output, "arrays/" + key + "_" + branch + ".npy", array, shape)
            files.append({"image_id": image, "branch": branch, **entry[branch]})
            del array
        if not reference:
            entry["keep"] = save_array(output, "arrays/" + key + "_keep.npy", context["keeps"][image], (32, 32), keep=True)
            files.append({"image_id": image, "branch": "keep", **entry["keep"]})
        entries.append(entry)
        # An append-only recovery journal is evidence, not permission to resume.
        with (output / "completed_images.jsonl").open("a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        print(json.dumps({"stage": "export", "images_completed": len(entries), "encoder_views": encoder.views}), flush=True)
    require(len(entries) == 671 and encoder.views == 9344, "export population/view count mismatch")
    recipes = {
        "H": {"geometry_source_sha256": context["plan"]["source_binding_sha256"]["geometry.py"], "recipe": "clean original RGB; native four-corner boxes round(4*n/7); PIL bilinear resize448; reference crop-then-rotate"},
        "L": {"geometry_source_sha256": context["plan"]["source_binding_sha256"]["geometry.py"], "recipe": "clean original RGB; PIL bilinear448 then native-size reconstruction; same native crop boxes then PIL bilinear448; reference crop-then-rotate"}}
    for value in recipes.values():
        value.update(rotation="OpenCV center(224,224),scale1,INTER_LINEAR,BORDER_DEFAULT; angle0 is identity", input="uint8 RGB /255 float32; ImageNet mean/std", encoder="DINOv2 ViT-S/14 get_intermediate_layers[0], per-token torch F.normalize dim=-1 default eps1e-12; FP32; no AMP/TF32")
    token_geometry = {"layout": "reference angle, crop, row, column, embedding; query crop,row,column,embedding; C order",
                      "token_grid": [32, 32], "patch_size": 14,
                      "view_token_center_xy": "(14*column+6.5,14*row+6.5) in integer pixel-center coordinates",
                      "inverse_to_native": "Apply recorded inverse rotation, then x=x0+(u+0.5)*(x1-x0)/448-0.5; likewise y. Rotation reflection is not a source-object support guarantee.",
                      "interpretation": "Sampling-center coordinates, not transformer receptive-field boundaries; H/L share geometric boxes but different resampling histories.", "images": geometry_rows}
    lineage = {"origin_kind": "separately_authorized_new_encoding", "encoder_source_sha256": context["inventory"]["dinov2_source_sha256"],
               "runtime_versions": encoder.versions,
               "preprocessing_recipe_sha256_by_branch": {b: write_json(output / ("recipe_" + b + ".json"), v) for b, v in recipes.items()},
               "view_hash_manifest_sha256_by_branch": {b: write_json(output / ("view_hashes_" + b + ".json"), v) for b, v in hashes.items()},
               "token_geometry_manifest_sha256": write_json(output / "token_geometry.json", token_geometry),
               "keep_provenance_receipt_sha256": write_json(output / "keep_provenance.json", context["keep_provenance"]),
               "file_and_payload_hash_manifest_sha256": write_json(output / "file_payload_hashes.json", files),
               "historical_reference_hash_comparison_sha256": write_json(output / "historical_reference_hash_comparison.json", historical_comparison(entries, context["historical_reference_payload_sha256"])),
               "historical_H_L_byte_identity": "NEW_ENCODING; available execution-pinned historical reference hashes are compared, missing hashes remain UNAVAILABLE. No old payload recovered. Normal H/L map numerical parity belongs to runner."}
    bundle = {"schema": "crop-feature-bundle-v1", "source_binding_sha256": context["plan"]["source_binding_sha256"],
              "weight_sha256": context["plan"]["weight_sha256"], "images": entries, "lineage": lineage}
    return {"bundle_sha256": write_json(output / "bundle.json", bundle), "lineage": lineage,
            "encoder_views": encoder.views, "unique_images": len(entries), "feature_payload_bytes": PAYLOAD_BYTES}


@contextlib.contextmanager
def task_lock(execution_hash, directory=None):
    import fcntl
    p = Path(directory or tempfile.gettempdir()) / ("crop-feature-export-" + execution_hash + ".lock")
    with p.open("a+") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another stage holds this execution lock") from exc
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


@contextlib.contextmanager
def time_limit(seconds):
    def expired(signum, frame):
        raise TimeoutError("stage wall-clock time limit exceeded")
    def interrupted(signum, frame):
        raise RuntimeError("stage interrupted by signal " + str(signum))
    previous = {s: signal.getsignal(s) for s in (signal.SIGALRM, signal.SIGINT, signal.SIGTERM)}
    signal.signal(signal.SIGALRM, expired)
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for s, handler in previous.items():
            signal.signal(s, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "parity", "export"))
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-receipt", type=Path)
    parser.add_argument("--parity-receipt", type=Path)
    parser.add_argument("--allow-shared-gpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    require(not args.resume, "RESUME_NOT_SUPPORTED: retain partial output, choose a new explicitly budgeted execution; no automatic reuse/retry")
    execution_path, root, output = args.execution.resolve(), args.source_root.resolve(), args.output.resolve()
    execution = read(execution_path)
    execution_hash = sha(execution_path)
    validate_execution(execution, args.stage)
    allowed = [root] + [Path(x).resolve() for x in execution.get("allowed_source_roots", [])]
    require(not any(output.is_relative_to(r) for r in allowed), "output must be outside immutable source roots")
    require(output.parent.is_dir(), "output parent must already exist")
    with task_lock(execution_hash):
        output.mkdir(exist_ok=False)
        started = time.monotonic()
        receipt = {"stage": args.stage, "execution_sha256": execution_hash, "plan_sha256": execution["plan"]["sha256"],
                   "exporter_sha256": sha(__file__), "normal_only": True, "origin_kind": "separately_authorized_new_encoding",
                   "status": "STARTED", "source_root": str(root), "pid": os.getpid(), "started_unix": time.time()}
        encoder = None
        try:
            with time_limit(execution["resources"]["stage_timeout_seconds"][args.stage]):
                needed = execution["resources"]["min_free_disk_bytes"] + (PAYLOAD_BYTES + 512 * 1024**2 if args.stage == "export" else 0)
                require(shutil.disk_usage(output).free >= needed, "insufficient disk space/reserve")
                context = verify_inputs(execution, execution_path, root)
                receipt.update(input_seal_sha256=context["input_seal_sha256"], source_binding_sha256=context["plan"]["source_binding_sha256"], weight_sha256=context["plan"]["weight_sha256"])
                write_json(output / "input_seal.json", context["seal"])
                geometry = load_geometry(context["paths"]["geometry.py"])
                if args.stage == "preflight":
                    receipt.update(status="PREFLIGHT_PASS", unique_images=671, query_images=600, reference_images=71,
                                   expected_export_encoder_views=9344, parity_encoder_views_separate=12,
                                   keep_rows_verified=600, runtime_versions=runtime_versions(), encoder_imported=False)
                else:
                    receipt["preflight_receipt"] = require_receipt(args.preflight_receipt, "PREFLIGHT_PASS", context, execution_hash)
                    if args.stage == "export":
                        receipt["parity_receipt"] = require_receipt(args.parity_receipt, "PARITY_PASS", context, execution_hash)
                    encoder = Encoder(execution, root, args.allow_shared_gpu)
                    receipt.update(runtime_versions=encoder.versions, gpu=encoder.snapshot)
                    if args.stage == "parity":
                        receipt["normal_parity"] = do_parity(context, root, geometry, encoder)
                        receipt["status"] = "PARITY_PASS"
                    else:
                        receipt.update(export_arrays(context, root, output, geometry, encoder))
                        receipt["status"] = "EXPORT_COMPLETE"
                receipt["wall_seconds"] = time.monotonic() - started
                if encoder is not None:
                    receipt.update(encoder_views=encoder.views, peak_gpu_allocated_bytes=encoder.torch.cuda.max_memory_allocated())
                write_json(output / "receipt.json", receipt)
            print(json.dumps({"status": receipt["status"], "receipt": str(output / "receipt.json")}), flush=True)
            return 0
        except Exception as exc:
            receipt.update(status="FAILED", error_type=type(exc).__name__, error=str(exc), wall_seconds=time.monotonic() - started,
                           partial_output_preserved=True, automatic_retry=False)
            if encoder is not None:
                receipt["encoder_views_completed"] = encoder.views
            write_json(output / "failure.json", receipt)
            print(json.dumps({"status": "FAILED", "failure": str(output / "failure.json"), "error": str(exc)}), file=sys.stderr, flush=True)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
