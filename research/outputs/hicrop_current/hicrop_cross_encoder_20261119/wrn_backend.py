"""Produce label-free, sealed patch retrieval grids on frozen MVTec identities."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torchvision import __version__ as torchvision_version
from torchvision.models import wide_resnet50_2

HERE = Path(__file__).resolve().parent
HOST = Path.home() / "projects/related_baselines_setup_20261117"
COURSE = HOST / "mvtec_course_20261118"
GEOMETRY = Path.home() / "runs/visa12_shot_comparison_20261116/source"
WEIGHT = HOST / "weights/torch-hub/hub/checkpoints/wide_resnet50_2-95faca4d.pth"
PROTOCOL = HERE / "protocol.json"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def key(image):
    return hashlib.sha256(image.encode()).hexdigest()[:20]


def nearest(query, bank):
    # Rank exhaustively by GEMM, then recompute close distances by direct subtraction.
    bank_norm = bank.square().sum(1)
    result = []
    for block in query.split(512):
        distance = torch.addmm(
            block.square().sum(1, keepdim=True) + bank_norm,
            block, bank.T, alpha=-2,
        )
        approx, shortlist = distance.topk(17, largest=False)
        exact = (block[:, None] - bank[shortlist[:, :16]]).square().sum(-1).min(1).values
        # If the first excluded row is within a conservative float32 margin, use
        # direct Euclidean distance against the full bank for those query rows.
        margin = 2e-5 * (block.square().sum(1) + bank_norm.max())
        ambiguous = approx[:, 16] <= exact + margin
        if ambiguous.any():
            exact[ambiguous] = torch.cdist(
                block[ambiguous], bank, compute_mode="donot_use_mm_for_euclid_dist",
            ).min(1).values.square()
        result.append(exact.sqrt_())
    return torch.cat(result)


def setup():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(0.18)
    model = wide_resnet50_2(weights=None)
    model.load_state_dict(torch.load(WEIGHT, weights_only=True, map_location="cpu"))
    return model.eval().requires_grad_(False).cuda()


def encode(model, images):
    x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).cuda().float() / 255
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    x = model.maxpool(model.relu(model.bn1(model.conv1((x - mean) / std))))
    second = model.layer2(model.layer1(x))
    third = model.layer3(second)
    second = F.avg_pool2d(F.avg_pool2d(second, 3, 1, 1), 2)
    third = F.avg_pool2d(third, 3, 1, 1)
    features = torch.cat([second, third], dim=1)
    assert features.shape == (len(images), 1536, 28, 28)
    return features.permute(0, 2, 3, 1).contiguous().reshape(len(images), 784, 1536)


def branches(core, model, image):
    whole, hi, lo, wh = core.load_views(image)
    assert len(hi) == len(lo) == 4
    return (
        encode(model, [whole]).flatten(0, 1),
        encode(model, lo).flatten(0, 1),
        encode(model, hi).flatten(0, 1),
    ), wh


@torch.inference_mode()
def main(smoke):
    protocol = read(PROTOCOL)
    receipt = read(COURSE / "frozen_receipt.json")
    manifest_path = COURSE / "manifest.json"
    hashes_path = COURSE / "image_hashes.json"
    assert sha(manifest_path) == receipt["manifest_sha256"] == protocol["manifest_sha256"]
    assert sha(hashes_path) == receipt["hashes_sha256"]
    assert sha(WEIGHT) == protocol["weight_sha256"]
    assert sha(GEOMETRY / "pilot_core.py") == protocol["geometry_sha256"]
    sys.path.insert(0, str(GEOMETRY))
    import pilot_core as core
    core.ROOT = COURSE / "core_input"
    manifest = read(manifest_path)
    audit = read(hashes_path)
    assert len(manifest["classes"]) == 15
    classes = {"bottle": manifest["classes"]["bottle"]} if smoke else manifest["classes"]
    count = 0
    plan = {}
    for name, cell in classes.items():
        refs = [cell["seeds"][str(seed)]["4"]["references"] for seed in protocol["seeds"]]
        cal = cell["seeds"]["0"]["4"]["calibration"]
        assert all(cell["seeds"][str(seed)]["4"]["calibration"] == cal for seed in protocol["seeds"])
        assert len(cal) == 20 and len(set(cal)) == 20
        assert all(len(set(group)) == 4 and not set(group) & set(cal + cell["test"]) for group in refs)
        assert all("/train/good/" in image for group in refs for image in group)
        assert all("/train/good/" in image for image in cal)
        ids = cal[:2] if smoke else cal + cell["test"]
        assert len(ids) == len(set(ids))
        union = sorted({image for group in refs for image in group})
        for image in union + ids:
            assert sha(core.ROOT / "assets/rgb" / image) == audit[image], image
        count += len(union) + len(ids)
        plan[name] = (refs, union, ids)
    assert 9 * count <= 20000
    out = HERE / ("smoke" if smoke else "production")
    out.mkdir()
    begin = time.monotonic()
    run_receipt = {
        "pid": os.getpid(), "inputs_sha256_verified": count, "encoder_views": 9 * count,
        "manifest_sha256": sha(manifest_path), "protocol_sha256": sha(PROTOCOL),
        "source_sha256": sha(Path(__file__)), "weight_sha256": sha(WEIGHT),
        "torch": torch.__version__, "torchvision": torchvision_version, "opencv": cv2.__version__,
        "device": torch.cuda.get_device_name(), "gpu_snapshot": core.resource(),
    }
    save(out / "run.json", run_receipt)
    model = setup()
    sealed_classes = {}
    for name, (refs, union, ids) in plan.items():
        assert time.monotonic() - begin < 12 * 3600
        assert shutil.disk_usage(out).free > 15 * 1024**3
        folder = out / name
        folder.mkdir()
        embeddings = {image: branches(core, model, image)[0] for image in union}
        banks = [[torch.cat([embeddings[image][arm] for image in group])
                  for arm in range(3)] for group in refs]
        assert all([len(bank) for bank in group] == [3136, 12544, 12544] for group in banks)
        del embeddings
        sealed_outputs = {}
        for index, image in enumerate(ids):
            query, wh = branches(core, model, image)
            if smoke:
                for feat, bank in zip(query, banks[0]):
                    # Direct subtraction verifies the GEMM formula and row-wise search.
                    direct = (feat[:4, None] - bank[None]).square().sum(-1).min(1).values.sqrt()
                    torch.testing.assert_close(nearest(feat[:4], bank), direct, rtol=1e-4, atol=1e-4)
            results = [[nearest(feat, bank).reshape(-1, 28, 28).cpu().numpy()
                        for feat, bank in zip(query, group)] for group in banks]
            whole, lo, hi = [np.stack([row[arm] for row in results]) for arm in range(3)]
            assert whole.shape == (3, 1, 28, 28) and lo.shape == hi.shape == (3, 4, 28, 28)
            assert all(np.isfinite(grid).all() and grid.min() >= 0 for grid in (whole, lo, hi))
            target = folder / (key(image) + ".npz")
            np.savez(target, W=whole[:, 0], L=lo, H=hi, wh=wh, image=image)
            sealed_outputs[image] = sha(target)
            if index % 25 == 0:
                print(name, index + 1, len(ids), round(time.monotonic() - begin, 2), flush=True)
        save(folder / "seal.json", {"references": refs, "ids": ids, "sha256": sealed_outputs})
        sealed_classes[name] = sha(folder / "seal.json")
        del banks
        print("CLASS_SEALED", name, flush=True)
    elapsed = time.monotonic() - begin
    save(out / "complete.json", {
        "status": "NORMAL_SMOKE_PASS" if smoke else "SCORES_SEALED",
        "run_sha256": sha(out / "run.json"), "classes": sealed_classes,
        "seconds": elapsed, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
