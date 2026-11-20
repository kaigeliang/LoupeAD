import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
OLD = BASE / "hifusion_compute_match_20261118"
STRONG = BASE / "strong_baselines_20261118"
sys.path.insert(0, str(OLD))
import visa_large as legacy

core = legacy.core
DATA = legacy.DATA
WEIGHT = STRONG / "dinov3_vitb16_hf_reverse_candidate.pth"
EXPECTED_WEIGHT = "c0089e8b5c02c67223cf517cb80fe8459d4382b82b44b9edf6f5d01ab48b4998"


def views(image, side, local):
    with Image.open(DATA / image) as source:
        rgb = source.convert("RGB")
        def resized(view):
            return np.asarray(view.resize((side, side), Image.Resampling.BILINEAR))
        crops = [resized(rgb.crop(box)) for box in core.boxes(*rgb.size)] if local else []
        return [resized(rgb)] + crops, rgb.size


def encode(net, arrays):
    descriptors = []
    for start in range(0, len(arrays), 4):
        batch = np.stack(arrays[start:start + 4]).transpose(0, 3, 1, 2).copy()
        x = torch.from_numpy(batch).cuda().float().div_(255)
        x = (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / x.new_tensor([.229, .224, .225])[None, :, None, None]
        descriptors.append(F.normalize(net.get_intermediate_layers(x, n=1)[0], dim=-1))
    return torch.cat(descriptors)


def bank(net, references, side, local):
    whole, crop = [], []
    for ref in references:
        arrays, _ = views(ref, side, local)
        whole.append(encode(net, legacy.rotate(arrays[:1], side)).flatten(0, 1))
        if local:
            crop.append(encode(net, legacy.rotate(arrays[1:], side)).flatten(0, 1))
    return torch.cat(whole), torch.cat(crop) if local else None


def nearest(q, b, n):
    out = [(1 - (block @ b.T).amax(1)).clamp_min_(0) for block in q.flatten(0, 1).split(256)]
    return torch.cat(out).cpu().numpy().reshape(-1, n, n)


def support(net, image):
    raw = legacy.encode(net, [legacy.resized(image, 448)], raw=True)
    return legacy.geometry.foreground_mask(raw[0], legacy.BACK)


def infer(q, banks, keep, side, local):
    n = side // 16
    mask = cv2.resize(keep.astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST)
    whole = nearest(q[:1], banks[0], n)[0] * mask
    crop = nearest(q[1:], banks[1], n) if local else None
    return whole, crop


def maps(whole, crop, keep, wh):
    w = core.render_whole(whole)
    return [w, .5 * w + .5 * core.stitch(crop, wh, keep)] if crop is not None else [w]


def timed(net, masker, image, banks, side, local):
    torch.cuda.synchronize()
    start = time.perf_counter()
    arrays, wh = views(image, side, local)
    q = encode(net, arrays)
    keep = support(masker, image)
    w, c = infer(q, banks, keep, side, local)
    score = core.top(maps(w, c, keep, wh)[-1])
    torch.cuda.synchronize()
    return time.perf_counter() - start, score


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["main", "large"])
    args = parser.parse_args()
    local = args.stage == "main"
    side = 512 if local else 1152
    dst = ROOT / args.stage
    dst.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(20261023)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.43)
    manifest = core.read(legacy.MF)
    full = legacy.BASE / "course_runtime/full_manifest.json"
    assert core.sha(legacy.MF) == legacy.EXPECT and core.sha(full) == "044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    hashes = {x["image"]: x["image_audit"]["sha256"] for x in core.read(full)["samples"]}
    assert core.sha(WEIGHT) == EXPECTED_WEIGHT and core.sha(legacy.W) == core.WEIGHT_SHA
    net = torch.hub.load(str(STRONG / "source/dinov3"), "dinov3_vitb16", source="local", pretrained=False)
    net.load_state_dict(torch.load(WEIGHT, weights_only=True, map_location="cpu"), strict=True)
    net.eval().requires_grad_(False).cuda()
    masker = legacy.dinov2_vits14(pretrained=False)
    masker.load_state_dict(torch.load(legacy.W, weights_only=True, map_location="cpu"), strict=True)
    masker.eval().requires_grad_(False).cuda()
    identity = dict(source=core.sha(__file__), protocol=core.sha(ROOT / "protocol.md"), manifest=legacy.EXPECT,
                    weight=EXPECTED_WEIGHT, legacy=core.sha(legacy.__file__), core=core.sha(core.__file__),
                    foreground=core.sha(legacy.geometry.__file__), side=side)
    if (dst / "identity.json").exists():
        assert core.read(dst / "identity.json") == identity
    core.save(dst / "identity.json", identity)
    start = time.perf_counter()
    for name, cell in manifest["classes"].items():
        folder = dst / name
        folder.mkdir(exist_ok=True)
        if (folder / "complete.json").exists():
            continue
        cal = cell["seeds"]["0"]["4"]["calibration"]
        ids = cal + cell["test"]
        refs = [cell["seeds"][str(s)]["4"]["references"] for s in (0, 1, 2)]
        assert len(cal) == 20 and len(ids) == len(set(ids))
        assert all(len(set(r)) == 4 and not set(r).intersection(ids) for r in refs)
        assert all(cell["seeds"][str(s)]["4"]["calibration"] == cal for s in (0, 1, 2))
        for image in set(sum(refs, [])) | set(ids):
            assert core.sha(DATA / image) == hashes[image]
        print("BUILD", args.stage, name, flush=True)
        banks = [bank(net, r, side, local) for r in refs]
        for w, c in banks:
            assert w.shape == (32 * (side // 16) ** 2, 768)
            if local:
                assert c.shape == (4 * len(w), 768)
        # Single calibration image validates the frozen support and an independent reference split.
        first = cal[0]
        keep = support(masker, first)
        with np.load(OLD / "anchor" / name / (legacy.key(first) + ".npz")) as a:
            assert a["image"].item() == first and np.array_equal(keep, a["keep"])
        arrays, _ = views(first, side, local)
        q = encode(net, arrays)
        for features, b in [(q[:1], banks[0][0])] + ([(q[1:], banks[0][1])] if local else []):
            sample = features.flatten(0, 1)[:8]
            direct = 1 - (sample @ b.T).amax(1)
            separate = torch.stack([1 - (sample @ part.T).amax(1) for part in b.chunk(4)]).amin(0)
            assert torch.allclose(direct, separate, atol=2e-5, rtol=0)
        times = {}
        for use_crop in ([False, True] if local else [False]):
            timed(net, masker, first, banks[0], side, use_crop)
            times["hi" if use_crop else "whole"] = [timed(net, masker, image, banks[0], side, use_crop)[0] for image in cal]
        core.save(folder / "smoke.json", {"status":"PASS", "side":side, "timings_seconds":times, "gpu":legacy.snap()})
        print("SMOKE_PASS", args.stage, name, flush=True)
        grid_hashes = {}
        for i, image in enumerate(ids):
            arrays, wh = views(image, side, local)
            q = encode(net, arrays)
            keep = support(masker, image)
            distances = [infer(q, pair, keep, side, local) for pair in banks]
            items = {"whole":np.stack([a for a, _ in distances]), "keep":keep, "wh":wh, "image":image}
            if local:
                items["crop"] = np.stack([a for _, a in distances])
            for field in (["whole", "crop"] if local else ["whole"]):
                assert np.isfinite(items[field]).all() and items[field].min() >= 0 and items[field].max() <= 2.0001
            path = folder / (legacy.key(image) + ".npz")
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, **items)
            os.replace(tmp, path)
            grid_hashes[image] = core.sha(path)
            if i % 20 == 0:
                print("SCORED", args.stage, name, i+1, len(ids), flush=True)
        core.save(folder / "complete.json", {"ids":ids, "refs":refs, "hashes":grid_hashes, "identity":identity})
        print("CLASS_COMPLETE", args.stage, name, flush=True)
        del banks, w, c, b
    core.save(dst / "seal.json", {"status":"SCORES_SEALED", "identity":identity, "classes":{c:core.sha(dst/c/"complete.json") for c in manifest["classes"]}, "elapsed":time.perf_counter()-start})


if __name__ == "__main__":
    main()
