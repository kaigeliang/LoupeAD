"""Score whole images and windows with a matched nearest-neighbor or subspace rule."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
from budget_host import core, dataset, legacy, windows

GEOMS = ("w448", "w840", "crop")
DRAWS = (0, 1, 2)


def emit(path, data):
    core.save(path, data)


def digest(path):
    return core.sha(path)


def identity(ds, rule, manifest):
    return dict(dataset=ds, rule=rule, manifest=manifest, protocol=digest(ROOT/"protocol.md"),
                source=digest(__file__), host_code=digest(ROOT/"budget_host.py"), weight=core.WEIGHT_SHA)


def images(path, geom):
    if geom == "crop":
        return windows(path, 448)
    side = int(geom[1:])
    with Image.open(path) as im:
        return [np.asarray(im.convert("RGB").resize((side,side), Image.Resampling.BILINEAR))], im.size


def encode(model, arrays):
    device = next(model.parameters()).device
    features = []
    for i in range(0, len(arrays), 2):
        x = torch.from_numpy(np.stack(arrays[i:i+2]).transpose(0,3,1,2).copy()).to(device).float()/255
        x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        features.append(model.get_intermediate_layers(x, n=1)[0])
    return torch.cat(features)


def fit(bank, rule):
    if rule == "nn":
        return bank
    x = bank.double()
    mu = x.mean(0)
    x -= mu
    eig, basis = torch.linalg.eigh(x.T@x)
    eig = eig.flip(0).clamp_min(0)
    count = int(torch.searchsorted(eig.cumsum(0), .99*eig.sum()).item())+1
    return mu.float(), basis[:, -count:].float()


def score(q, state, rule):
    if rule == "nn":
        return torch.cat([(1-(b@state.T).amax(1)).clamp_min(0) for b in q.split(256)])
    mu, basis = state
    z = q-mu
    return torch.linalg.vector_norm(z-(z@basis)@basis.T, dim=-1)


def forward(model, path, geom, state, rule):
    arr, wh = images(path, geom)
    tokens = encode(model,arr)
    side = int(tokens.shape[1]**.5)
    raw = tokens if geom == "w448" else encode(model,images(path,"w448")[0])
    keep = legacy.geometry.foreground_mask(raw[0].cpu().numpy(),legacy.BACK)
    q = F.normalize(tokens,dim=-1).flatten(0,1)
    distances = [score(q, s, rule).reshape(len(arr),side,side).cpu().numpy() for s in state]
    return distances, keep, wh


def render(grid, keep, wh):
    if len(grid)==4:
        return core.stitch(grid,wh,keep)
    n=grid.shape[-1]
    mask=cv2.resize(keep.astype(np.uint8),(n,n),interpolation=cv2.INTER_NEAREST)
    return core.render_whole(grid[0]*mask)


def configure(device):
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    assert digest(legacy.W)==core.WEIGHT_SHA
    net=legacy.dinov2_vits14(pretrained=False)
    net.load_state_dict(torch.load(legacy.W,map_location="cpu",weights_only=True))
    return net.eval().to(device)


def produce(ds, rule, normal_only, device):
    model=configure(device)
    spec, rgb, hashes, manifest=dataset(ds)
    stamp=identity(ds,rule,manifest)
    dest=ROOT/("cpu_preflight" if normal_only else "scores")/ds/rule
    inventory={}
    for cat in (list(spec)[:1] if normal_only else list(spec)):
        meta=spec[cat]
        folder=dest/cat
        idx=folder/"complete.json"
        if idx.exists():
            assert core.read(idx)["identity"] == stamp
            inventory[cat]=digest(idx)
            continue
        folder.mkdir(parents=True,exist_ok=True)
        draws=(0,) if normal_only else DRAWS
        refs=[meta["seeds"][str(s)]["4"]["references"] for s in draws]
        calib=meta["seeds"]["0"]["4"]["calibration"]
        query=calib[:1] if normal_only else meta["test"]
        all_refs=sorted(set(sum(refs,[])))
        assert all(len(set(rr))==4 for rr in refs) and not set(all_refs)&set(query+calib)
        for n in set(query+all_refs+calib):
            assert digest(rgb/n)==hashes[n]
        files={}
        latencies={}
        for geom in GEOMS:
            banks={}
            for n in all_refs:
                arr,_=images(rgb/n,geom)
                rot=legacy.rotate(arr,arr[0].shape[0])
                banks[n]=F.normalize(encode(model,rot),dim=-1).flatten(0,1)
            states=[fit(torch.cat([banks[n] for n in rr]),rule) for rr in refs]
            if normal_only:
                q=F.normalize(encode(model, images(rgb/query[0],geom)[0]),dim=-1).flatten(0,1)[:3]
                bank=torch.cat([banks[n] for n in refs[0]])
                if rule=="nn":
                    expected=(q.cpu().numpy()@bank.cpu().numpy().T).max(1)
                    np.testing.assert_allclose(score(q,states[0],rule).cpu(),1-expected,atol=3e-6)
                else:
                    x=bank.double().cpu().numpy()
                    mu=x.mean(0); x-=mu
                    singular, basis=np.linalg.eigh(x.T@x)
                    count=np.searchsorted(np.cumsum(singular[::-1]),singular.sum()*.99)+1
                    z=q.cpu().numpy()-mu
                    expected=np.linalg.norm(z-z@basis[:,-count:]@basis[:,-count:].T,axis=1)
                    np.testing.assert_allclose(score(q,states[0],rule).cpu(),expected,atol=3e-6)
            del banks
            if device=="cuda":
                latencies[geom]=[]
                for n in calib[:2]+calib:
                    torch.cuda.synchronize()
                    start=time.perf_counter()
                    g, keep, wh=forward(model,rgb/n,geom,states[:1],rule)
                    core.top(render(g[0],keep,wh))
                    torch.cuda.synchronize()
                    latencies[geom].append(time.perf_counter()-start)
                latencies[geom]=latencies[geom][2:]
            for n in query:
                grid,keep,wh=forward(model,rgb/n,geom,states,rule)
                assert np.isfinite(grid).all()
                path=folder/(legacy.key(n)+"_"+geom+".npz")
                tmp=path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,grid=np.array(grid),keep=keep,wh=wh,image=n)
                tmp.replace(path)
                files.setdefault(n,{})[geom]=digest(path)
            del states
        emit(idx,dict(identity=stamp, references=refs, ids=query, files=files, query_seconds=latencies,
                      timing_ids=calib, gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),class_name=cat))
        inventory[cat]=digest(idx)
        print(ds,rule,cat,"COMPLETE",flush=True)
        if normal_only:
            break
    emit(dest/"seal.json",dict(identity=stamp,classes=inventory))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dataset",choices=["visa","mvtec"])
    p.add_argument("rule",choices=["nn","pca"])
    p.add_argument("--cpu-smoke",action="store_true")
    a=p.parse_args()
    with torch.inference_mode():
        produce(a.dataset,a.rule,a.cpu_smoke,"cpu" if a.cpu_smoke else "cuda")
