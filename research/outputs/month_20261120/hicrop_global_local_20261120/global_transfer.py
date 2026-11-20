"""Evaluate the same normal subspaces across nested draws, sharing deterministic RGB forwards."""
import argparse
from collections import defaultdict
import os
import random
import sys
import time

from global_branch import HIAD, MODEL_ROOT, NATIVE, WEIGHT
from score import HERE, CROSS, SEEDS, core, manifest

for path in reversed([MODEL_ROOT/"source/extra_deps",MODEL_ROOT/"source/deps",MODEL_ROOT/"source/code",
                      MODEL_ROOT/"source/code/src",HIAD/"compat_site",HIAD/"extra_site"]):
    sys.path.insert(0,str(path))

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as VF
from src.subspacead.core.extractor import FeatureExtractor
from src.subspacead.post_process.scoring import post_process_map

TAPS = (29,28,27,26,25,24,23)  # indices -12 through -18 in a 41-entry hidden-state tuple
G = 48
D = 1536


class Encoder:
    def __init__(self):
        self.initial_states = {}
        consumed = True
        for s in SEEDS:
            torch.manual_seed(s)
            before = torch.get_rng_state()
            if consumed:
                if hasattr(self,"extractor"):
                    del self.extractor
                self.extractor = FeatureExtractor(str(WEIGHT))
                consumed = not torch.equal(before,torch.get_rng_state())
            self.initial_states[s] = torch.get_rng_state()
        self.model = self.extractor.model
        assert len(self.model.encoder.layer) == 40 and self.model.config.num_register_tokens == 4
        self.model.set_attn_implementation("sdpa")

    def __call__(self, images):
        size = {"width":672,"height":672}
        inputs = self.extractor.processor(images=images,return_tensors="pt",do_resize=True,size=size,
                                          do_center_crop=False,crop_size=size)
        hidden = self.model.embeddings(inputs.pixel_values.cuda())
        taps = []
        for idx, block in enumerate(self.model.encoder.layer,1):
            hidden = block(hidden,None)
            if idx in TAPS:
                taps.append(hidden[:,5:])
            if idx == TAPS[0]:
                break
        fused = torch.stack(taps[::-1],dim=0).mean(0)
        assert fused.shape == (len(images),G*G,D)
        return fused


def reference_schedule(refs, seed, initial, rotate=True):
    refs = list(refs)
    random.Random(seed).shuffle(refs)
    rng = torch.Generator()
    rng.set_state(initial)
    passes = []
    for _ in range(2):
        sequence = []
        for name in refs:
            sequence.append((name,None))
            if rotate:
                for _ in range(30):
                    angle = float(torch.empty(1).uniform_(0,345,generator=rng).item())
                    sequence.append((name,angle))
        passes.append(sequence)
    return passes


def fit(encoder, cat, refs, images, batch):
    usage = defaultdict(list)
    n_tokens = {}
    for key, references in refs.items():
        k,s = key
        passes = reference_schedule(references,s,encoder.initial_states[s],cat != "transistor")
        n_tokens[key] = len(passes[0])*G*G
        for pass_id, sequence in enumerate(passes):
            for v in sequence:
                usage[v].append((key,pass_id))
    keys = list(usage)
    sums = {key:torch.zeros((2,D),dtype=torch.float64,device="cuda") for key in refs}
    grams = {key:torch.zeros((D,D),dtype=torch.float64,device="cuda") for key in refs}
    for j in range(0,len(keys),batch):
        group = keys[j:j+batch]
        rgb = [images[n] if angle is None else VF.rotate(images[n],angle,fill=0) for n,angle in group]
        feats = encoder(rgb)
        for key, tokens in zip(group,feats,strict=True):
            totals = tokens.sum(0,dtype=torch.float64)
            targets = usage[key]
            gram = None
            if any(p == 1 for _,p in targets):
                double = tokens.double()
                gram = double.T@double
            for cell, pass_id in targets:
                sums[cell][pass_id] += totals
                if pass_id == 1:
                    grams[cell] += gram
        if j%96 == 0:
            print("GLOBAL_VIEWS",cat,j+len(group),len(keys),flush=True)
    models = {}
    for key, gram in grams.items():
        size = n_tokens[key]
        mean = sums[key][0] / size
        total = sums[key][1]
        cov = (gram - torch.outer(mean,total) - torch.outer(total,mean) + size*torch.outer(mean,mean))/(size-1)
        eig, vectors = torch.linalg.eigh(cov)
        vals = eig.flip((0,))
        n = int(torch.searchsorted(vals.cumsum(0)/vals.sum(),.99)) + 1
        models[key] = (mean.float(),vectors[:,-n:].flip((1,)).float().contiguous())
    return models


def scores(tokens, params):
    mu, vectors = params
    recon = ((tokens-mu)@vectors)@vectors.T + mu
    dist = ((tokens-recon)**2).sum(-1).reshape(G,G).cpu().numpy()
    mp = post_process_map(dist,672)
    native = core.top(mp)
    return native,cv2.resize(mp,(448,448),interpolation=cv2.INTER_LINEAR)


def load_view(rgb, hashes, name):
    assert core.sha(rgb/name) == hashes[name]
    with Image.open(rgb/name) as f:
        return f.convert("RGB")


def run(encoder,cat,shots,seeds,audit,batch):
    data,msha = manifest("mvtec")
    meta = data[cat]
    rgb = CROSS/"mvtec/rgb"
    hashes = core.read(CROSS/"mvtec/image_hashes.json")
    assert core.sha(CROSS/"mvtec/image_hashes.json")==core.read(CROSS/"frozen_receipt.json")["hashes_sha256"]
    all_refs = {(k,s):meta["seeds"][str(s)][str(k)]["references"] for k in shots for s in seeds}
    ids = meta["seeds"]["0"]["1"]["calibration"]+meta["test"]
    assert len(set(ids)) == len(ids)
    for (k,s), rs in all_refs.items():
        assert len(set(rs)) == k and not set(rs).intersection(ids)
        assert meta["seeds"][str(s)][str(k)]["calibration"] == ids[:20]
    root = HERE/"global/mvtec"/cat
    out = {key:root/f"k{key[0]}_s{key[1]}" for key in all_refs}
    native_path = root/"k1_s0"
    if audit:
        assert tuple(all_refs)==((1,0),) and (native_path/"complete.json").is_file()
        selected = list(range(0,len(ids),max(1,len(ids)//16)))
    else:
        audit_receipt = core.read(HERE/"checks/global_transfer.json")
        assert audit_receipt["passed"] and audit_receipt["source"] == core.sha(__file__)
        selected = range(len(ids))
    refs = {}
    for key,r in all_refs.items():
        p = out[key]/"complete.json"
        if p.exists():
            old = core.read(p)
            assert old["references"] == r and old["query_ids"] == ids and old["manifest"] == msha
            if not audit:
                continue
        refs[key] = r
    if not refs:
        return
    inputs = {n:load_view(rgb,hashes,n) for rs in refs.values() for n in rs}
    models = fit(encoder,cat,refs,inputs,batch)
    for key in refs:
        out[key].mkdir(exist_ok=True,parents=True)
    diffs = []
    for start in range(0,len(selected),batch):
        selection = list(selected[start:start+batch])
        query = encoder([load_view(rgb,hashes,ids[i]) for i in selection])
        for row,i in enumerate(selection):
            for key, params in models.items():
                score,mp = scores(query[row],params)
                assert mp.shape == (448,448) and np.isfinite(mp).all() and np.min(mp) >= 0
                path = out[key]/f"q{i:05}.npz"
                if audit:
                    with np.load(path) as z:
                        target, native_score = z["anomaly_map"],float(z["score"])
                    cache = HERE/"global_tokens"/cat/cat/(hashes[ids[i]]+".npz")
                    with np.load(cache) as z:
                        other = z["tokens"].reshape(G*G,D)
                    qdiff = np.abs(query[row].cpu().numpy()-other)
                    diffs.append(dict(i=i,tokens_max=float(qdiff.max()),tokens_rms=float(np.sqrt(np.mean(qdiff**2))),
                                      native=native_score,fast=score,map_max=float(np.abs(mp-target).max()),
                                      map_peak=float(target.max()),
                                      map_rms_relative=float(np.linalg.norm(mp-target)/np.linalg.norm(target))))
                else:
                    temp = path.with_suffix(".partial.npz")
                    np.savez(temp,anomaly_map=mp,score=np.float64(score))
                    os.replace(temp,path)
        if start%32 == 0:
            print("GLOBAL_QUERY",cat,start+len(selection),len(selected),flush=True)
    if audit:
        # Native and accelerated 448 maps must agree to within 0.1% relative RMS.
        # Score tolerance is 0.05% relative, much smaller than a reference-draw fluctuation.
        good = all(d["map_rms_relative"] <= .001 and abs(d["native"]-d["fast"])/d["native"] <= .0005 for d in diffs)
        core.save(HERE/f"checks/native_{cat}.json",dict(passed=good,category=cat,source=core.sha(__file__),
                   rank=models[1,0][1].shape[1],checks=diffs))
        assert good, (cat,max(d["map_rms_relative"] for d in diffs))
    else:
        for (k,s),r in refs.items():
            core.save(out[k,s]/"complete.json",dict(category=cat,k=k,seed=s,references=r,query_ids=ids,
                      manifest=msha,exporter=core.sha(__file__),native=core.sha(NATIVE),protocol=core.sha(HERE/"protocol.md"),
                      reference_rank=models[k,s][1].shape[1]))
        print("GLOBAL_COMPLETE",cat,sorted(refs),flush=True)


@torch.inference_mode()
def main():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("categories",nargs="+")
    p.add_argument("--audit",action="store_true")
    p.add_argument("--shots",type=int,nargs="+",default=[1,2,4,8])
    p.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    p.add_argument("--batch",type=int,default=3)
    a=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    assert core.sha(NATIVE)=="7d7e944cbe621af7f594ebcc93d7c4845d228c71d3981a53c99746f1bb952a8a"
    assert core.sha(WEIGHT/"model.safetensors")=="c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051"
    encoder=Encoder()
    for cat in a.categories:
        start=time.monotonic()
        run(encoder,cat,a.shots,a.seeds,a.audit,a.batch)
        print("ELAPSED",cat,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()
