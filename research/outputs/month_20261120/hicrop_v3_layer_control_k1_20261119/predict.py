"""Run DINOv3 HiCrop on RGB images in the existing TAI experiment environment."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from produce import core, legacy, STRONG, WEIGHT, EXPECTED_WEIGHT, nearest, support, views

SIDE = 512

def load_models():
    if core.sha(WEIGHT) != EXPECTED_WEIGHT or core.sha(legacy.W) != core.WEIGHT_SHA:
        raise ValueError("Encoder weights differ from the evaluated weights")
    encoder = torch.hub.load(str(STRONG/"source/dinov3"),"dinov3_vitb16",source="local",pretrained=False)
    encoder.load_state_dict(torch.load(WEIGHT, weights_only=True, map_location="cpu"))
    masker = legacy.dinov2_vits14(pretrained=False)
    masker.load_state_dict(torch.load(legacy.W, weights_only=True, map_location="cpu"))
    return encoder.eval().requires_grad_(False).cuda(), masker.eval().requires_grad_(False).cuda()

def descriptors(encoder, arrays, blocks):
    by_block = [[] for _ in blocks]
    for start in range(0, len(arrays), 4):
        batch = np.stack(arrays[start:start+4]).transpose(0,3,1,2).copy()
        x = torch.from_numpy(batch).cuda().float().div_(255)
        x = (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        for dest, features in zip(by_block,encoder.get_intermediate_layers(x,n=blocks),strict=True):
            dest.append(F.normalize(features,dim=-1))
    return [torch.cat(batches) for batches in by_block]

def build_banks(encoder, references, blocks):
    per_layer = [[] for _ in blocks]
    for name in references:
        arrays, _ = views(name, SIDE, True)
        rotated = legacy.rotate(arrays[1:], SIDE)
        for target, feats in zip(per_layer,descriptors(encoder,rotated,blocks),strict=True):
            target.append(feats.flatten(0,1))
    return [torch.cat(parts) for parts in per_layer]

def score_image(encoder, masker, query, blocks, banks):
    arrays, wh = views(query,SIDE,True)
    keep = support(masker,query)
    maps = []
    for q,bank in zip(descriptors(encoder,arrays[1:],blocks),banks,strict=True):
        maps.append(core.stitch(nearest(q,bank,SIDE//16),wh,keep))
    heat = np.mean(maps,axis=0,dtype=np.float32)
    return float(core.top(heat)), heat

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,nargs="+",required=True)
    parser.add_argument("--query",type=Path,nargs="+",required=True)
    parser.add_argument("--mode",choices=("third-last","equal-mean"),default="third-last")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    refs=[p.resolve(strict=True) for p in args.reference]
    queries=[p.resolve(strict=True) for p in args.query]
    if len(set(refs)) != len(refs) or set(refs).intersection(queries):
        parser.error("Use distinct references disjoint from the query set.")
    args.output.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(20261023)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    encoder,masker=load_models()
    blocks=[len(encoder.blocks)-3]
    if args.mode=="equal-mean":
        blocks.append(len(encoder.blocks)-1)
    banks=build_banks(encoder,refs,blocks)
    results=[]
    for i,query in enumerate(queries):
        score,heat=score_image(encoder,masker,query,blocks,banks)
        filename=f"map_{i:04d}.npy"
        np.save(args.output/filename,heat,allow_pickle=False)
        results.append(dict(query=str(query),map=filename,image_score=score))
    core.save(args.output/"predictions.json",dict(mode=args.mode,blocks=blocks,references=list(map(str,refs)),results=results))

if __name__=="__main__":
    main()
