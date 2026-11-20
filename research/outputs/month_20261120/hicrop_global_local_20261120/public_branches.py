"""Generate exact local grids or whole-image residual fields on released VisA references."""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from score import core


def prepare(meta, rgb):
    references = [c["references"] for c in meta["cells"]]
    ids = meta["test"]
    refs = sorted(set(n for group in references for n in group))
    assert len(ids)==len(set(ids)) and not set(ids).intersection(refs)
    for n in [*refs,*ids]:
        assert core.sha(rgb/n)==meta["sha256"][n]
    return ids, references


def local(models, meta, rgb):
    from local_branch import exact_nearest, native, tap_features
    model,masker,side,_=models
    names,refs=prepare(meta,rgb)
    unique=list(dict.fromkeys(n for group in refs for n in group))
    banks=[]
    for n in unique:
        im,_=native.windows(rgb/n,side)
        banks.append(tap_features(model,native.legacy.rotate(im,side)))
    selections=[[unique.index(n) for n in group] for group in refs]
    fields=np.empty((len(names),len(refs),2,4,32,32),np.float32)
    masks=[]
    dims=[]
    for i,n in enumerate(names):
        tiles,wh=native.windows(rgb/n,side)
        with Image.open(rgb/n) as im:
            img=im.convert("RGB")
            whole=np.asarray(img.resize((side,side),Image.Resampling.BILINEAR))
            small=np.asarray(img.resize((448,448),Image.Resampling.BILINEAR))
        q=tap_features(model,[whole,*tiles])[:,-4096:]
        distances=torch.stack([exact_nearest(q,b) for b in banks])
        for j,sel in enumerate(selections):
            fields[i,j]=distances[sel].amin(0).cpu().numpy()
        desc=native.legacy.encode(masker,[small],raw=True)
        masks.append(native.legacy.geometry.foreground_mask(desc[0],native.legacy.BACK))
        dims.append(wh)
    assert np.isfinite(fields).all() and fields.min()>=0
    return dict(ids=names,grid=fields,keep=masks,wh=dims)


def whole(encoder,meta,rgb,category,batch):
    from global_transfer import G, fit, scores, post_process_map
    ids,groups=prepare(meta,rgb)
    keys=[(c["k"], int(c.get("augmentation_seed", {42:0,43:1,44:2,45:2}.get(c["seed"],c["seed"])))) for c in meta["cells"]]
    assert len(set(keys))==len(keys)
    images={}
    for n in set(n for group in groups for n in group):
        with Image.open(rgb/n) as f: images[n]=f.convert("RGB")
    params=fit(encoder,category,dict(zip(keys,groups,strict=True)),images,batch)
    dist=np.empty((len(ids),len(keys),G,G),np.float32)
    values=np.empty((len(ids),len(keys)),np.float64)
    for start in range(0,len(ids),batch):
        rgbs=[]
        for n in ids[start:start+batch]:
            with Image.open(rgb/n) as src: rgbs.append(src.convert("RGB"))
        encoded=encoder(rgbs)
        for offset,tokens in enumerate(encoded):
            i=start+offset
            for j,key in enumerate(keys):
                mu,v=params[key]
                recon=((tokens-mu)@v)@v.T+mu
                field=((tokens-recon)**2).sum(-1).reshape(G,G).cpu().numpy()
                original=post_process_map(field,672)
                value=core.top(original)
                if i==0:
                    score,mp=scores(tokens,params[key])
                    assert score==value
                    assert np.array_equal(mp,cv2.resize(original,(448,448),interpolation=cv2.INTER_LINEAR))
                dist[i,j]=field
                values[i,j]=value
    assert np.isfinite(values).all() and (dist>=0).all()
    return dict(ids=ids,field=dist,image_score=values)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("branch",choices=["local","whole"])
    p.add_argument("--manifest",required=True,type=Path)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--categories",nargs="+",required=True)
    p.add_argument("--batch",type=int,default=3)
    a=p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if a.branch=="local":
        from local_branch import native
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(20261023)
        model=native.load_models("v3")
        backbone=model[-1]
    else:
        from global_transfer import Encoder, WEIGHT
        backbone=core.sha(WEIGHT/"model.safetensors")
        assert backbone=="c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051"
        model=Encoder()
    spec=core.read(a.manifest)
    dest=a.out/a.branch
    dest.mkdir(exist_ok=True,parents=True)
    stamp=dict(manifest=core.sha(a.manifest),source=core.sha(__file__),branch=a.branch,weight=backbone,
               source_model=core.sha(Path(__file__).parent/("global_transfer.py" if a.branch=="whole" else "local_branch.py")))
    for cat in a.categories:
        meta=spec["classes"][cat]
        path=dest/f"{cat}.npz"
        receipt=dest/f"{cat}.json"
        if receipt.exists():
            prev=core.read(receipt)
            assert prev["identity"]==stamp and prev["scores"]==core.sha(path)
            continue
        arrays=whole(model,meta,a.rgb,cat,a.batch) if a.branch=="whole" else local(model,meta,a.rgb)
        tmp=path.with_suffix(".partial.npz")
        np.savez(tmp,**arrays)
        os.replace(tmp,path)
        core.save(receipt,dict(identity=stamp,category=cat,cells=meta["cells"],scores=core.sha(path)))
        print("PUBLIC_BRANCH_SEALED",a.branch,cat,flush=True)


if __name__=="__main__": main()
