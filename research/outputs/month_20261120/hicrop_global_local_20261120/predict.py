"""Predict image scores and 448-pixel anomaly maps from normal references and RGB queries."""
import argparse
from pathlib import Path

from local_branch import exact_nearest, native, tap_features
from global_transfer import Encoder, fit, scores as whole_score
from readout import combine, core
from boundary import ColorGuide, maps as boundary_maps
from prominence import image_score
from fallback import full_support, normal_confidence
from support import grid_canvas

import cv2
import numpy as np
from PIL import Image
import torch


@torch.inference_mode()
def predict(references,queries,category,seed,output,localization="fixed"):
    refs=[Path(n).resolve(strict=True) for n in references]
    paths=[Path(n).resolve(strict=True) for n in queries]
    if len(set(refs))!=len(refs) or not refs or not paths:
        raise ValueError("Provide distinct normal reference files and at least one query.")
    if localization not in ("fixed","normal-fallback"):
        raise ValueError("Unknown localization rule.")
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty prediction output directory.")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    global_model=Encoder()
    normals={}
    for n in refs:
        with Image.open(n) as im:
            normals[n]=im.convert("RGB")
    key=len(refs),seed
    normal_space=fit(global_model,category,{key:refs},normals,3)[key]
    local_model,masker,side,_=native.load_models("v3")
    confidences=[normal_confidence(masker,normals[n]) for n in refs] if localization=="normal-fallback" else []
    use_full=bool(confidences) and full_support(confidences)
    banks=[]
    for n in refs:
        views,_=native.windows(n,side)
        banks.append(tap_features(local_model,native.legacy.rotate(views,side)))
    records=[]
    for i,n in enumerate(paths):
        with Image.open(n) as im:
            full=im.convert("RGB")
        g,gm=whole_score(global_model([full])[0],normal_space)
        crops,wh=native.windows(n,side)
        image512=np.asarray(full.resize((side,side),Image.Resampling.BILINEAR))
        q=tap_features(local_model,[image512,*crops])[:,-4096:]
        grids=torch.stack([exact_nearest(q,bank) for bank in banks]).amin(0).cpu().numpy()
        small=np.asarray(full.resize((448,448),Image.Resampling.BILINEAR))
        tokens=native.legacy.encode(masker,[small],raw=True)
        keep=native.legacy.geometry.foreground_mask(tokens[0],native.legacy.BACK)
        coarse,values=combine(grids[0],grids[1],wh,keep,gm,g)
        guide=ColorGuide(small)
        _,_,heat=boundary_maps(grids[0],grids[1],wh,keep,guide,gm)
        f=output/f"q{i:05}.npz"
        detection=image_score(values[0],heat)
        if use_full:
            local=guide.project(grid_canvas(grids[0],grids[1],wh))
            heat=np.cbrt(local**2*gm)
        np.savez_compressed(f,heatmap=heat,coarse_heatmap=coarse,image_score=np.float64(detection),
                            branch_score=np.float64(values[0]),
                            crop_score=np.float64(values[1]),whole_score=np.float64(g))
        records.append(dict(input=str(n),input_sha256=core.sha(n),prediction=f.name,score=detection,sha256=core.sha(f)))
    core.save(output/"predictions.json",dict(references=[dict(path=str(n),sha256=core.sha(n)) for n in refs],
              category=category,seed=seed,pca_rank=normal_space[1].shape[1],queries=records,
              heatmap="full_guided_product" if use_full else "guided_product",localization=localization,
              reference_reliability=confidences,readout=core.sha(Path(__file__).resolve().parent/"boundary.py"),
              image_readout=core.sha(Path(__file__).resolve().parent/"prominence.py")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",nargs="+",required=True)
    p.add_argument("--query",nargs="+",required=True)
    p.add_argument("--category",default="",help="SubspaceAD disables reference rotation for transistor.")
    p.add_argument("--seed",type=int,choices=(0,1,2),default=0)
    p.add_argument("--localization",choices=("fixed","normal-fallback"),default="fixed")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    predict(a.reference,a.query,a.category,a.seed,a.output,a.localization)
