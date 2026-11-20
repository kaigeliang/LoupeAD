"""Generate the same DINOv2-S foreground estimates on normal reference images."""
import cv2
import numpy as np
from PIL import Image
import torch

from local_branch import native
from score import BASE,CROSS,HERE,core,manifest
from support import reliability


@torch.inference_mode()
def build():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model,_,side,digest=native.load_models("v2")
    for ds in ("visa","mvtec"):
        meta,split=manifest(ds)
        names=sorted({n for c in meta.values() for s in c["seeds"].values() for n in s["8"]["references"]})
        rgb=BASE/"hiad_course_20261117/data" if ds=="visa" else CROSS/"mvtec/rgb"
        audit=core.read(HERE/"visa_rgb_allshots.json" if ds=="visa" else CROSS/"mvtec/image_hashes.json")
        masks=[]
        confidence=[]
        for n in names:
            assert core.sha(rgb/n)==audit[n]
            with Image.open(rgb/n) as im:
                x=np.asarray(im.convert("RGB").resize((side,side),Image.Resampling.BILINEAR))
            tokens=native.legacy.encode(model,[x],raw=True)
            m=native.legacy.geometry.foreground_mask(tokens[0],native.legacy.BACK).astype(bool).reshape(32,32)
            conf=reliability(x,m)
            assert 0<=conf<=1+1e-8 and m.shape==(32,32)
            masks.append(m)
            confidence.append(conf)
        out=HERE/"support_references"
        out.mkdir(exist_ok=True)
        path=out/f"{ds}.npz"
        np.savez(path,ids=names,masks=masks,reliability=confidence)
        core.save(path.with_suffix(".json"),dict(sha=core.sha(path),weights=digest,manifest=split,
              protocol=core.sha(HERE/"support_protocol.md"),method=core.sha(HERE/"support.py"),images=len(names)))
        print("REFERENCE_MASKS",ds,len(names),flush=True)


if __name__=="__main__":build()
