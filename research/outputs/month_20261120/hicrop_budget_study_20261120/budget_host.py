"""Resolve the existing frozen data and renderer on the two experiment hosts."""
from pathlib import Path
from types import SimpleNamespace
import sys
import hashlib
import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
if (ROOT.parent/"hicrop_cross_encoder_20261119/run.py").exists():
    sys.path.insert(0,str(ROOT.parent/"hicrop_cross_encoder_20261119"))
    from run import core, legacy, dataset, windows
    MV=ROOT.parent/"hicrop_cross_encoder_20261119/mvtec"
    VISA=legacy.BASE/"course_runtime/full_manifest.json"
    EVALUATOR=legacy.BASE/"course_runtime/crop6_evaluate.py"
else:
    PROJECT=Path.home()/"projects/related_baselines_setup_20261117"
    ORIGIN=Path.home()/"runs/visa12_shot_comparison_20261116"
    SRC=ORIGIN/"source"
    MV=PROJECT/"mvtec_course_20261118"
    VISA=ORIGIN/"inputs/full_manifest.json"
    EVALUATOR=PROJECT/"crop6_evaluate.py"
    sys.path.insert(0,str(SRC))
    sys.path.insert(0,str(SRC/"assets/third_party/dinov2"))
    import pilot_core as core
    import geometry
    from dinov2.hub.backbones import dinov2_vits14

    def rotate(arr,side):
        out=[]
        for angle in range(0,360,45):
            matrix=cv2.getRotationMatrix2D((side/2,side/2),angle,1.)
            out.extend([v if angle==0 else cv2.warpAffine(v,matrix,(side,side),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for v in arr])
        return out

    legacy=SimpleNamespace(W=SRC/"assets/weights/dinov2_vits14_pretrain.pth",geometry=geometry,
        BACK=SRC/"assets/third_party/AnomalyDINO/src/backbones.py",dinov2_vits14=dinov2_vits14,
        rotate=rotate,key=lambda n:hashlib.sha256(n.encode()).hexdigest()[:20])

    def windows(path,side):
        with Image.open(path) as f:
            im=f.convert("RGB")
            return [np.asarray(im.crop(box).resize((side,side),Image.Resampling.BILINEAR)) for box in core.boxes(*im.size)],im.size

    def dataset(ds):
        if ds=="mvtec":
            manifest=MV/"manifest.json"
            assert core.sha(manifest)=="4387fd2a526b34063cc6944af1c93487aefc76948669bfb28b0e4f3c05fdd6eb"
            assert core.sha(MV/"image_hashes.json")=="d0489e676dce57788b86ebf172b01888b8d53ac2aeda0a995d51b10fe3da179f"
            return core.read(manifest)["classes"], MV/"core_input/assets/rgb",core.read(MV/"image_hashes.json"),core.sha(manifest)
        manifest=PROJECT/"course_runtime/course_manifest.json"
        assert core.sha(manifest)=="b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c"
        assert core.sha(VISA)=="044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
        return core.read(manifest)["classes"],SRC/"assets/rgb",{r["image"]:r["image_audit"]["sha256"] for r in core.read(VISA)["samples"]},core.sha(manifest)
