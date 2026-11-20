"""Recompute the pre-mask cosine NN grids and compare with both historical seals."""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from produce import STRONG, WEIGHT, EXPECTED_WEIGHT, DATA, ROOT, legacy, core, bank, views, encode, nearest


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(20261023)
    np.random.seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(.30)
    cell = core.read(legacy.MF)["classes"]["macaroni2"]
    ids = cell["test"]
    refs = [cell["seeds"][str(i)]["4"]["references"] for i in range(3)]
    v3dir = ROOT/"main/macaroni2"
    seal = core.read(v3dir/"complete.json")
    assert core.sha(v3dir/"complete.json") == core.read(ROOT/"main/seal.json")["classes"]["macaroni2"]
    assert core.sha(legacy.MF)==legacy.EXPECT and refs==seal["refs"] and ids==seal["ids"][20:]
    full = legacy.BASE/"course_runtime/full_manifest.json"
    assert core.sha(full)=="044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"
    hashes = {r["image"]: r["image_audit"]["sha256"] for r in core.read(full)["samples"]}
    for im in set(ids + sum(refs,[])):
        assert hashes[im] == core.sha(DATA/im)
    with np.load(HERE/"v2_archive.npz") as archive:
        assert archive["ids"].tolist() == ids
        aw,ac,keep,wh = [archive[k] for k in ("whole","crop","keep","wh")]
    receipt = {}
    for model_name,side in [("v3",512),("v2",448)]:
        if model_name=="v2":
            net = legacy.dinov2_vits14(pretrained=False)
            weights = legacy.W
            assert core.sha(weights)==core.WEIGHT_SHA
        else:
            net = torch.hub.load(str(STRONG/"source/dinov3"), "dinov3_vitb16", source="local", pretrained=False)
            weights = WEIGHT
            assert core.sha(weights)==EXPECTED_WEIGHT
        net.load_state_dict(torch.load(weights, map_location="cpu",weights_only=True),strict=True)
        net.eval().requires_grad_(False).cuda()
        banks = [bank(net, r, side, True) for r in refs]
        raw_w,raw_c,ew,ec=[],[],0.,0.
        for i,im in enumerate(ids):
            a,size=views(im,side,True)
            assert tuple(wh[i])==size
            q=encode(net,a)
            w=np.stack([nearest(q[:1], pair[0],32)[0] for pair in banks])
            c=np.stack([nearest(q[1:], pair[1],32) for pair in banks])
            if model_name=="v3":
                path=v3dir/(legacy.key(im)+".npz")
                assert core.sha(path)==seal["hashes"][im]
                with np.load(path) as z:
                    assert np.array_equal(z["keep"],keep[i]) and np.array_equal(z["wh"],wh[i]) and z["image"].item()==im
                    target_w,target_c=z["whole"],z["crop"]
            else:
                target_w,target_c=aw[i],ac[i]
            ew=max(ew,float(np.abs(w*keep[i]-target_w).max()))
            ec=max(ec,float(np.abs(c-target_c).max()))
            assert max(ew,ec)<2e-5,(model_name,i,ew,ec)
            raw_w.append(w)
            raw_c.append(c)
            if (i+1)%50==0:print(model_name,i+1,ew,ec,flush=True)
        np.savez(HERE/(model_name+"_raw.npz"),ids=ids,whole=np.stack(raw_w),crop=np.stack(raw_c),keep=keep,wh=wh)
        receipt[model_name] = dict(images=len(ids),seeds=3,max_whole_error=ew,max_crop_error=ec,raw_sha256=core.sha(HERE/(model_name+"_raw.npz")))
        del net,banks
        torch.cuda.empty_cache()
    core.save(HERE/"parity.json",receipt)


if __name__=="__main__":
    run()
