"""Paired, single-host HiCrop/HiFusion timing with the frozen original DINOv2 path."""
import argparse
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image
import scipy
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
OLD=Path("/mnt/data/kaigeliang/hifusion_compute_match_20261118")
sys.path.insert(0,str(OLD))
import visa_large as v

ARMS=("HiCrop","HiFusion")
CORE_SHA="c3c3e5561da845d2847fb21a5b4371bd636cf2dff69ecdbaafada84dabb706d5"
WEIGHT_SHA="b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
FULL_SHA="044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c"


def sync():
    torch.cuda.synchronize()


def save(p,o):
    v.save(p,o)


def snap():
    return {"gpu":v.snap(),"apps":subprocess.check_output(
        ["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_gpu_memory","--format=csv,noheader"],text=True).strip(),
        "utc_epoch":time.time(),"load":os.getloadavg()}


def load_views(name,whole=True):
    with Image.open(v.DATA/name) as src:
        im=src.convert("RGB")
        wh=im.size
        w=np.array(im.resize((448,448),Image.Resampling.BILINEAR)) if whole else None
        h=[np.array(im.crop(b).resize((448,448),Image.Resampling.BILINEAR)) for b in v.core.boxes(*wh)]
    return w,h,wh


def build(net,refs,arm):
    sync()
    start=time.perf_counter()
    whole_parts,crop_parts=[],[]
    for im in refs:
        w,h,_=load_views(im,arm=="HiFusion")
        if w is not None:
            whole_parts.append(v.core.encode(net,v.rotate([w],448)).reshape(-1,384))
        crop_parts.append(v.core.encode(net,v.rotate(h,448)).reshape(-1,384))
    whole=torch.from_numpy(np.concatenate(whole_parts)).cuda() if whole_parts else None
    crop=torch.from_numpy(np.concatenate(crop_parts)).cuda()
    sync()
    elapsed=time.perf_counter()-start
    assert crop.shape==(131072,384)
    assert (whole is None if arm=="HiCrop" else whole.shape==(32768,384))
    return (whole,crop),elapsed


def predict(net,im,banks):
    sync()
    start=time.perf_counter()
    w,h,wh=load_views(im)
    raw=v.encode(net,[w],True)
    keep=v.geometry.foreground_mask(raw[0],v.BACK)
    qh=v.core.encode(net,h)
    wb,hb=banks
    if wb is not None:
        qw=F.normalize(torch.from_numpy(raw),dim=-1).numpy()
        gridw=v.match(qw,wb,(32,32))*keep
    gridc=v.match(qh,hb,(4,32,32))
    crop=v.core.stitch(gridc,wh,keep)
    out=crop if wb is None else .5*v.core.render_whole(gridw)+.5*crop
    score=v.core.top(out)
    sync()
    elapsed=time.perf_counter()-start
    return elapsed,score,out,crop,keep


def validate(p,im,got,arm,shot_index):
    with np.load(p,allow_pickle=False) as x:
        assert x["image"].item()==im
        keep=x["keep"]
        crop=v.core.stitch(x["H"][0,shot_index],tuple(x["wh"].tolist()),keep)
        expect=crop if arm=="HiCrop" else .5*v.core.render_whole(x["W"][0,shot_index])+.5*crop
    assert np.array_equal(keep,got[4])
    delta={"map":float(abs(got[2]-expect).max()),"crop_map":float(abs(got[3]-crop).max()),
           "image_score":abs(got[1]-v.core.top(expect))}
    assert max(delta.values())<=2e-5,(arm,im,delta)
    return {"image":im,"anchor_sha256":v.sha(p),"max_abs_delta":delta}


@torch.inference_mode()
def main():
    a=argparse.ArgumentParser()
    a.add_argument("stage",choices=["smoke","timing"])
    a.add_argument("--gpu",required=True)
    opt=a.parse_args()
    assert os.environ["CUDA_VISIBLE_DEVICES"]==opt.gpu and torch.cuda.device_count()==1
    assert v.sha(v.MF)==v.EXPECT and v.sha(v.W)==WEIGHT_SHA
    assert v.sha(v.SRC/"pilot_core.py")==CORE_SHA
    full=v.BASE/"course_runtime/full_manifest.json"
    assert v.sha(full)==FULL_SHA
    by_image={r["image"]:r for r in v.read(full)["samples"]} if hasattr(v,"read") else {
        r["image"]:r for r in v.json.loads(full.read_text())["samples"]}
    manifest=v.json.loads(v.MF.read_text())
    shot_index=manifest["shots"].index(4)
    cohorts={}
    for cls,spec in manifest["classes"].items():
        cohort=spec["seeds"]["0"]["4"]
        refs,ids=cohort["references"],cohort["calibration"]
        assert len(refs)==4 and len(ids)==20 and len(set(refs+ids))==24 and not set(refs+ids)&set(spec["test"])
        for im in refs+ids:
            row=by_image[im]
            assert not row["label"] and v.sha(v.DATA/im)==row["image_audit"]["sha256"]
        cohorts[cls]=(refs,ids)
    assert len(cohorts)==12 and sum(len(x[0]) for x in cohorts.values())==48
    assert len({im for _,ids in cohorts.values() for im in ids})==240
    refs,ids=cohorts["candle"]
    fingerprints={"manifest_sha256":v.sha(v.MF),"full_manifest_sha256":v.sha(full),"weights_sha256":v.sha(v.W),
                  "benchmark_sha256":v.sha(Path(__file__)),"protocol_sha256":v.sha(HERE/"PROTOCOL.md"),
                  "source_helpers":{"visa_large.py":v.sha(v.__file__),"pilot_core.py":v.sha(v.SRC/"pilot_core.py"),
                                    "geometry.py":v.sha(v.SRC/"geometry.py"),"backbones.py":v.sha(v.BACK)}}
    if opt.stage=="timing":
        smoke=v.json.loads((HERE/"smoke.json").read_text())
        assert smoke["status"]=="PASS" and smoke["inputs"]==fingerprints and smoke["gpu_uuid"]==opt.gpu
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(20261023)
    np.random.seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    net=v.dinov2_vits14(pretrained=False)
    net.load_state_dict(torch.load(v.W,map_location="cpu",weights_only=True),strict=True)
    net=net.eval().requires_grad_(False).cuda()
    sync()
    if opt.stage=="smoke":
        outs={}
        receipts={}
        for arm in ARMS:
            banks,_=build(net,refs,arm)
            outs[arm]=[predict(net,im,banks) for im in ids[:2]]
            receipts[arm]=[validate(OLD/"anchor"/"candle"/(v.key(im)+".npz"),im,p,arm,shot_index)
                           for im,p in zip(ids,outs[arm])]
            del banks
        # Direct old path using the archived baseline implementation, including its unused Lo decode.
        old,_=v.makebank(net,refs,448,"hi")
        native_checks=[]
        for i,im in enumerate(ids[:2]):
            value,_=v.query(net,im,old,448,"hi")
            a,b=outs["HiCrop"][i],outs["HiFusion"][i]
            np.testing.assert_array_equal(a[3],b[3])
            np.testing.assert_array_equal(a[4],b[4])
            error=float(abs(value-b[2]).max())
            assert error<=2e-5
            native_checks.append({"image":im,"archived_implementation_max_abs":error,"common_crop_array_equal":True})
        save(HERE/"smoke.json",{"status":"PASS","gpu_uuid":opt.gpu,"inputs":fingerprints,"checks":receipts,
                                "old_path_checks":native_checks,"pid":os.getpid()})
        print("SMOKE_PASS",flush=True)
        return
    before=snap()
    for arm in ARMS:
        banks,_=build(net,refs,arm)
        for im in ids[:2]:
            predict(net,im,banks)
        del banks
    order=np.random.default_rng(20261119).permutation(list(cohorts)).tolist()
    records=[]
    start=time.monotonic()
    for r in (1,2):
        for i,cls in enumerate(order):
            refs,ids=cohorts[cls]
            methods=ARMS if (i+r)%2 else ARMS[::-1]
            for j,arm in enumerate(methods):
                torch.cuda.reset_peak_memory_stats()
                begin=time.time()
                banks,bt=build(net,refs,arm)
                bank_bytes={k:int(x.numel()*x.element_size()) for k,x in zip(("whole","crop"),banks) if x is not None}
                assert set(bank_bytes)==({"crop"} if arm=="HiCrop" else {"whole","crop"})
                bank_tokens={k:b//(384*4) for k,b in bank_bytes.items()}
                peak_build=torch.cuda.max_memory_allocated()
                warmup=[predict(net,im,banks)[0] for im in ids[:2]]
                torch.cuda.reset_peak_memory_stats()
                q=[]
                checks=[]
                for qi,im in enumerate(ids):
                    ts=time.time()
                    p=predict(net,im,banks)
                    q.append({"image":im,"seconds":p[0],"score":p[1],"started_epoch":ts})
                    assert np.isfinite(p[2]).all() and np.isfinite(p[1])
                    if qi<2:
                        checks.append(validate(OLD/"anchor"/cls/(v.key(im)+".npz"),im,p,arm,shot_index))
                end=time.time()
                peak_query=torch.cuda.max_memory_allocated()
                records.append({"round":r,"class":cls,"arm":arm,"arm_position":j+1,"class_position":i+1,
                                "reference_ids":refs,"query_ids":ids,"started_epoch":begin,"ended_epoch":end,
                                "build_s":bt,"queries":q,"warmup_s":warmup,"bank_tokens":bank_tokens,"bank_bytes":bank_bytes,
                                "peak_build_allocated_bytes":peak_build,"peak_query_allocated_bytes":peak_query,"parity":checks})
                del banks
                save(HERE/"progress.json",{"round_class_arm_blocks":len(records),"last":records[-1],"pid":os.getpid()})
                print("TIMED",r,cls,j+1,arm,round(bt,3),round(1000*np.median([row["seconds"] for row in q]),2),flush=True)
    assert len(records)==48
    save(HERE/"timing_raw.json",{"status":"COMPLETE_SHARED_DEVICE","host":platform.node(),"gpu_uuid":opt.gpu,
         "gpu_name":torch.cuda.get_device_name(),"pid":os.getpid(),"gpu_before":before,"gpu_after":snap(),"inputs":fingerprints,
         "cpu_affinity":sorted(os.sched_getaffinity(0)),"software":{"python":platform.python_version(),"torch":torch.__version__,
         "cuda":torch.version.cuda,"numpy":np.__version__,"opencv":cv2.__version__,"scipy":scipy.__version__,"pillow":Image.__version__},
         "class_order":order,"n_rounds":2,"elapsed_seconds":time.monotonic()-start,"records":records})
    print("TIMING_COMPLETE",flush=True)


if __name__=="__main__":
    main()
