"""Paired real normal-only calibration smoke and timing on a shared TAI GPU."""
import argparse
import copy
import json
from pathlib import Path
import time

import cv2
from easydict import EasyDict
import numpy as np
import torch
import yaml
from hiad.detectors import HRPatchCore
from hiad.trainer import HRTrainer
from hiad_crop_detail import crop_sample
from hiad_fast_inference import fast_infer


def main():
    p = argparse.ArgumentParser()
    for key in ('gpu','shot','n'):
        p.add_argument('--'+key, required=True, type=int)
    p.add_argument('--cls', required=True)
    p.add_argument('--arm', required=True, choices=['low','original'])
    p.add_argument('--name', required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parent.parent
    out = root/'speed_checks'/a.name
    out.mkdir(parents=True, exist_ok=False)
    conf = yaml.safe_load((root/'source/cv-hiad-20261117/configs/patchcore.yaml').read_text())
    cfg = EasyDict(patch=copy.deepcopy(conf), thumbnail=copy.deepcopy(conf))
    cfg.patch.patch_size = cfg.thumbnail.thumbnail_size = 512
    folder = root/'outputs'/f'{a.cls}_s0_k{a.shot}'
    trainer = HRTrainer(HRPatchCore,cfg,1,str(folder/'checkpoints'),str(out),seed=0,fusion_weights=[.5,.5])
    spec = json.loads((root/'course_runtime/course_manifest.json').read_text())
    ids = spec['classes'][a.cls]['seeds']['0'][str(a.shot)]['calibration'][:a.n]
    def samples():
        return [crop_sample(str(root/'data'/im),a.arm,clsname=a.cls) for im in ids]
    def measure(fn):
        torch.cuda.synchronize(a.gpu)
        start = time.monotonic()
        scores, masks = fn()
        torch.cuda.synchronize(a.gpu)
        elapsed = time.monotonic()-start
        maps = np.asarray([cv2.resize(m.astype(np.float32),(448,448),interpolation=cv2.INTER_LINEAR) for m in masks])
        return np.array(scores,np.float32),maps,elapsed
    slow = lambda: trainer.inference(samples(),[a.gpu],return_results_only=True)
    quick = lambda: fast_infer(trainer,samples(),a.gpu)
    s,m,t = measure(slow)
    checks = []
    for state in ('cold','warm'):
        a_s,a_m,t2 = measure(quick)
        checks.append(dict(state=state,seconds=t2,speedup=t/t2,
                           max_abs_score=float(np.max(np.abs(s-a_s))),max_abs_map=float(np.max(np.abs(m-a_m))),
                           exact_scores=bool(np.array_equal(s,a_s)),exact_maps=bool(np.array_equal(m,a_m))))
    result = dict(args=vars(a),ids=ids,original_seconds=t,checks=checks)
    print(json.dumps(result),flush=True)
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    assert all(c['max_abs_score']<=1e-5 and c['max_abs_map']<=1e-5 for c in checks)

if __name__=='__main__':
    main()
