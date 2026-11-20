"""Bounded four-arm SPACE-RTC pilot. Prediction never reads pixel GT."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms as tr
from torchvision.transforms import functional as TF

from model import Space, structural_loss, acquisition_loss

ARMS = ["space", "same_aug", "aug_kd", "rtc"]
CONDITIONS = ["clean", "dim", "bright", "rot_p12", "rot_m12", "blur", "combined"]


def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024), b""): h.update(b)
    return h.hexdigest()


def write(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n"); tmp.replace(path)


def seed(value):
    random.seed(value); np.random.seed(value); torch.manual_seed(value); torch.cuda.manual_seed_all(value)


def common_module(asset):
    spec=importlib.util.spec_from_file_location("ead_common", Path(asset)/"common.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def rgb(path):
    with Image.open(path) as im: return np.array(im.convert("RGB").resize((256,256),Image.Resampling.BILINEAR))


def tensor(a, device):
    x=torch.from_numpy(np.asarray(a).copy()).permute(2,0,1).float().div(255)[None].to(device)
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std


def perturb(a, condition):
    x=a.copy()
    if condition in ["dim","bright","combined"]:
        gamma=.85 if condition=="bright" else 1.18
        x=np.rint(255*(x.astype(np.float32)/255)**gamma).clip(0,255).astype(np.uint8)
    if condition in ["blur","combined"]:
        x=cv2.GaussianBlur(x,(0,0),1.0,borderType=cv2.BORDER_REFLECT_101)
    if condition in ["rot_p12","rot_m12","combined"]:
        angle=-12 if condition=="rot_m12" else 12
        mat=cv2.getRotationMatrix2D((127.5,127.5),angle,1)
        x=cv2.warpAffine(x,mat,(256,256),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    return x


def augment(a, step):
    # Re-seeding per step decouples all common inputs/dropout from arm order.
    seed(700000+step)
    im=Image.fromarray(a)
    dx,dy=np.random.randint(-3,4,size=2)
    weak=cv2.warpAffine(a,np.array([[1,0,dx],[0,1,dy]],dtype=np.float32),
                       (256,256),borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    strong=tr.RandomHorizontalFlip()(im)
    strong=tr.RandomVerticalFlip()(strong)
    strong=tr.RandAugment(num_ops=4,magnitude=10)(strong)
    logical=tr.ColorJitter(brightness=.2,contrast=.2,saturation=.2)(im)
    # Additional views are photometric/blur only: no hidden feature alignment.
    mode=step % 3
    if mode < 2:
        gamma=1.10 if mode==0 else .90
        extra=np.rint(255*(a.astype(np.float32)/255)**gamma).clip(0,255).astype(np.uint8)
    else:
        extra=cv2.GaussianBlur(a,(0,0),.65,borderType=cv2.BORDER_REFLECT_101)
    return weak,np.array(strong),np.array(logical),extra


def prepare(args):
    root=Path(args.out);root.mkdir(parents=True,exist_ok=True)
    cohort=json.loads(Path(args.cohort).read_text())
    refs={c:cohort['references'][c]['0'] for c in ["capsules","cashew"]}
    norm={c:cohort['references'][c]['1']+cohort['references'][c]['2'] for c in refs}
    refset={p for v in refs.values() for p in v}
    normset={p for v in norm.values() for p in v}
    samples=cohort['samples'];cal={r['image'] for r in samples if r['role']=='cal'}
    query={r['image'] for r in samples if r['role']=='query'}
    assert len(refset)==8 and len(cal)==40 and len(query)==128
    assert not(refset&cal or refset&query or cal&query)
    assert len(normset)==16 and not normset&(refset|cal|query)
    for rel in sorted(refset|normset|cal|query):
        expected=cohort['identities'][rel]['sha256']
        assert sha(Path(args.data)/rel)==expected,rel
    # Only byte hashing masks for provenance; no GT pixel decode before seal.
    for r in samples:
        if r['mask']: assert sha(Path(args.data)/r['mask'])==r['mask_sha256']
    manifest={"exposure":cohort['exposure'],"references":refs,"map_norm":norm,"samples":samples,
              "cohort_sha256":sha(args.cohort),"identities":cohort['identities'],
              "teacher_sha256":sha(Path(args.assets)/'teacher_medium.pth'),
              "common_sha256":sha(Path(args.assets)/'common.py'),"gt_decodes":0}
    write(root/'manifest.json',manifest)
    print(json.dumps({"status":"PREPARED","manifest_sha256":sha(root/'manifest.json'),
                      "refs":8,"map_norm":16,"cal":40,"query":128}),flush=True)


def setup(args):
    root=Path(args.out)
    if (root/'contract.json').exists():
        contract=json.loads((root/'contract.json').read_text())
        for rel,h in contract['files'].items():assert sha(root/rel)==h,rel
        protocol=json.loads((root/'protocol.json').read_text())
        assert args.steps==protocol['steps_per_arm'] and args.warmup==protocol['warmup']
        assert args.device=='cuda:0'
        assert args.assets==contract['assets'] and args.data==contract['data']
        check_deadline(args)
    elif args.phase!='smoke':
        raise RuntimeError('formal execution requires a frozen contract')
    torch.cuda.set_device(args.device)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    seed(0)
    model=Space(common_module(args.assets),Path(args.assets)/'teacher_medium.pth').to(args.device)
    manifest=json.loads((Path(args.out)/'manifest.json').read_text())
    assert sha(Path(args.assets)/'teacher_medium.pth')==manifest['teacher_sha256']
    assert sha(Path(args.assets)/'common.py')==manifest['common_sha256']
    return model,manifest


def check_deadline(args):
    execution=Path(args.out)/'execution.json'
    if (Path(args.out)/'contract.json').exists():assert execution.exists(), 'supervisor required'
    if execution.exists():
        state=json.loads(execution.read_text())
        assert state['contract_sha256']==sha(Path(args.out)/'contract.json')
        assert time.time()<state['deadline_unix'], 'global 6h budget exceeded'


def optimizer(model):
    return torch.optim.Adam([{"params":model.student.parameters(),"weight_decay":1e-5},
                             {"params":list(model.ae.parameters())+list(model.fm.parameters()),
                              "weight_decay":1e-6}],lr=1e-4)


def checkpoint(path, model, opt, criterion, step, meta):
    tmp=path.with_suffix('.tmp')
    torch.save({"model":model.state_dict(),"optimizer":opt.state_dict(),
                "criterion":criterion,"step":step,"meta":meta},tmp)
    tmp.replace(path)


def load_checkpoint(path, model, opt=None):
    state=torch.load(path,map_location=next(model.parameters()).device,weights_only=True)
    model.load_state_dict(state['model'])
    if opt is not None:opt.load_state_dict(state['optimizer'])
    return state


def train_segment(args, model, opt, images, targets, criterion, start, end, arm, directory):
    directory.mkdir(parents=True,exist_ok=False)
    model.student.train();model.ae.train();model.fm.train()
    model.teacher.eval();model.student_ema.eval()
    start_time=time.monotonic(); total={"teacher":0,"student":0,"student_ema":0,"ae":0,"fm":0}
    torch.cuda.reset_peak_memory_stats()
    with (directory/'train.jsonl').open('w') as log:
        for step in range(start,end):
            # Independent index stream; augmentation randomness never changes source order.
            idx=int(np.random.default_rng(123000+step).integers(len(images)))
            a=images[idx];w,s,l,v=augment(a,step)
            x=tensor(a,args.device); xl=tensor(l,args.device)
            t=targets[idx];so=model.student(x);total['student']+=1
            active=step>=args.warmup
            sw=ss=None
            if active:
                sw=model.student(tensor(w,args.device));ss=model.student(tensor(s,args.device));total['student']+=2
            loss,stats,fo=structural_loss(t,so,sw,ss,criterion,active)
            if active and arm!='space':
                xv=tensor(v,args.device);tv=model.t(xv);sv=model.student(xv)
                extra,gate=acquisition_loss(arm,t,so,tv,sv,criterion)
                loss=loss+extra;stats.update(extra=extra.detach(),extra_gate=gate)
                total['teacher']+=1;total['student']+=1
            logical=model.logical_loss(xl);loss=loss+logical
            total['teacher']+=1;total['student_ema']+=1;total['ae']+=1;total['fm']+=1
            if not torch.isfinite(loss):raise RuntimeError(f'nonfinite loss at {step}')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();model.update_student_ema()
            criterion=fo if criterion is None else .999*criterion+.001*fo
            # Constant LR is a declared SPACE unspecified choice, identical for all arms.
            if step % 100==0 or step==end-1:
                check_deadline(args)
                record={"step":step+1,"loss":float(loss.detach()),"logical":float(logical.detach()),
                        **{k:float(v) for k,v in stats.items()},"elapsed_s":time.monotonic()-start_time}
                log.write(json.dumps(record)+'\n');log.flush();print(json.dumps({"arm":arm,**record}),flush=True)
                if torch.cuda.max_memory_allocated()>24*1024**3:raise RuntimeError('24 GiB budget exceeded')
            if time.monotonic()-args.run_start>args.max_seconds:raise RuntimeError('wall budget exceeded')
    torch.cuda.synchronize()
    meta={"arm":arm,"class_name":args.class_name,"start":start,"end":end,
          "seconds":time.monotonic()-start_time,"forwards":total,
          "peak_allocated_bytes":torch.cuda.max_memory_allocated(),"seed":0}
    checkpoint(directory/'final.pt',model,opt,criterion,end,meta)
    # Reloaded model parity uses fit normal only, never test/validation.
    model.eval()
    with torch.no_grad():before=model.maps(tensor(images[0],args.device))
    state=load_checkpoint(directory/'final.pt',model)
    with torch.no_grad():after=model.maps(tensor(images[0],args.device))
    assert torch.equal(before,after)
    meta.update(checkpoint_sha256=sha(directory/'final.pt'),reload_exact=True)
    write(directory/'receipt.json',meta)
    return criterion


def train(args):
    model,manifest=setup(args)
    images=[rgb(Path(args.data)/p) for p in manifest['references'][args.class_name]]
    with torch.no_grad():
        teacher_raw=torch.cat([model.teacher(tensor(a,args.device)) for a in images])
        model.teacher_mean.copy_(teacher_raw.mean((0,2,3),keepdim=True))
        model.teacher_std.copy_(teacher_raw.std((0,2,3),unbiased=False,keepdim=True))
        assert model.teacher_std.min()>1e-8
        targets=list(((teacher_raw-model.teacher_mean)/model.teacher_std).split(1))
    opt=optimizer(model);root=Path(args.out)/args.class_name
    if args.phase=='smoke':
        # Exercise both warmup and every post-warmup loss without retaining candidate weights.
        for arm in ARMS:
            seed(0)
            train_segment(args,model,opt,images,targets,targets[0].square(),args.warmup,args.warmup+8,arm,root/('smoke_'+arm))
        return
    warm=root/'warmup'
    if args.phase in ['warmup','all']:
        train_segment(args,model,opt,images,targets,None,0,args.warmup,'space',warm)
    if args.phase=='warmup':return
    for arm in (ARMS if args.arm=='all' else [args.arm]):
        state=load_checkpoint(warm/'final.pt',model,opt)
        assert state['step']==args.warmup
        train_segment(args,model,opt,images,targets,state['criterion'],args.warmup,args.steps,arm,root/arm)


def upsample(maps):
    # EfficientAD's explicit border handling, held fixed across every arm.
    return F.interpolate(F.pad(maps,(4,4,4,4)),(256,256),mode='bilinear',align_corners=False)


def predict(args):
    model,manifest=setup(args);root=Path(args.out);records=[];files={}
    for cls in ['capsules','cashew']:
        rows=[r for r in manifest['samples'] if r['class_name']==cls]
        inputs={r['image']:rgb(Path(args.data)/r['image']) for r in rows}
        for arm in ARMS:
            folder=root/cls/arm;state=load_checkpoint(folder/'final.pt',model);model.eval()
            checkpoint_hash=sha(folder/'final.pt')
            assert state['step']==args.steps
            out=folder/'predictions';out.mkdir(exist_ok=False)
            cal=[r for r in rows if r['role']=='cal']
            with torch.no_grad():
                cal_maps=torch.cat([model.maps(tensor(inputs[r['image']],args.device)) for r in cal])
                norm_maps=torch.cat([model.maps(tensor(rgb(Path(args.data)/rel),args.device)) for rel in manifest['map_norm'][cls]])
                quantiles=torch.stack([torch.quantile(norm_maps[:,j],norm_maps.new_tensor([.90,.995])) for j in range(2)])
                assert torch.all(quantiles[:,1]>quantiles[:,0]+1e-9)
                def normalize(m):
                    return .1*(m-quantiles[:,0][None,:,None,None])/(quantiles[:,1]-quantiles[:,0])[None,:,None,None]
                cal_scores=upsample(normalize(cal_maps)).mean(1).flatten(1).max(1).values.cpu().numpy()
                threshold=float(np.quantile(cal_scores,.95,method='linear'))
                st_threshold=float(np.quantile(upsample(normalize(cal_maps))[:,0].flatten(1).max(1).values.cpu().numpy(),.95))
                calibration={"quantiles":quantiles.tolist(),"threshold":threshold,"structural_threshold":st_threshold,
                             "cal_scores":dict(zip([r['id'] for r in cal],cal_scores.tolist())),"gt_decodes":0}
                write(out/'calibration.json',calibration)
                np.savez_compressed(out/'calibration_inputs.npz',cal_raw=cal_maps.cpu().numpy(),
                                    norm_raw=norm_maps.cpu().numpy(),cal_ids=np.array([r['id'] for r in cal]),
                                    norm_ids=np.array(manifest['map_norm'][cls]))
                started=time.monotonic()
                for row in rows:
                    check_deadline(args)
                    if row['role']!='query':continue
                    for condition in CONDITIONS:
                        a=perturb(inputs[row['image']],condition)
                        raw,t,s=model.details(tensor(a,args.device));maps=upsample(normalize(raw))[0].cpu().numpy()
                        drift={}
                        if condition=='clean':
                            t0=t;s0=s
                            drift={'clean_residual_mse':float((t0-s0).square().mean())}
                        elif condition in ['dim','bright','blur']:
                            dt=t-t0;ds=s-s0;dr=(t-s)-(t0-s0)
                            drift={'teacher_delta_mse':float(dt.square().mean()),
                                   'student_delta_mse':float(ds.square().mean()),
                                   'residual_delta_mse':float(dr.square().mean()),
                                   'delta_dot':float((dt*ds).mean())}
                        total=maps.mean(0); score=float(total.max());st_score=float(maps[0].max())
                        key=hashlib.sha256((row['id']+'|'+condition).encode()).hexdigest()[:20]
                        dest=out/(key+'.npz')
                        np.savez_compressed(dest,raw=raw.cpu().numpy()[0],maps=maps)
                        rel=str(dest.relative_to(root));files[rel]=sha(dest)
                        records.append({"class_name":cls,"arm":arm,"id":row['id'],"label":row['label'],
                                        "condition":condition,"score":score,"threshold":threshold,"alert":score>threshold,
                                        "structural_score":st_score,"structural_alert":st_score>st_threshold,
                                        "map_file":rel,"checkpoint_sha256":checkpoint_hash,**drift})
                torch.cuda.synchronize()
                write(out/'cost.json',{"seconds":time.monotonic()-started,"images":64*7,
                                      "includes_io":True,"gpu":torch.cuda.get_device_name()})
                files[str((out/'calibration.json').relative_to(root))]=sha(out/'calibration.json')
                files[str((out/'calibration_inputs.npz').relative_to(root))]=sha(out/'calibration_inputs.npz')
    write(root/'predictions.json',records)
    files['predictions.json']=sha(root/'predictions.json')
    write(root/'prediction_seal.json',{"status":"SEALED_PRE_GT","gt_decodes":0,"files":files,
                                      "contract_sha256":sha(root/'contract.json'),
                                      "manifest_sha256":sha(root/'manifest.json')})
    print(json.dumps({"status":"SEALED_PRE_GT","predictions":len(records)}),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','train','predict'])
    p.add_argument('--out',required=True);p.add_argument('--data',required=True);p.add_argument('--assets',required=True)
    p.add_argument('--cohort');p.add_argument('--class-name',choices=['capsules','cashew'],default='capsules')
    p.add_argument('--phase',choices=['smoke','warmup','arms','all'],default='all')
    p.add_argument('--arm',choices=ARMS+['all'],default='all');p.add_argument('--device',default='cuda:0')
    p.add_argument('--steps',type=int,default=10000);p.add_argument('--warmup',type=int,default=5000)
    p.add_argument('--max-seconds',type=int,default=21600)
    args=p.parse_args();args.run_start=time.monotonic()
    {'prepare':prepare,'train':train,'predict':predict}[args.command](args)


if __name__=='__main__':main()
