"""Run frozen four-crop HiFusion and equal-weight foreground scoring on stressed RGB."""
import hashlib
import json
import sys
from pathlib import Path

runs = Path.home() / 'runs'
base = runs/'visa12_shot_comparison_20261116'
source = base/'source'
region = runs/'hifusion_region_match_20261117'
loo = runs/'hifusion_reference_loo_20261117'
fg = runs/'hifusion_rgb_foreground_20261117'
response = runs/'hifusion_foreground_response_20261118'
for directory in [region, loo, fg, response, source, source/'assets/third_party/dinov2']:
    sys.path.insert(0,str(directory))
import os
selected_device = os.environ["CUDA_VISIBLE_DEVICES"]
import hifusion_region_produce as reg
import hifusion_loo_produce as native
import hifusion_rgb_foreground as rgbmask
import hifusion_foreground_response as peaks
import hifusion_region_evaluate as render
os.environ["CUDA_VISIBLE_DEVICES"] = selected_device
import pilot_core as core
import geometry
import numpy as np
import cv2
import torch
from PIL import Image
from skimage.segmentation import slic
from dinov2.hub.backbones import dinov2_vits14

def read(path):
    return json.loads(path.read_text())

def scale(a):
    lo, med, hi = np.nanquantile(np.array(a[:50],float),[.25,.5,.75])
    assert hi > lo
    return med,hi-lo

def standard(value, pair):
    return (value-pair[0])/pair[1]

def rotate(images):
    views=[]
    for angle in range(0,360,45):
        affine=cv2.getRotationMatrix2D((224,224),angle,1.)
        views.extend(x if angle==0 else cv2.warpAffine(x,affine,(448,448),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_DEFAULT) for x in images)
    return views

def padded(a,offsets,dtype):
    result=np.zeros((50,max(np.diff(offsets[:51])),*a.shape[1:]),dtype=dtype)
    for j in range(50):
        part=a[offsets[j]:offsets[j+1]]
        result[j,:len(part)]=part
    return result

classes=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
conditions=['dim_070','bright_130','shift_12_m8']
seeds=[17,29,43]
core.ROOT=source
torch.set_num_threads(4)
cv2.setNumThreads(1)
torch.manual_seed(20261023)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.use_deterministic_algorithms(True)
model=dinov2_vits14(pretrained=False)
model.load_state_dict(torch.load(source/'assets/weights/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True))
model.eval().requires_grad_(False).cuda()
features={(r['class_name'],r['seed']):r for r in read(response/'features/features.json')}
models=read(fg/'production/models.json')
slic_args=read(region/'protocol.json')['slic']
for cls in classes:
    output=Path(cls+'.json')
    if output.exists():
        continue
    meta=read(loo/'native'/(cls+'.json'))
    refs=meta['reference_images']
    images=meta['images']
    banks=[[],[]]
    for name in refs:
        w,hi,_,_=geometry.load_views(source,name)
        for side,views in enumerate(([w],hi)):
            vec=core.encode(model,rotate(views)).reshape(-1,384)
            assert hashlib.sha256(vec.tobytes()).hexdigest()==meta['bank_feature_hashes'][name][side]
            banks[side].append(torch.from_numpy(vec).cuda())
    banks=[torch.stack(b) for b in banks]
    with np.load(region/'production/regions'/(cls+'.npz')) as z:
        offsets=z['offsets']
        donors=[torch.from_numpy(padded(z[key],offsets,dtype)).cuda() for key,dtype in [('descriptors','float32'),('areas','float32')]]
        # pad areas with one, exactly as the original matcher
        for i in range(50):
            donors[1][i,offsets[i+1]-offsets[i]:]=1.
        donors.append(torch.from_numpy(padded(z['keep_fraction']>=.5,offsets,bool)).cuda())
        full=z['region_max']
    with np.load(response/'features/regions'/(cls+'.npz')) as z:
        masked=z['masked_peak']
    settings=[]
    for si,seed in enumerate(seeds):
        f=features[cls,seed]
        assert f['images']==images and f['groups'][100:]==['test']*(len(images)-100)
        hscale=scale(f['old_HF_scores'])
        br=f['arms']['QueryOnly']
        qscale=scale(br['q'])
        h=standard(np.array(f['old_HF_scores']),hscale)
        q=standard(np.array(br['q'],float),qscale)
        candidate=(h+np.where(np.isfinite(q)&np.array(br['valid']),q,h))/2
        settings.append(dict(slots=[refs.index(r) for r in meta['references'][str(seed)]],
            params=read(loo/'results'/f'{cls}_s{seed}_scores.json')['parameters']['Baseline'],
            hscale=hscale,qscale=qscale,region=br['parameters'],full=padded(full[si],offsets,float),
            masked=padded(masked[si],offsets,float),clean=candidate,ct=np.sort(candidate[50:100])[48],
            bt=f['old_HF_threshold'],clean_h=f['old_HF_scores']))
    rows=[]
    max_error=0.
    for j,image in enumerate(images[100:],100):
        for cond in (['clean'] if j in (100,len(images)-1) else [])+conditions:
            w,hi,_,wh=geometry.load_views(source,image,cond)
            with torch.inference_mode():
                x=torch.from_numpy(w.transpose(2,0,1).copy()).cuda().float()[None]/255
                x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
                raw=model.get_intermediate_layers(x)[0]
                whole=torch.nn.functional.normalize(raw,dim=-1)[0].cpu().numpy()
                keep=geometry.foreground_mask(raw[0].cpu().numpy(),source/'assets/third_party/AnomalyDINO/src/backbones.py')
            distances=np.concatenate([native.grouped_distance(whole,banks[0]),native.grouped_distance(core.encode(model,hi),banks[1])],axis=1)
            labels=slic(w,**slic_args).astype('int16')
            desc,areas,coverage=reg.pool_regions(labels,whole,keep)
            eligible=coverage>=.5
            semantic,area,_=reg.match_regions(desc,areas,eligible,*donors)
            tiny=np.asarray(Image.fromarray(w).resize((112,112),Image.Resampling.BILINEAR),float)/255
            mask=rgbmask.distances(tiny,models[cls]['prototypes'])['ShadowRGB']>models[cls]['thresholds']['ShadowRGB']
            mask=mask.repeat(4,0).repeat(4,1)
            for seed,s in zip(seeds,settings):
                m=render.render_hf(distances[s['slots']].min(axis=0),keep,wh,s['params']['scales'])
                ro=s['params']['readout']
                hf=max(reg.z(core.top(m),ro['top']),reg.z(float(m.max()),ro['max']))
                _,mx,count=peaks.region_peaks(m,mask,labels,len(areas))
                p=s['region']
                joint=[]
                for key,match in [('semantic',semantic),('area',area)]:
                    v,_=peaks.conditional(mx,s['full'],s['masked'],match,p['pooled']['iqr'],eligible&(count>0))
                    joint.append(reg.z(v,p[key]))
                v=np.minimum(*joint)
                hn=standard(hf,s['hscale'])
                qn=standard(np.nanmax(v),s['qscale']) if np.isfinite(v).any() else hn
                score=float((hn+qn)/2)
                if cond=='clean':
                    error=max(abs(hf-s['clean_h'][j]),abs(score-s['clean'][j]))
                    assert error<2e-4,(cls,image,seed,error,hf,score,s['clean'][j])
                    max_error=max(max_error,float(error))
                else:
                    rows.append([image,seed,cond,float(hf),score])
        if (j-99)%50==0:
            print(cls,j-99,flush=True)
    output.with_suffix('.tmp').write_text(json.dumps(dict(rows=rows,clean_max_error=max_error,
        thresholds={seed:[s['bt'],s['ct']] for seed,s in zip(seeds,settings)})))
    output.with_suffix('.tmp').replace(output)
    print('complete',cls,len(rows),max_error,flush=True)
