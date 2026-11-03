"""Frozen CPU peer baseline. Usage: script PROTOCOL VISA_TAR NEW_OUT_DIR."""
import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

protocol_path, archive, out = map(Path, sys.argv[1:])
p = json.loads(protocol_path.read_text())
out.mkdir(parents=True, exist_ok=False)
started = time.monotonic()
samples = {s['image']:s for s in p['samples']}
features, boxes, shapes, failures, hashes = {}, {}, {}, {}, {}

def check_time():
    assert time.monotonic()-started < 300, 'CPU wall-clock budget exceeded'

with tarfile.open(archive) as tf:
    for member in tf:
        key = member.name.removeprefix('./')
        if key not in samples:
            continue
        check_time()
        blob = tf.extractfile(member).read()
        hashes[key] = hashlib.sha256(blob).hexdigest()
        assert hashes[key] == samples[key]['image_audit']['sha256'], key
        im = Image.open(io.BytesIO(blob)).convert('RGB')
        w,h = im.size
        im = im.resize((round(w*448/min(w,h)),round(h*448/min(w,h))),Image.Resampling.BICUBIC)
        gray = np.asarray(im.convert('L'))
        shapes[key] = gray.shape
        lab,n = ndi.label(gray>100)
        sizes = np.bincount(lab.ravel())
        ids = [i for i in range(1,n+1) if sizes[i]>=.01*gray.size]
        if len(ids)!=4:
            failures[key] = len(ids)
            continue
        items=[]
        for idx in ids:
            yy,xx=np.where(lab==idx)
            box=(int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1)
            crop=np.asarray(im.crop(box).resize((32,32),Image.Resampling.BICUBIC),dtype=float)/255
            items.append(((float(yy.mean()),float(xx.mean())),crop,box))
        items.sort(key=lambda x:x[0][0])
        items=sorted(items[:2],key=lambda x:x[0][1])+sorted(items[2:],key=lambda x:x[0][1])
        features[key]=np.stack([v for _,v,_ in items])
        boxes[key]=[b for _,_,b in items]
assert len(hashes)==304
(out/'input_qualification.json').write_text(json.dumps(dict(failures=failures,hashes=hashes,boxes=boxes),indent=2))
assert all(k in features for k in p['references']), 'Reference segmentation qualification failed'
ref=np.concatenate([features[k] for k in p['references']])
arms=list(p['arms'])
maps, scores, quantiles={}, {}, {}
for key in p['calibration']+p['test']:
    check_time()
    if key in failures:
        continue
    f=features[key]
    cropmaps={a:[] for a in arms}
    for a in range(4):
        peers=f[np.arange(4)!=a]
        selfdiff=np.mean((f[a]-peers)**2,axis=-1)
        extdiff=np.mean((f[a]-ref)**2,axis=-1)
        sm=selfdiff.mean(axis=0)
        en=extdiff[np.argmin(extdiff.mean(axis=(1,2)))]
        values={'self_mean':sm,'self_nearest':selfdiff[np.argmin(selfdiff.mean(axis=(1,2)))], 'external_mean':extdiff.mean(axis=0),'external_nearest':en,'fusion':.5*sm+.5*en}
        for arm in arms:
            cropmaps[arm].append(values[arm])
    maps[key]={}
    scores[key]={}
    quantiles[key]={}
    for arm in arms:
        amap=np.zeros(shapes[key],dtype=np.float32)
        for box,cm in zip(boxes[key],cropmaps[arm]):
            x0,y0,x1,y1=box
            resized=np.asarray(Image.fromarray(cm.astype(np.float32)).resize((x1-x0,y1-y0),Image.Resampling.BILINEAR))
            amap[y0:y1,x0:x1]=np.maximum(amap[y0:y1,x0:x1],resized)
        maps[key][arm]=amap
        scores[key][arm]=float(amap.max())
        quantiles[key][arm]=float(np.quantile(amap,.999))
thresholds={arm:dict(image=max(scores[k][arm] for k in p['calibration'] if k in scores),pixel=max(quantiles[k][arm] for k in p['calibration'] if k in quantiles)) for arm in arms}
keyorder=sorted(maps)
mapfile=out/'maps.npz'
np.savez_compressed(mapfile,keys=np.array(keyorder),arms=np.array(arms),**{f'm{i}_{j}':maps[k][a] for i,k in enumerate(keyorder) for j,a in enumerate(arms)})
snapshot=dict(scores=scores,quantiles=quantiles,thresholds=thresholds,failures=failures)
(out/'scores_before_gt.json').write_text(json.dumps(snapshot,indent=2))
# Only now access anomaly masks; neither scores nor thresholds depend on GT.
mask_to_image={samples[k]['mask']:k for k in p['test'] if samples[k]['label']==1}
gt={};mask_hashes={}
with tarfile.open(archive) as tf:
    for member in tf:
        mk=member.name.removeprefix('./')
        if mk not in mask_to_image:
            continue
        check_time()
        key=mask_to_image[mk]
        blob=tf.extractfile(member).read()
        mask_hashes[mk]=hashlib.sha256(blob).hexdigest()
        assert mask_hashes[mk]==samples[key]['mask_audit']['sha256']
        h,w=shapes[key]
        gt[key]=np.asarray(Image.open(io.BytesIO(blob)).convert('L').resize((w,h),Image.Resampling.NEAREST))>0
assert len(gt)==100
rows=[]
for key in p['test']:
    label=samples[key]['label']
    values={}
    for arm in arms:
        if key in failures:
            values[arm]=dict(score=None,alert=True,gt_hit=False)
        else:
            values[arm]=dict(score=scores[key][arm],alert=scores[key][arm]>thresholds[arm]['image'],gt_hit=bool(np.any((maps[key][arm]>thresholds[arm]['pixel']) & gt[key])) if label else False)
    rows.append(dict(image=key,label=label,segmentation_valid=key not in failures,arms=values))
metrics={a:dict(tp=sum(r['label']==1 and r['arms'][a]['alert'] for r in rows),fp=sum(r['label']==0 and r['arms'][a]['alert'] for r in rows),gt_hit=sum(r['label']==1 and r['arms'][a]['gt_hit'] for r in rows)) for a in arms}
groups={'calibration':p['calibration'],'test_normal':[k for k in p['test'] if samples[k]['label']==0],'test_anomaly':[k for k in p['test'] if samples[k]['label']==1]}
qualified={g:sum(k in features for k in ks) for g,ks in groups.items()}
qualification_pass=all(qualified[g]>=.95*len(ks) for g,ks in groups.items())
baseline=metrics['external_nearest']
gates={a:qualification_pass and metrics[a]['tp']-baseline['tp']>=10 and metrics[a]['fp']-baseline['fp']<=2 and metrics[a]['gt_hit']-baseline['gt_hit']>=10 for a in ['self_mean','fusion']}
result=dict(status='COMPLETE_DEVELOPMENT_SCREEN',qualification_counts=qualified,qualification_pass=qualification_pass,metrics=metrics,thresholds=thresholds,gates=gates,gate_pass=any(gates.values()),rows=rows,failures=failures,elapsed_seconds=time.monotonic()-started,mask_hashes=mask_hashes,protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),maps_sha256=hashlib.sha256(mapfile.read_bytes()).hexdigest(),scores_before_gt_sha256=hashlib.sha256((out/'scores_before_gt.json').read_bytes()).hexdigest())
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:result[k] for k in ['qualification_counts','metrics','gates','gate_pass','elapsed_seconds']})
