"""Fixed foreground and classical closing screen. PROTOCOL MANIFEST PROJECT OUT."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,sys,time
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
pp,mp,project,out=map(Path,sys.argv[1:]);p=json.loads(pp.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(mp)==p['manifest_sha256']
manifest={r['image']:r for r in json.loads(mp.read_text())['samples']}
cv2.setNumThreads(4);rows=[];start=time.monotonic()
for item in p['images']:
    assert time.monotonic()-start<120
    name=item['image'];path=project/'data/visa12/raw'/name
    assert sha(path)==manifest[name]['image_audit']['sha256']
    rgb=np.asarray(Image.open(path).convert('RGB').resize((448,448),Image.Resampling.BILINEAR))
    cue=np.clip(rgb[:,:,0].astype(np.int16)-rgb[:,:,2].astype(np.int16),0,255).astype('uint8')
    _,fg=cv2.threshold(cue,0,1,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    support=cv2.erode(fg,np.ones((7,7),np.uint8))>0
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    dx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3,scale=1/8)
    dy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3,scale=1/8)
    blur=lambda a:cv2.GaussianBlur(a,(0,0),2,borderType=cv2.BORDER_REFLECT_101)
    xx,yy,xy=blur(dx*dx),blur(dy*dy),blur(dx*dy)
    small=np.maximum((xx+yy-np.sqrt((xx-yy)**2+4*xy**2))/2,0)
    maps={'gradient':np.sqrt(dx*dx+dy*dy),'tensor':np.sqrt(small)}
    row=dict(image=name,category=item['category'],label=item['label'],support_pixels=int(support.sum()),scores={k:float(a[support].max()) if support.any() else 0.0 for k,a in maps.items()})
    if item['label']:
        mf=project/'data/visa12/raw'/item['mask'];assert sha(mf)==manifest[name]['mask_audit']['sha256']
        gt=np.asarray(Image.open(mf).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
        row['gt_support_fraction']=float(support[gt].mean())
        row['gt_peaks']={k:float(a[gt&support].max()) if (gt&support).any() else 0.0 for k,a in maps.items()}
    rows.append(row)
summary={}
for arm in ['gradient','tensor']:
    summary[arm]={}
    for category in ['macaroni1','macaroni2']:
        ns=[r for r in rows if r['category']==category and not r['label']]
        aa=[r for r in rows if r['category']==category and r['label']]
        for r in aa:
            r.setdefault('normal_cost',{})[arm]=sum(n['scores'][arm]>=r['scores'][arm] for n in ns)/len(ns)
        summary[arm][category]={'defects':len(aa),'normals':len(ns),'cost_le10pct':sum(r['normal_cost'][arm]<=.1 for r in aa),'mean_cost':float(np.mean([r['normal_cost'][arm] for r in aa]))}
    summary[arm]['gate_pass']=sum(summary[arm][c]['cost_le10pct'] for c in ['macaroni1','macaroni2'])>21
result=dict(status='CLASSICAL_INTERNAL_EDGE_DIAGNOSTIC_NOT_METHOD_GO',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),summary=summary,rows=rows,elapsed_seconds=time.monotonic()-start,scope=p['scope'])
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
