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
kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
for item in p['images']:
    assert time.monotonic()-start<120
    name=item['image'];path=project/'data/visa12/raw'/name
    assert sha(path)==manifest[name]['image_audit']['sha256']
    rgb=np.asarray(Image.open(path).convert('RGB').resize((448,448),Image.Resampling.BILINEAR))
    cue=np.clip(rgb[:,:,0].astype(np.int16)-rgb[:,:,2].astype(np.int16),0,255).astype('uint8')
    threshold,fg=cv2.threshold(cue,0,1,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    closed=cv2.morphologyEx(fg,cv2.MORPH_CLOSE,kernel)
    added=((closed>0)&(fg==0)).astype('uint8')
    count,labels,stats,_=cv2.connectedComponentsWithStats(added,8)
    areas=stats[1:,cv2.CC_STAT_AREA]
    score=int(areas.max()) if len(areas) else 0
    # Full foreground boundary, including holes. No GT drives extraction.
    edge=cv2.morphologyEx(fg,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    distance=cv2.distanceTransform((edge==0).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    row=dict(image=name,category=item['category'],label=item['label'],otsu_threshold=float(threshold),foreground_pixels=int(fg.sum()),closing_added_pixels=int(added.sum()),largest_added_component=score)
    if item['label']:
        mf=project/'data/visa12/raw'/item['mask'];assert sha(mf)==manifest[name]['mask_audit']['sha256']
        gt=np.asarray(Image.open(mf).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
        row.update(gt_pixels=int(gt.sum()),gt_within3px_boundary_fraction=float(np.mean(distance[gt]<=3)),gt_boundary_distance_median=float(np.median(distance[gt])),closing_gt_hit_pixels=int(np.sum(gt&(added>0))))
    rows.append(row)
summary={}
for category in ['macaroni1','macaroni2']:
    normals=[r for r in rows if r['category']==category and not r['label']]
    defects=[r for r in rows if r['category']==category and r['label']]
    for r in defects:r['normal_at_or_above_cost']=sum(n['largest_added_component']>=r['largest_added_component'] for n in normals)/len(normals)
    summary[category]=dict(normals=len(normals),defects=len(defects),boundary_coverage_ge80pct=sum(r['gt_within3px_boundary_fraction']>=.8 for r in defects),closing_gt_hit_cases=sum(r['closing_gt_hit_pixels']>0 for r in defects),mean_normal_cost=float(np.mean([r['normal_at_or_above_cost'] for r in defects])),defects_cost_le10pct=sum(r['normal_at_or_above_cost']<=.1 for r in defects))
result=dict(status='FIXED_CONTOUR_SCREEN_COMPLETE_NOT_METHOD_GO',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),summary=summary,rows=rows,elapsed_seconds=time.monotonic()-start,scope=p['scope'])
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
