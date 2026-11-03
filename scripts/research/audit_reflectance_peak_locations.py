"""Frozen full-cohort early/late fusion diagnosis from saved reflection arrays.
Usage: PROTOCOL BASE_SCRIPT BASE_PROTOCOL MANIFEST PROJECT R_NPZ OLD_RESULT OUT
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,runpy
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
pp,bs,bp,manifest,project,rnpz,oldpath,out=map(Path,sys.argv[1:])
out.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=json.loads(pp.read_text());old=json.loads(oldpath.read_text())
assert sha(rnpz)==p['reflection_sha256'] and sha(oldpath)==p['old_result_sha256']
assert sha(bs)==p['base_script_sha256']
sys.argv=[str(bs),str(bp),str(manifest),str(project),str(out/'base_replay.json')]
b=runpy.run_path(str(bs));R=np.load(rnpz);maps={}
for name,rgbmap in b['maps'].items():
    pred=b['predictions'][name]
    aligned=cv2.warpAffine(R[pred['extra']['reference']],b['warp'](pred)[:2].astype(np.float32),(448,448),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
    m=gaussian_filter(np.abs(R[name]-aligned).mean(2),sigma=4)
    maps[name]=(rgbmap,m,rgbmap*m,(rgbmap+m)/2)
def measure(name,roi):
    m=maps[name];values=[float(a[roi].max()) for a in m]
    xy=[]
    for a in m[:2]:
        y,x=np.unravel_index(np.argmax(np.where(roi,a,-np.inf)),a.shape);xy.append([int(x),int(y)])
    return dict(image=name,peaks=dict(zip(['rgb','reflectance','product','mean'],values)),late_product=values[0]*values[1],late_mean=(values[0]+values[1])/2,peak_xy=xy,peak_distance=float(np.linalg.norm(np.subtract(xy[0],xy[1]))),product_colocation_ratio=values[2]/(values[0]*values[1]) if values[0]*values[1]>0 else None)
rows=[];errors=[];oldrows={r['image']:r for r in old['rows']};rois={}
for name in b['p']['images']:
    pred=b['predictions'][name];gt=np.asarray(Image.open(project/'data/visa12/raw'/pred['mask']).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
    a=measure(name,gt);normals=[];rois[name]=gt
    for n in b['normals']:
        if n['extra']['reference']!=pred['extra']['reference']:continue
        t=np.linalg.inv(b['warp'](n))@b['warp'](pred)
        roi=cv2.warpAffine(gt.astype(np.uint8),t[:2],(448,448),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>0
        normals.append(measure(n['image'],roi))
        if name.endswith('/055.JPG'):rois[n['image']]=roi
    costs={arm:sum(n['peaks'][arm]>=a['peaks'][arm] for n in normals)/len(normals) for arm in a['peaks']}
    for arm in a['peaks']:
        errors.extend([abs(a['peaks'][arm]-oldrows[name]['peaks'][arm]),abs(costs[arm]-oldrows[name]['costs'][arm])])
    for arm in ['late_product','late_mean']:costs[arm]=sum(n[arm]>=a[arm] for n in normals)/len(normals)
    rows.append(dict(anomaly=a,normals=normals,costs=costs))
assert max(errors)<1e-8
target=next(r for r in rows if r['anomaly']['image'].endswith('/055.JPG'))
control=max(target['normals'],key=lambda n:(n['peaks']['product'],n['image']))
panel=Image.new('RGB',(960,400),'white');d=ImageDraw.Draw(panel)
for i,v in enumerate([target['anomaly'],control]):
    name=v['image'];roi=rois[name];y,x=np.where(roi);box=(max(0,int(x.min())-28),max(0,int(y.min())-28),min(448,int(x.max())+29),min(448,int(y.max())+29))
    q=b['cache'][name];arrs=[(q*255).astype('uint8'),(R[name]*255).astype('uint8')]
    for a in maps[name][:3]:
        # Fixed scales across both rows: RGB/R0.5, product0.25.
        scale=.25 if len(arrs)==4 else .5
        arrs.append(cv2.cvtColor(cv2.applyColorMap(np.clip(a/scale*255,0,255).astype('uint8'),cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB))
    for j,arr in enumerate(arrs):
        contours,_=cv2.findContours(roi.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,(0,255,0),1)
        for xy,color in zip(v['peak_xy'],[(255,0,0),(0,255,255)]):cv2.circle(arr,tuple(xy),2,color,-1)
        panel.paste(Image.fromarray(arr).crop(box).resize((192,176)),(j*192,i*200+24))
    d.text((3,i*200+3),name+' RGB peak red; R peak cyan',fill='black')
panel.save(out/'panel.png')
summary={arm:float(np.mean([r['costs'][arm] for r in rows])) for arm in rows[0]['costs']}
result=dict(status='SPATIAL_FUSION_DIAGNOSIS_NOT_METHOD_GO',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),max_old_peak_rank_error=max(errors),summary=summary,rows=rows,panel_control=control['image'],panel_sha256=sha(out/'panel.png'),scope=p['scope'])
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(summary=summary,target=target['anomaly'],target_costs=target['costs'],normal=control),indent=2))
