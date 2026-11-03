"""Render fixed high/low normal residual controls in transported defect ROI.

Usage: python render_local_overlap.py PROTOCOL BASE_RESULT MANIFEST PROJECT OUTPUT_DIR
GT is only a diagnostic crop, never detector input.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='4'
import json,hashlib,sys,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
start=time.monotonic();pp,bp,mp,project,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(pp);assert sha(bp)==p['source_sha256'];base=next(r for r in read(bp)['rows'] if r['image']==p['case'])
manifest={r['image']:r for r in read(mp)['samples']}
d=read(project/'runs/course_p1p2_visa12_v1/metrics/template_common448/pcb3.json');pred={r['image']:r for r in d['predictions']};sources={}
def rgb(name):
 f=project/'data/visa12/raw'/name;assert sha(f)==manifest[name]['image_audit']['sha256'];sources[name]=sha(f)
 return np.asarray(Image.open(f).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).astype(np.float32)/255
def warp(r):return np.vstack([np.asarray(r['extra']['warp'],np.float64),[0,0,1]])
a=pred[p['case']];f=project/'data/visa12/raw'/a['mask'];assert sha(f)==manifest[p['case']]['mask_audit']['sha256'];sources[a['mask']]=sha(f)
gt=np.asarray(Image.open(f).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
chosen=[{'image':p['case'],'peak':base['peak']}]+p['normals'];panel=Image.new('RGB',(896,240*len(chosen)),'white');draw=ImageDraw.Draw(panel);ref=rgb(p['reference']);rows=[];cv2.setNumThreads(4)
for i,v in enumerate(chosen):
 assert time.monotonic()-start<p['budget']['seconds'];r=pred[v['image']];assert r['extra']['reference']==p['reference'];q=rgb(v['image']);w=warp(r)
 aligned=cv2.warpAffine(ref,w[:2].astype(np.float32),(448,448),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
 m=gaussian_filter(np.abs(q-aligned).mean(2),sigma=4)
 transform=np.linalg.inv(w)@warp(a);roi=cv2.warpAffine(gt.astype(np.uint8),transform[:2],(448,448),flags=cv2.INTER_NEAREST)>0
 peak=float(m[roi].max());assert abs(peak-v['peak'])<1e-6
 y,x=np.where(roi);box=(max(0,int(x.min())-28),max(0,int(y.min())-28),min(448,int(x.max())+29),min(448,int(y.max())+29))
 py,px=np.unravel_index(np.argmax(np.where(roi,m,-np.inf)),m.shape)
 heat=cv2.cvtColor(cv2.applyColorMap(np.clip(m/.5*255,0,255).astype(np.uint8),cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)
 arrays=[(q*255).astype(np.uint8),(q*255).astype(np.uint8),(aligned*255).astype(np.uint8),heat]
 for j,arr in enumerate(arrays):
  contours,_=cv2.findContours(roi.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(arr,contours,-1,(0,255,0),1);cv2.circle(arr,(int(px),int(py)),2,(255,0,0),-1)
  im=Image.fromarray(arr);im=im if j==0 else im.crop(box);im=im.resize((224,224),Image.Resampling.BILINEAR);panel.paste(im,(j*224,i*240+16))
 draw.text((3,i*240),v['image'].replace('pcb3/Data/Images/','')+' peak='+str(round(peak,4)),fill='black')
 rows.append({'image':v['image'],'peak':peak,'expected_peak':v['peak'],'peak_xy':[int(px),int(py)],'crop':box})
panel.save(out/'panel.png');(out/'receipt.json').write_text(json.dumps({'status':'RENDERED_PARITY_PASS','rows':rows,'sources':sources,'protocol_sha256':sha(pp),'script_sha256':sha(Path(__file__)),'panel_sha256':sha(out/'panel.png'),'elapsed_seconds':time.monotonic()-start},indent=2)+'\n')
print('Rendered7cases; peak parity PASS')
