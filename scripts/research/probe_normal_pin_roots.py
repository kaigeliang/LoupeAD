"""Normal-only fixed board-boundary / LSD root qualification.
Usage: PROTOCOL MANIFEST PROJECT OUTPUT_DIR. No anomaly images or masks read.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,sys,time,hashlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
pp,mp,root,out=map(Path,sys.argv[1:]);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();p=json.loads(pp.read_text());assert sha(mp)==p['manifest_sha256'];m={r['image']:r for r in json.loads(mp.read_text())['samples']};out.mkdir(exist_ok=True)
cv2.setNumThreads(4);lsd=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD);start=time.monotonic();rows=[];panels={c:Image.new('RGB',(896,936),'white') for c in p['references']};indices={c:0 for c in panels}
for item in p['images']:
 assert time.monotonic()-start<120
 name=item['image'];assert m[name]['label']==0
 f=root/'data/visa12/raw'/name;assert sha(f)==m[name]['image_audit']['sha256']
 rgb=np.asarray(Image.open(f).convert('RGB').resize((448,448),Image.Resampling.BILINEAR))
 cue=np.clip(rgb[:,:,2].astype(np.int16)-np.maximum(rgb[:,:,0],rgb[:,:,1]).astype(np.int16),0,255).astype('uint8')
 th,fg=cv2.threshold(cue,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU);contours,_=cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 box=cv2.boxPoints(cv2.minAreaRect(max(contours,key=cv2.contourArea))) if contours else np.zeros((4,2),np.float32);center=box.mean(0)
 lines=lsd.detect(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))[0];lines=np.empty((0,4)) if lines is None else lines[:,0,:]
 sides=[]
 for i in range(4):
  a,b=box[i],box[(i+1)%4];length=float(np.linalg.norm(b-a));t=(b-a)/max(length,1e-9);n=np.array([-t[1],t[0]])
  if np.dot((a+b)/2-center,n)<0:n=-n
  candidates=[]
  for line in lines:
   ends=line.reshape(2,2);ds=(ends-a)@n;order=np.argsort(ds);r,tip=ends[order];dr,dt=ds[order];v=tip-r;ln=float(np.linalg.norm(v))
   if not (12<=ln<=100 and -8<=dr<=12 and dt>=12 and dt>dr and np.dot(v,n)/ln>=np.cos(np.pi/6)):continue
   cross=r-v*float(dr/(dt-dr));coord=float(np.dot(cross-a,t))
   if 0<=coord<=length:candidates.append({'coord':coord,'length':ln})
  candidates.sort(key=lambda z:z['coord']);groups=[]
  for v in candidates:
   if not groups or v['coord']-groups[-1][-1]['coord']>4:groups.append([])
   groups[-1].append(v)
  coords=[float(np.average([v['coord'] for v in g],weights=[v['length'] for v in g])) for g in groups]
  sides.append(dict(side=i,score=sum(v['length'] for v in candidates),roots=[(a+t*x).tolist() for x in coords],outward=n.tolist(),candidate_lines=len(candidates)))
 best=max(sides,key=lambda z:z['score']);count=len(best['roots']);row=dict(image=name,category=item['category'],role=item['role'],otsu=float(th),board_box=box.tolist(),selected=best,root_count=count,count_qualified=3<=count<=6)
 rows.append(row)
 if item['role']=='reference':
  im=Image.fromarray(rgb.copy());d=ImageDraw.Draw(im);d.line([tuple(x) for x in box]+[tuple(box[0])],fill='yellow',width=2)
  for x in best['roots']:
   y=np.array(x)+25*np.array(best['outward']);d.line([tuple(x),tuple(y)],fill='cyan',width=3);d.ellipse((x[0]-4,x[1]-4,x[0]+4,x[1]+4),fill='red')
  k=indices[item['category']];panel=panels[item['category']];panel.paste(im,((k%2)*448,(k//2)*468+20));ImageDraw.Draw(panel).text(((k%2)*448,(k//2)*468),name+' roots='+str(count),fill='black');indices[item['category']]+=1
summary={}
for cat in panels:
 ns=[r for r in rows if r['category']==cat and r['role']=='test_normal'];refs=[r for r in rows if r['category']==cat and r['role']=='reference'];summary[cat]=dict(test_normals=len(ns),test_count_qualified=sum(r['count_qualified'] for r in ns),references=len(refs),references_count_qualified=sum(r['count_qualified'] for r in refs));panels[cat].save(out/(cat+'_references.png'))
result=dict(status='NORMAL_EXTRACTION_QUALIFICATION_NOT_DETECTOR',protocol_sha256=sha(pp),script_sha256=sha(Path(__file__)),rows=rows,summary=summary,elapsed_seconds=time.monotonic()-start,automatic_gate_pass=all(v['test_count_qualified']/v['test_normals']>=.9 and v['references_count_qualified']==4 for v in summary.values()),visual_gate='PENDING_ALL12_REFERENCE_REVIEW',limits=p['limits'])
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['rows','limits']},indent=2))
