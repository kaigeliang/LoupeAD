"""Fixed SLIC-vs-grid oracle support qualification, no anomaly score fitting.

Usage: python probe_region_support.py PROTOCOL BASE_PROTOCOL MANIFEST PROJECT OUTPUT
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='4'
import hashlib,json,sys,time
from pathlib import Path
import cv2,numpy as np,skimage
from PIL import Image
from skimage.segmentation import slic
start=time.monotonic()
protocol,base,manifest,project,out=map(Path,sys.argv[1:])
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p,b=read(protocol),read(base)
assert sha(base)==p['source_base_protocol_sha256']
assert sha(manifest)==b['manifest_sha256']
samples={r['image']:r for r in read(manifest)['samples']}
detail=project/'runs/course_p1p2_visa12_v1/metrics/template_common448/pcb3.json'
assert sha(detail)==b['input_detail_sha256']
preds=read(detail)['predictions'];by={r['image']:r for r in preds}
refs=sorted({r['extra']['reference'] for r in preds});assert len(refs)==4
regions={};sources={};counts={};cv2.setNumThreads(4)
for ref in refs:
 f=project/'data/visa12/raw'/ref;assert sha(f)==samples[ref]['image_audit']['sha256'];sources[ref]=sha(f)
 rgb=np.asarray(Image.open(f).convert('RGB').resize((448,448),Image.Resampling.BILINEAR)).astype(np.float32)/255
 labels=slic(rgb,n_segments=64,compactness=10,sigma=1,start_label=1,convert2lab=True,enforce_connectivity=True,slic_zero=False)
 yy,xx=np.indices((448,448));grid=(yy//56)*8+xx//56+1
 regions[ref]={'slic':labels.astype(np.float32),'grid':grid.astype(np.float32)}
 counts[ref]={k:len(np.unique(v)) for k,v in regions[ref].items()}
rows=[];normal=[]
for r in [x for x in preds if not x['label']]+[by[n] for n in b['images']]:
 assert time.monotonic()-start<p['budget']['seconds']
 warped={k:cv2.warpAffine(v,np.asarray(r['extra']['warp'],np.float32),(448,448),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=0).astype(np.int32) for k,v in regions[r['extra']['reference']].items()}
 if not r['label']:
  normal.append({'image':r['image'],**{k:{'regions':int(len(np.unique(v[v>0]))),'uncovered_fraction':float((v==0).mean())} for k,v in warped.items()}});continue
 f=project/'data/visa12/raw'/r['mask'];assert sha(f)==samples[r['image']]['mask_audit']['sha256'];sources[r['mask']]=sha(f)
 gt=np.asarray(Image.open(f).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
 row={'image':r['image'],'reference':r['extra']['reference'],'gt_pixels':int(gt.sum())}
 for k,labels in warped.items():
  overlaps=[]
  for label in np.unique(labels):
   if label==0:continue
   region=labels==label;intersection=int((region&gt).sum());union=int((region|gt).sum())
   overlaps.append({'label':int(label),'pixels':int(region.sum()),'intersection':intersection,'union':union,'iou':intersection/union,'precision':intersection/int(region.sum()),'recall':intersection/int(gt.sum())})
  row[k]={'best_oracle':max(overlaps,key=lambda x:x['iou']),'regions':len(overlaps),'gt_uncovered_fraction':float((gt&(labels==0)).sum()/gt.sum())}
 rows.append(row)
result={'status':'SUPPORT_QUALIFICATION_NOT_DETECTOR','rows':rows,'normal_controls':normal,'reference_region_counts':counts,'sources':sources,'elapsed_seconds':time.monotonic()-start,'skimage_version':skimage.__version__,'protocol_sha256':sha(protocol),'script_sha256':sha(Path(__file__))}
out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'cases':len(rows),'normal_controls':len(normal),'slic_better':sum(r['slic']['best_oracle']['iou']>r['grid']['best_oracle']['iou'] for r in rows),'seconds':result['elapsed_seconds']}))
