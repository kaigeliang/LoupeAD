import tarfile,json,hashlib,io
from PIL import Image,ImageDraw
from pathlib import Path
paths=['cashew/Data/Images/Anomaly/038.JPG', 'cashew/Data/Images/Anomaly/039.JPG', 'cashew/Data/Images/Anomaly/040.JPG', 'cashew/Data/Images/Anomaly/043.JPG', 'cashew/Data/Images/Anomaly/061.JPG', 'cashew/Data/Images/Anomaly/062.JPG', 'cashew/Data/Images/Anomaly/063.JPG', 'cashew/Data/Images/Anomaly/064.JPG', 'cashew/Data/Images/Anomaly/065.JPG', 'cashew/Data/Images/Anomaly/066.JPG', 'cashew/Data/Images/Anomaly/067.JPG', 'cashew/Data/Images/Anomaly/069.JPG', 'cashew/Data/Images/Anomaly/070.JPG', 'cashew/Data/Images/Anomaly/071.JPG', 'cashew/Data/Images/Anomaly/072.JPG', 'cashew/Data/Images/Anomaly/073.JPG', 'cashew/Data/Images/Anomaly/074.JPG', 'cashew/Data/Images/Anomaly/075.JPG', 'cashew/Data/Images/Anomaly/076.JPG', 'cashew/Data/Images/Anomaly/077.JPG', 'cashew/Data/Images/Normal/006.JPG', 'cashew/Data/Images/Normal/012.JPG', 'cashew/Data/Images/Normal/013.JPG', 'cashew/Data/Images/Normal/023.JPG', 'cashew/Data/Images/Normal/050.JPG', 'cashew/Data/Images/Normal/084.JPG', 'cashew/Data/Images/Normal/087.JPG', 'cashew/Data/Images/Normal/089.JPG', 'cashew/Data/Images/Normal/093.JPG', 'cashew/Data/Images/Normal/098.JPG', 'cashew/Data/Images/Normal/104.JPG', 'cashew/Data/Images/Normal/130.JPG', 'cashew/Data/Images/Normal/143.JPG', 'cashew/Data/Images/Normal/148.JPG', 'cashew/Data/Images/Normal/166.JPG', 'cashew/Data/Images/Normal/181.JPG', 'cashew/Data/Images/Normal/213.JPG', 'cashew/Data/Images/Normal/228.JPG', 'cashew/Data/Images/Normal/239.JPG', 'cashew/Data/Images/Normal/244.JPG', 'cashew/Data/Images/Normal/245.JPG', 'cashew/Data/Images/Normal/260.JPG', 'cashew/Data/Images/Normal/272.JPG', 'cashew/Data/Images/Normal/276.JPG', 'cashew/Data/Images/Normal/284.JPG', 'cashew/Data/Images/Normal/307.JPG', 'cashew/Data/Images/Normal/309.JPG', 'cashew/Data/Images/Normal/324.JPG', 'cashew/Data/Images/Normal/337.JPG', 'cashew/Data/Images/Normal/342.JPG', 'cashew/Data/Images/Normal/344.JPG', 'cashew/Data/Images/Normal/352.JPG', 'cashew/Data/Images/Normal/367.JPG', 'cashew/Data/Images/Normal/369.JPG', 'cashew/Data/Images/Normal/377.JPG', 'cashew/Data/Images/Normal/384.JPG', 'cashew/Data/Images/Normal/389.JPG', 'cashew/Data/Images/Normal/392.JPG', 'cashew/Data/Images/Normal/398.JPG', 'cashew/Data/Images/Normal/400.JPG', 'cashew/Data/Images/Normal/402.JPG', 'cashew/Data/Images/Normal/405.JPG', 'cashew/Data/Images/Normal/435.JPG', 'cashew/Data/Images/Normal/446.JPG', 'cashew/Data/Images/Normal/460.JPG', 'cashew/Data/Images/Normal/461.JPG', 'cashew/Data/Images/Normal/467.JPG', 'cashew/Data/Images/Normal/482.JPG', 'cashew/Data/Images/Normal/484.JPG', 'cashew/Data/Images/Normal/487.JPG']
archive=Path('/data/disk1/home/kgliang033/projects/aiaa3201/data/downloads/VisA_20220922.tar')
out=Path('/tmp/cv_holes_full_qualification');out.mkdir(exist_ok=True)
images={};hashes={}; masks={}
maskpaths={k:k.replace("Images","Masks").replace(".JPG",".png") for k in paths if "/Anomaly/" in k}
with tarfile.open(archive) as t:
 for m in t:
  k=m.name.removeprefix('./')
  if k in maskpaths.values():
   b=t.extractfile(m).read();masks[k]=Image.open(io.BytesIO(b)).convert("L");hashes[k]=hashlib.sha256(b).hexdigest()
  if k in paths:
   b=t.extractfile(m).read();hashes[k]=hashlib.sha256(b).hexdigest();images[k]=Image.open(io.BytesIO(b)).convert('RGB')
assert set(images)==set(paths),(set(paths)-set(images))

import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
rows=[]; arrays={}; gts={}
for k in paths:
 im=images[k]; w,h=im.size; im=im.resize((round(w*448/min(w,h)),round(h*448/min(w,h))),Image.Resampling.BICUBIC)
 g=np.asarray(im.convert('L'),dtype=float)
 labels,n=ndi.label(g>80); sizes=np.bincount(labels.ravel());sizes[0]=0
 obj=ndi.binary_fill_holes(labels==sizes.argmax()); interior=ndi.binary_erosion(obj,iterations=7)
 assert interior.any()
 response=ndi.grey_closing(g,size=(15,15))-g
 dark=255-g
 arrays[k]=dict(black_tophat=np.where(interior,response,0),darkness=np.where(interior,dark,0))
 if k in maskpaths:
  gts[k]=np.asarray(masks[maskpaths[k]].resize(im.size,Image.Resampling.NEAREST))>0
 def score(a):
  v=a[interior]; n=max(1,int(len(v)*.01)); return float(np.partition(v,-n)[-n:].mean())
 rows.append(dict(image=k,label=int('/Anomaly/' in k),black_tophat=score(response),darkness=score(dark),support_pixels=int(interior.sum())))

normals=sorted([k for k in paths if '/Normal/' in k],key=lambda k:hashlib.sha256(k.encode()).hexdigest())
cal=normals[:25];test=normals[25:]; scores={r['image']:r for r in rows}; results={}
for arm in ['black_tophat','darkness']:
 it=max(scores[k][arm] for k in cal); pt=max(float(np.quantile(arrays[k][arm],.999)) for k in cal)
 cases=[]
 for k in paths:
  if k in cal:continue
  a=arrays[k][arm];alarm=scores[k][arm]>it;mask=a>pt;r=dict(image=k,alarm=alarm,predicted_pixels=int(mask.sum()))
  if k in gts:
   gt=gts[k];lab,n=ndi.label(gt,np.ones((3,3)));r['true_positive_pixels']=int((mask & gt).sum());r['false_positive_pixels']=int((mask & ~gt).sum());r['gt_pixels']=int(gt.sum());r['peak_in_gt']=bool(gt.flat[int(a.argmax())]);r['gt_response_max']=float(a[gt].max()) if gt.any() else None;r['components']=n;r['component_hits']=sum(float(mask[lab==j].mean())>=.1 for j in range(1,n+1));r['joint_hits']=r['component_hits']*int(alarm)
  cases.append(r)
 results[arm]=dict(image_threshold=it,pixel_threshold=pt,fp=sum(x['alarm'] for x in cases if '/Normal/' in x['image']),tp=sum(x['alarm'] for x in cases if '/Anomaly/' in x['image']),peak_gt_images=sum(x.get('peak_in_gt',False) for x in cases),components=sum(x.get('components',0) for x in cases),hits=sum(x.get('component_hits',0) for x in cases),joint_hits=sum(x.get('joint_hits',0) for x in cases),cases=cases)
(out/'localization_precision.json').write_text(json.dumps(dict(status='POSTHOC_DIAGNOSTIC',cal=cal,test_normal=test,mask_hashes={k:v for k,v in hashes.items() if '/Masks/' in k},results=results),indent=2))
print({a:{k:v for k,v in r.items() if k!='cases'} for a,r in results.items()})

# Exact integer-score pixel AP over evaluated images, via 256 score bins.
from sklearn.metrics import average_precision_score
for arm in results:
 pos=np.zeros(256,dtype=np.int64);neg=pos.copy()
 for k in paths:
  if k in cal:continue
  a=arrays[k][arm].astype(int);assert np.all(a==arrays[k][arm]);gt=gts.get(k,np.zeros(a.shape,dtype=bool))
  pos+=np.bincount(a[gt],minlength=256);neg+=np.bincount(a[~gt],minlength=256)
 tp=np.cumsum(pos[::-1]);fp=np.cumsum(neg[::-1]);precision=np.divide(tp,tp+fp,out=np.zeros(256),where=(tp+fp)>0);ap=float((precision*pos[::-1]).sum()/pos.sum())
 results[arm]['pixel_ap']=ap;results[arm]['pixel_histogram']={'positive':pos.tolist(),'negative':neg.tolist()}
(out/'localization_precision.json').write_text(json.dumps(dict(cal=cal,test_normal=test,results=results),indent=2))
print({a:r['pixel_ap'] for a,r in results.items()})
