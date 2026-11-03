import tarfile,json,hashlib,io
from PIL import Image,ImageDraw
from pathlib import Path
paths=['cashew/Data/Images/Anomaly/038.JPG', 'cashew/Data/Images/Anomaly/039.JPG', 'cashew/Data/Images/Anomaly/040.JPG', 'cashew/Data/Images/Anomaly/043.JPG', 'cashew/Data/Images/Anomaly/061.JPG', 'cashew/Data/Images/Anomaly/062.JPG', 'cashew/Data/Images/Anomaly/063.JPG', 'cashew/Data/Images/Anomaly/064.JPG', 'cashew/Data/Images/Anomaly/065.JPG', 'cashew/Data/Images/Anomaly/066.JPG', 'cashew/Data/Images/Anomaly/067.JPG', 'cashew/Data/Images/Anomaly/069.JPG', 'cashew/Data/Images/Anomaly/070.JPG', 'cashew/Data/Images/Anomaly/071.JPG', 'cashew/Data/Images/Anomaly/072.JPG', 'cashew/Data/Images/Anomaly/073.JPG', 'cashew/Data/Images/Anomaly/074.JPG', 'cashew/Data/Images/Anomaly/075.JPG', 'cashew/Data/Images/Anomaly/076.JPG', 'cashew/Data/Images/Anomaly/077.JPG', 'cashew/Data/Images/Normal/006.JPG', 'cashew/Data/Images/Normal/012.JPG', 'cashew/Data/Images/Normal/013.JPG', 'cashew/Data/Images/Normal/023.JPG', 'cashew/Data/Images/Normal/050.JPG', 'cashew/Data/Images/Normal/084.JPG', 'cashew/Data/Images/Normal/087.JPG', 'cashew/Data/Images/Normal/089.JPG', 'cashew/Data/Images/Normal/093.JPG', 'cashew/Data/Images/Normal/098.JPG', 'cashew/Data/Images/Normal/104.JPG', 'cashew/Data/Images/Normal/130.JPG', 'cashew/Data/Images/Normal/143.JPG', 'cashew/Data/Images/Normal/148.JPG', 'cashew/Data/Images/Normal/166.JPG', 'cashew/Data/Images/Normal/181.JPG', 'cashew/Data/Images/Normal/213.JPG', 'cashew/Data/Images/Normal/228.JPG', 'cashew/Data/Images/Normal/239.JPG', 'cashew/Data/Images/Normal/244.JPG', 'cashew/Data/Images/Normal/245.JPG', 'cashew/Data/Images/Normal/260.JPG', 'cashew/Data/Images/Normal/272.JPG', 'cashew/Data/Images/Normal/276.JPG', 'cashew/Data/Images/Normal/284.JPG', 'cashew/Data/Images/Normal/307.JPG', 'cashew/Data/Images/Normal/309.JPG', 'cashew/Data/Images/Normal/324.JPG', 'cashew/Data/Images/Normal/337.JPG', 'cashew/Data/Images/Normal/342.JPG', 'cashew/Data/Images/Normal/344.JPG', 'cashew/Data/Images/Normal/352.JPG', 'cashew/Data/Images/Normal/367.JPG', 'cashew/Data/Images/Normal/369.JPG', 'cashew/Data/Images/Normal/377.JPG', 'cashew/Data/Images/Normal/384.JPG', 'cashew/Data/Images/Normal/389.JPG', 'cashew/Data/Images/Normal/392.JPG', 'cashew/Data/Images/Normal/398.JPG', 'cashew/Data/Images/Normal/400.JPG', 'cashew/Data/Images/Normal/402.JPG', 'cashew/Data/Images/Normal/405.JPG', 'cashew/Data/Images/Normal/435.JPG', 'cashew/Data/Images/Normal/446.JPG', 'cashew/Data/Images/Normal/460.JPG', 'cashew/Data/Images/Normal/461.JPG', 'cashew/Data/Images/Normal/467.JPG', 'cashew/Data/Images/Normal/482.JPG', 'cashew/Data/Images/Normal/484.JPG', 'cashew/Data/Images/Normal/487.JPG']
archive=Path('/data/disk1/home/kgliang033/projects/aiaa3201/data/downloads/VisA_20220922.tar')
out=Path('/tmp/cv_holes_full_qualification');out.mkdir(exist_ok=True)
images={};hashes={}
with tarfile.open(archive) as t:
 for m in t:
  k=m.name.removeprefix('./')
  if k in paths:
   b=t.extractfile(m).read();hashes[k]=hashlib.sha256(b).hexdigest();images[k]=Image.open(io.BytesIO(b)).convert('RGB')
assert set(images)==set(paths),(set(paths)-set(images))

import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
rows=[]
for k in paths:
 im=images[k]; w,h=im.size; im=im.resize((round(w*448/min(w,h)),round(h*448/min(w,h))),Image.Resampling.BICUBIC)
 g=np.asarray(im.convert('L'),dtype=float)
 labels,n=ndi.label(g>80); sizes=np.bincount(labels.ravel());sizes[0]=0
 obj=ndi.binary_fill_holes(labels==sizes.argmax()); interior=ndi.binary_erosion(obj,iterations=7)
 assert interior.any()
 response=ndi.grey_closing(g,size=(15,15))-g
 dark=255-g
 def score(a):
  v=a[interior]; n=max(1,int(len(v)*.01)); return float(np.partition(v,-n)[-n:].mean())
 rows.append(dict(image=k,label=int('/Anomaly/' in k),black_tophat=score(response),darkness=score(dark),support_pixels=int(interior.sum())))
metrics={arm:float(roc_auc_score([r['label'] for r in rows],[r[arm] for r in rows])) for arm in ['black_tophat','darkness']}
(out/'signal.json').write_text(json.dumps({'rows':rows,'image_auroc':metrics,'status':'POSTHOC_CLASSICAL_SIGNAL_DIAGNOSTIC_NOT_NEW_METHOD'},indent=2));print(metrics)
