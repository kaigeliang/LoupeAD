import hashlib,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision.transforms import Resize,InterpolationMode
home=Path.home();root=home/'projects/related_baselines_setup_20261117/mvtec_course_20261118';src=home/'projects/aiaa3201-mvtec-ad-baselines/data/mvtec_ad/raw'
m=json.loads((root/'manifest.json').read_text());v=m['classes']['bottle'];idx=json.loads((root/'template_course_smoke/bottle/index.json').read_text());scores=np.load(root/'template_course_smoke/bottle/scores.npy');maps=np.load(root/'template_course_smoke/bottle/maps.npy',mmap_mode='r');transform=Resize(448,interpolation=InterpolationMode.BICUBIC,antialias=True)
def read(s):
 with Image.open(src/s) as z: a=np.asarray(transform(z.convert('RGB'))).copy()
 return a[:a.shape[0]-a.shape[0]%14,:a.shape[1]-a.shape[1]%14]
max_score=0.;max_map=0.
for i,name in enumerate(idx['ids']):
 q=read(name);qd=cv2.resize(q,(56,56),interpolation=cv2.INTER_AREA).astype(np.float32)/255
 for j,cfg in enumerate(idx['configs']):
  rr=[read(r) for r in cfg['references']];d=[np.mean((qd-cv2.resize(x,(56,56),interpolation=cv2.INTER_AREA).astype(np.float32)/255)**2) for x in rr];ref=rr[int(np.argmin(d))]
  if ref.shape!=q.shape:ref=cv2.resize(ref,(q.shape[1],q.shape[0]),interpolation=cv2.INTER_LINEAR)
  a=np.abs(q.astype(np.float32)-ref.astype(np.float32)).mean(axis=2)/255;a=gaussian_filter(cv2.resize(a,(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32)
  n=max(1,a.size//100);score=np.sort(a.ravel())[-n:].mean();max_score=max(max_score,abs(float(scores[i,j])-float(score)));max_map=max(max_map,float(np.max(np.abs(maps[i,j].astype(np.float32)-a))))
assert max_score<1e-6 and max_map<0.001,(max_score,max_map)
receipt={'status':'PASS','scope':'bottle 3 normal images x 12 course configurations; independent sorted top1 implementation','max_score_abs_diff':max_score,'max_float16_map_abs_diff':max_map}
(root/'template_smoke_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
