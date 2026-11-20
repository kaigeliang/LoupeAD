"""Evaluate sealed WinCLIP/SubspaceAD outputs against full-image 448 GT."""
import argparse
import hashlib
import importlib.util
import json
import os
import statistics
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score,roc_auc_score
from torchvision.transforms import InterpolationMode,Resize

home=Path.home();parent=home/'projects/related_baselines_setup_20261117';root=parent/'course_runtime'
rgb=home/'runs/visa12_shot_comparison_20261116/source/assets/rgb'
full=home/'runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'
mf=root/'course_manifest.json'; expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
ap=argparse.ArgumentParser();ap.add_argument('--method',required=True,choices=['winclip','subspace']);ap.add_argument('--winclip-fast',action='store_true');ap.add_argument('--subspace-cached',action='store_true');args=ap.parse_args()
assert not args.winclip_fast or args.method=='winclip'
assert not args.subspace_cached or args.method=='subspace'
assert sha(mf)==expected and sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c'
m=json.loads(mf.read_text());rows={r['image']:r for r in json.loads(full.read_text())['samples']}
source=root/('winclip_openclip_fast_course' if args.winclip_fast else 'winclip_openclip_course' if args.method=='winclip' else 'subspace_course_cached' if args.subspace_cached else 'subspace_course')
seal=json.loads((source/'complete.json').read_text());assert seal['status']=='SCORES_COMPLETE' and seal['manifest_sha256']==expected and len(seal['cells'])==144
dest=root/(args.method+'_native_course_metrics')
if dest.exists():raise RuntimeError(f'Refusing overwrite {dest}')
dest.mkdir()
spec=importlib.util.spec_from_file_location('crop_eval',parent/'crop6_evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
resize_short=Resize(240,interpolation=InterpolationMode.BICUBIC,antialias=True)
def project_crop(im,map240):
 w,h=rows[im]['image_audit']['size_wh']
 # Obtain the exact PIL/torchvision resized canvas dimensions without reading the image.
 nw,nh=resize_short(Image.new('L',(w,h))).size
 left=int(round((nw-240)/2.0));top=int(round((nh-240)/2.0))
 assert left>=0 and top>=0 and map240.shape==(240,240)
 canvas=np.zeros((nh,nw),np.float32)
 canvas[top:top+240,left:left+240]=map240
 return cv2.resize(canvas,(448,448),interpolation=cv2.INTER_LINEAR),float(240*240/(nw*nh))
cells_by_key={(x['class'],x['seed'],x['k']):x for x in seal['cells']}
records=[]
for cls,v in m['classes'].items():
 labels=np.array([bool(rows[im]['label']) for im in v['test']]);assert labels.any() and (~labels).any()
 gts=[]
 for im in v['test']:
  row=rows[im];gt=np.zeros((448,448),dtype=bool)
  if row['label']:
   assert sha(rgb/row['mask'])==row['mask_audit']['sha256']
   with Image.open(rgb/row['mask']) as x:gt=np.asarray(x.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
  _,n,_,weights=ev.components(gt);gts.append((gt,n,weights))
 for seed in m['seeds']:
  for k in m['shots']:
   cell=v['seeds'][str(seed)][str(k)];key=f'{cls}_s{seed}_k{k}';ids=cell['calibration']+v['test'];rec=cells_by_key[cls,seed,k]
   coverage=[]; hashlist=hashlib.sha256()
   if args.method=='winclip':
    assert rec['references']==cell['references'];p=source/rec['file'];assert sha(p)==rec['sha256']
    with np.load(p,allow_pickle=False) as z:
     assert z['ids'].tolist()==ids
     scores=z['scores'].copy();maps=z['maps'].copy()
    assert scores.shape==(len(ids),) and maps.shape==(len(ids),240,240) and maps.dtype==np.float32
    assert float(maps.min())>=-1e-6 and float(maps.max())<=1.0001
    lo,hi=0.,1.0001;source_digest=rec['sha256']
    def getmap(i):return maps[i].astype(np.float32)
   else:
    folder=source/'cells'/key;identity=json.loads((folder/'identity.json').read_text())
    assert identity['references']==cell['references'] and identity['query_ids']==ids
    dirs=list((folder/'adapted').rglob('raw448'));assert len(dirs)==1
    files=sorted(dirs[0].glob('q*.npz'));assert len(files)==len(ids)
    scores=np.empty(len(ids),np.float64);lo=float('inf');hi=float('-inf')
    for i,p in enumerate(files):
     assert p.stem==f'q{i:05}'
     hashlist.update(p.name.encode());hashlist.update(bytes.fromhex(sha(p)))
     with np.load(p,allow_pickle=False) as z:
      a=z['anomaly_map'];assert a.shape==(448,448) and a.dtype==np.float16 and np.isfinite(a).all()
      scores[i]=float(z['score']);lo=min(lo,float(a.min()));hi=max(hi,float(a.max()))
    pad=max(1e-7,(hi-lo)*1e-6);lo-=pad;hi+=pad;source_digest=hashlist.hexdigest()
    def getmap(i):
     with np.load(files[i],allow_pickle=False) as z:return z['anomaly_map'].astype(np.float32)
   assert np.isfinite(scores).all();threshold=float(np.quantile(scores[:20],.95,method='linear'));test=scores[20:];pred=test>threshold
   auc=float(roc_auc_score(labels,test));pos=test[labels];neg=test[~labels]
   assert abs(auc-float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))))<1e-12
   hs=[ev.PixelHistogram(lo,hi,b) for b in (65536,131072)]
   for i,(im,(gt,n,weights)) in enumerate(zip(v['test'],gts)):
    amap=getmap(20+i)
    if args.method=='winclip':amap,cov=project_crop(im,amap);coverage.append(cov)
    for h in hs:h.add(amap,gt,weights,n)
   a,b=[h.result() for h in hs];delta=max(abs(a[f]-b[f]) for f in ('pixel_auroc','pixel_ap','aupro_030'))
   records.append({'class':cls,'seed':seed,'k':k,'source_digest':source_digest,'image_auroc':auc,'image_ap':float(average_precision_score(labels,test)),
    'threshold':threshold,'tp':int((pred&labels).sum()),'fp':int((pred&~labels).sum()),'positives':int(labels.sum()),'negatives':int((~labels).sum()),
    'pixels':a,'pixels_131072':b,'bin_max_delta':delta,'bin_review_required':delta>.001,
    'crop_coverage_mean':statistics.mean(coverage) if coverage else None})
   print('NATIVE_EVAL_CELL_COMPLETE',key,flush=True)
assert len(records)==144
groups={'visa12':set(m['classes']),'course6':{'candle','capsules','cashew','chewinggum','fryum','pipe_fryum'}};summary={}
for group,names in groups.items():
 summary[group]={}
 for k in m['shots']:
  summary[group][str(k)]={}
  for field in ('image_auroc','pixel_auroc','pixel_ap','aupro_030','recall','fpr'):
   vals=[]
   for seed in m['seeds']:
    xs=[x for x in records if x['class'] in names and x['k']==k and x['seed']==seed];assert len(xs)==len(names)
    def value(x):
     if field=='recall':return x['tp']/x['positives']
     if field=='fpr':return x['fp']/x['negatives']
     return x[field] if field=='image_auroc' else x['pixels'][field]
    vals.append(statistics.mean(map(value,xs)))
   summary[group][str(k)][field]={'mean':statistics.mean(vals),'std_sample':statistics.stdev(vals),'seeds':vals}
result={'status':'COMPLETE_SELF_CHECKED_NOT_INDEPENDENT_REPLAY','manifest_sha256':expected,'score_seal_sha256':sha(source/'complete.json'),
 'pixel_grid':448,'threshold':'q95 normal20 numpy linear strict greater','method':args.method,
 'projection':'WinCLIP center-crop map back-projected onto full resized canvas, unseen pixels assigned score 0, then bilinear to 448' if args.method=='winclip' else 'author 672 map bilinear to 448 float16',
 'pixel_range':'fixed [0,1.0001]' if args.method=='winclip' else 'per-cell min/max from calibration and test maps, without labels',
 'summary':summary,'cells':records}
(dest/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print('NATIVE_EVALUATION_COMPLETE',args.method,flush=True)
