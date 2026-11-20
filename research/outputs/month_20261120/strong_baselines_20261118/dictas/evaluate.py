"""DictAS: author 336 Gaussian map projected to common 448 evaluator."""
import os,sys,json,hashlib,statistics,importlib.util,argparse,time
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np,cv2
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.metrics import roc_auc_score
home=Path.home();root=home/'projects/related_baselines_setup_20261117';parent=root/'strong_baselines_20261118';runtime=root/'course_runtime';old=home/'runs/visa12_shot_comparison_20261116';rgb=old/'source/assets/rgb';mf=runtime/'course_manifest.json';full=old/'inputs/full_manifest.json'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';assert sha(mf)==expected and sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';m=json.loads(mf.read_text());rows={r['image']:r for r in json.loads(full.read_text())['samples']}
ap=argparse.ArgumentParser();ap.add_argument('--k',type=int,choices=[1,2,4,8],required=True);k=ap.parse_args().k;src=parent/f'dictas_k{k}';seal=json.loads((src/'complete.json').read_text());assert seal['status']=='SCORES_COMPLETE' and seal['manifest_sha256']==expected and len(seal['classes'])==12
out=parent/f'dictas_k{k}_metrics';assert not out.exists();out.mkdir();spec=importlib.util.spec_from_file_location('ev',root/'crop6_evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev);records=[];start=time.monotonic()
for cls,v in m['classes'].items():
 d=src/cls;idx=json.loads((d/'index.json').read_text());cal=v['seeds']['0']['1']['calibration'];ids=cal+v['test'];assert idx['ids']==ids and idx['seeds']==[0,1,2] and sha(d/'raw_maps.npy')==idx['raw_maps_sha256'] and sha(d/'text_scores.npy')==idx['scores_sha256'];maps=np.load(d/'raw_maps.npy',allow_pickle=False,mmap_mode='r');text=np.load(d/'text_scores.npy',allow_pickle=False);assert maps.shape==(len(ids),3,336,336) and text.shape==(len(ids),3)
 hist=[[ev.PixelHistogram(0,1.0001,b) for b in (65536,131072)] for s in m['seeds']];max_scores=np.empty((len(ids),3),np.float64);y=np.array([bool(rows[im]['label']) for im in v['test']]);assert y.any() and (~y).any()
 for i,im in enumerate(ids):
  if i>=20:
   gt=np.zeros((448,448),bool);row=rows[im]
   if row['label']:
    assert sha(rgb/row['mask'])==row['mask_audit']['sha256']
    with Image.open(rgb/row['mask']) as x:gt=np.asarray(x.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
   _,n,_,weights=ev.components(gt)
  for si in range(3):
   native=gaussian_filter(maps[i,si],sigma=6);assert np.isfinite(native).all() and native.min()>=-1e-6 and native.max()<=1.0001;max_scores[i,si]=float(native.max())
   if i>=20:
    pred=cv2.resize(native,(448,448),interpolation=cv2.INTER_LINEAR)
    for h in hist[si]:h.add(pred,gt,weights,n)
  if i%40==0:print('DICTAS_EVAL_PROGRESS',k,cls,i+1,len(ids),flush=True)
 np.savez_compressed(out/f'{cls}_image_scores.npz',ids=np.array(ids),text_probability=text,smoothed_map_max=max_scores)
 for si,seed in enumerate(m['seeds']):
  low,high=[h.result() for h in hist[si]];delta=max(abs(low[f]-high[f]) for f in ('pixel_auroc','pixel_ap','aupro_030'))
  # Exact author class-level min/max normalization is performed on test scores only.
  t=text[20:,si].astype(float);p=max_scores[20:,si];tt=(t-t.min())/(t.max()-t.min()+1e-6);pp=(p-p.min())/(p.max()-p.min()+1e-6);combined=.2*tt+.8*pp
  records.append({'class':cls,'seed':seed,'k':k,'image_auroc_author_transductive':float(roc_auc_score(y,combined)),'pixel_auroc':low['pixel_auroc'],'pixel_ap':low['pixel_ap'],'aupro_030':low['aupro_030'],'bins_131072':high,'bin_max_delta':delta,'bin_review_required':delta>.001})
 print('DICTAS_EVAL_CLASS_COMPLETE',cls,flush=True)
assert len(records)==36;summary={}
for metric in ['image_auroc_author_transductive','pixel_auroc','pixel_ap','aupro_030']:
 vals=[statistics.mean(x[metric] for x in records if x['seed']==s) for s in m['seeds']];summary[metric]={'mean':statistics.mean(vals),'std_sample':statistics.stdev(vals),'seeds':vals}
result={'status':'COMPLETE_SELF_CHECK_REQUIRED','k':k,'manifest_sha256':expected,'score_seal_sha256':sha(src/'complete.json'),'method':'official DictAS MVTec-trained auxiliary checkpoint, author segmentation config; 336 gaussian sigma6 then 448 bilinear','image_score':'author 0.2 text + 0.8 map-max; separate per-class min-max on test, transductive; no comparable q95','summary':summary,'cells':records,'bin_review_count':sum(x['bin_review_required'] for x in records),'bin_max_delta':max(x['bin_max_delta'] for x in records),'elapsed_s':time.monotonic()-start}
(out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('DICTAS_EVALUATION_COMPLETE',k,flush=True)
