"""Post-seal 448px pixel metrics reconstructed from official native distances."""
import os,json,hashlib,sys,importlib.util
from pathlib import Path
import numpy as np,cv2
from PIL import Image
root=Path(__file__).resolve().parent;parent=root.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=root/'course_manifest.json';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';assert sha(manifest)==expected;m=json.loads(manifest.read_text());src=root/'anomalydino_native';seal=json.loads((src/'complete.json').read_text());assert seal['status']=='SCORES_COMPLETE' and seal['manifest_sha256']==expected
full=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'));assert sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';rows={r['image']:r for r in json.loads(full.read_text())['samples']};rgb=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source/assets/rgb')).resolve()
for row in rows.values():
 if row['role']=='test' and row['label']:assert sha(rgb/row['mask'])==row['mask_audit']['sha256'],row['mask']
sys.path.insert(0,str(Path(os.path.expanduser('~/projects/aiaa3201/third_party/AnomalyDINO'))));from src.utils import dists2map
loader=importlib.util.spec_from_file_location('crop6_evaluate',parent/'crop6_evaluate.py');ev=importlib.util.module_from_spec(loader);loader.loader.exec_module(ev)
records=[]
for c,v in m['classes'].items():
 folder=src/c;cells={(s,k):(ev.PixelHistogram(0,2.0001,65536),ev.PixelHistogram(0,2.0001,131072)) for s in m['seeds'] for k in m['shots']}
 for j,im in enumerate(v['test']):
  row=rows[im]; gt=np.zeros((448,448),dtype=bool)
  if row['label']:
   with Image.open(rgb/row['mask']) as x:gt=np.asarray(x.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
  _,n,_,weights=ev.components(gt);p=folder/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz');z=np.load(p,allow_pickle=False);assert z['image'].item()==im;native=z['native'];h,w=z['original_hw'];assert native.shape[:2]==(3,4) and np.isfinite(native).all() and native.min()>=0 and native.max()<=2.0001
  for si,seed in enumerate(m['seeds']):
   for ki,k in enumerate(m['shots']):
    # Original implementation smooths on original-resolution canvas, then project to 448.
    amap=cv2.resize(dists2map(native[si,ki],(int(h),int(w),3)),(448,448),interpolation=cv2.INTER_LINEAR)
    for hist in cells[seed,k]:hist.add(amap,gt,weights,n)
  if j%40==0:print('AD_PIXEL_PROGRESS',c,j+1,len(v['test']),flush=True)
 for (seed,k),(a,b) in cells.items():
  low,high=a.result(),b.result();delta=max(abs(low[f]-high[f]) for f in ('pixel_auroc','pixel_ap','aupro_030'));records.append({'class':c,'seed':seed,'k':k,'metrics':low,'bins_131072':high,'bin_max_delta':delta,'bin_review_required':bool(delta>.001)})
summary={}
for k in m['shots']:
 summary[str(k)]={}
 for field in ('pixel_auroc','pixel_ap','aupro_030'):
  vals=[float(np.mean([r['metrics'][field] for r in records if r['seed']==s and r['k']==k])) for s in m['seeds']];summary[str(k)][field]={'mean':float(np.mean(vals)),'std_sample':float(np.std(vals,ddof=1)),'seeds':vals}
assert len(records)==144;dest=root/'anomalydino_native_pixel_results.json';assert not dest.exists();dest.write_text(json.dumps({'status':'COMPLETE_SELF_CHECK_REQUIRED','manifest_sha256':expected,'score_seal_sha256':sha(src/'complete.json'),'pixel_grid':448,'range':[0,2.0001],'summary':summary,'cells':records},indent=2)+'\n');print('AD_PIXELS_COMPLETE',json.dumps(summary),flush=True)
