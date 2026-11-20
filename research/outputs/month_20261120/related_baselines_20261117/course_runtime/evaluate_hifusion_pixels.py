"""Post-seal HiFusion pixel metrics, 448 grid, two histogram resolutions."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent;parent=root.parent;old=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source'));sys.path.insert(0,str(old));import pilot_core as core
manifest=root/'course_manifest.json';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';assert core.sha(manifest)==expected;m=json.loads(manifest.read_text());scores=root/'hifusion_scores';seal=json.loads((scores/'seal.json').read_text());assert seal['status']=='SCORES_SEALED' and seal['manifest_sha256']==expected and len(seal['cells'])==144
full=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'));assert core.sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';rows={r['image']:r for r in json.loads(full.read_text())['samples']};rgb=(old/'assets/rgb').resolve()
for row in rows.values():
 if row['role']=='test' and row['label']:assert core.sha(rgb/row['mask'])==row['mask_audit']['sha256'],row['mask']
loader=importlib.util.spec_from_file_location('crop6_evaluate',parent/'crop6_evaluate.py');ev=importlib.util.module_from_spec(loader);loader.loader.exec_module(ev);src=root/'hifusion_native_grids';records=[];arms=('WholeTop1','HiCrop','LoFusion','HiFusion','HiFusionMax')
for c,v in m['classes'].items():
 metadata={};hist={}
 for seed in m['seeds']:
  for k in m['shots']:
   p=scores/f'{c}_s{seed}_k{k}.json';meta=json.loads(p.read_text());assert meta['manifest_sha256']==expected;metadata[seed,k]=meta
   for a in arms:
    lo,hi=meta['map_ranges_calibration_and_test'][a];pad=1e-6*max(1.,abs(lo),abs(hi));hist[seed,k,a]=[ev.PixelHistogram(lo-pad,hi+pad,b) for b in (65536,131072)]
 for j,im in enumerate(v['test']):
  row=rows[im];gt=np.zeros((448,448),dtype=bool)
  if row['label']:
   with Image.open(rgb/row['mask']) as x:gt=np.asarray(x.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
  _,n,_,weights=ev.components(gt);p=src/c/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz');z=np.load(p,allow_pickle=False);assert z['image'].item()==im;keep=z['keep'];wh=tuple(z['wh'].tolist())
  for si,seed in enumerate(m['seeds']):
   for ki,k in enumerate(m['shots']):
    sc=metadata[seed,k]['scales'];w=core.render_whole(z['W'][si,ki]);h=core.stitch(z['H'][si,ki],wh,keep);l=core.stitch(z['L'][si,ki],wh,keep);aa=w/sc['W']['iqr'];bb=h/sc['H']['iqr'];ll=l/sc['L']['iqr'];maps={'WholeTop1':w,'HiCrop':h,'LoFusion':(.5*aa+.5*ll).astype(np.float32),'HiFusion':(.5*aa+.5*bb).astype(np.float32),'HiFusionMax':np.maximum(aa,bb).astype(np.float32)}
    for a,mp in maps.items():
     for hh in hist[seed,k,a]:hh.add(mp,gt,weights,n)
  if j%40==0:print('HF_PIXEL_PROGRESS',c,j+1,len(v['test']),flush=True)
 for (seed,k,a),(x,y) in hist.items():
  low=x.result();high=y.result();delta=max(abs(low[f]-high[f]) for f in ('pixel_auroc','pixel_ap','aupro_030'));records.append({'class':c,'seed':seed,'k':k,'arm':a,'metrics':low,'bins_131072':high,'bin_max_delta':delta,'bin_review_required':bool(delta>.001)})
summary={}
for k in m['shots']:
 summary[str(k)]={}
 for a in arms:
  summary[str(k)][a]={}
  for f in ('pixel_auroc','pixel_ap','aupro_030'):
   vals=[float(np.mean([r['metrics'][f] for r in records if r['seed']==s and r['k']==k and r['arm']==a])) for s in m['seeds']];summary[str(k)][a][f]={'mean':float(np.mean(vals)),'std_sample':float(np.std(vals,ddof=1)),'seeds':vals}
assert len(records)==720;dest=root/'hifusion_pixel_results.json';assert not dest.exists();dest.write_text(json.dumps({'status':'COMPLETE_SELF_CHECK_REQUIRED','manifest_sha256':expected,'score_seal_sha256':core.sha(scores/'seal.json'),'pixel_grid':448,'summary':summary,'cells':records},indent=2)+'\n');print('HF_PIXELS_COMPLETE',json.dumps(summary),flush=True)
