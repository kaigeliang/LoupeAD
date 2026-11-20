"""Post-seal matched-budget HiFusion pixel evaluation; two-resolution histogram audit."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
root=Path.home()/'projects/related_baselines_setup_20261117/course_runtime';parent=root.parent;old=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/source'));sys.path.insert(0,str(old));import pilot_core as core
expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';manifest=root/'course_manifest.json';assert core.sha(manifest)==expected;m=json.loads(manifest.read_text());scores=root/'hifusion_matched_budget';seal=json.loads((scores/'seal.json').read_text());assert seal['status']=='SCORES_SEALED' and seal['manifest_sha256']==expected and len(seal['cells'])==144
full=Path(os.path.expanduser('~/runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'));assert core.sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';rows={r['image']:r for r in json.loads(full.read_text())['samples']};rgb=(old/'assets/rgb').resolve()
for row in rows.values():
 if row['role']=='test' and row['label']:assert core.sha(rgb/row['mask'])==row['mask_audit']['sha256'],row['mask']
loader=importlib.util.spec_from_file_location('crop6_evaluate',parent/'crop6_evaluate.py');ev=importlib.util.module_from_spec(loader);loader.loader.exec_module(ev);src=root/'hifusion_native_grids';records=[]
for c,v in m['classes'].items():
 hist={}
 for s in m['seeds']:
  for k in m['shots']:
   meta=json.loads((scores/f'{c}_s{s}_k{k}.json').read_text());assert meta['manifest_sha256']==expected;lo,hi=meta['map_range_calibration_and_test'];lo=lo-.5*hi;pad=1e-6*max(1.,abs(lo),abs(hi));hist[s,k]=[ev.PixelHistogram(lo-pad,hi+pad,b) for b in (65536,131072)]
 for j,im in enumerate(v['test']):
  row=rows[im];gt=np.zeros((448,448),dtype=bool)
  if row['label']:
   with Image.open(rgb/row['mask']) as x:gt=np.asarray(x.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
  _,n,_,weights=ev.components(gt);p=src/c/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz')
  with np.load(p,allow_pickle=False) as z:
   assert z['image'].item()==im;keep=z['keep'];wh=tuple(z['wh'].tolist())
   for si,s in enumerate(m['seeds']):
    for ki,k in enumerate(m['shots']):
     w=core.render_whole(z['W'][si,ki]);h=core.stitch(z['H'][si,ki],wh,keep);mp=(.5*w+.5*h).astype(np.float32)
     sample=mp[::4,::4];positive=sample[sample>0];background=float(np.median(positive)) if len(positive) else 0.;relative=mp-.5*background
     for hst in hist[s,k]:hst.add(relative,gt,weights,n)
  if j%40==0:print('MATCHED_PIXEL_PROGRESS',c,j+1,len(v['test']),flush=True)
 for (s,k),(a,b) in hist.items():
  low,high=a.result(),b.result();delta=max(abs(low[f]-high[f]) for f in ('pixel_auroc','pixel_ap','aupro_030'));records.append({'class':c,'seed':s,'k':k,'metrics':low,'bins_131072':high,'bin_max_delta':delta,'bin_review_required':bool(delta>.001)})
summary={};groups={'visa12':set(m['classes']),'course6':{'candle','capsules','cashew','chewinggum','fryum','pipe_fryum'}}
for group,names in groups.items():
 summary[group]={}
 for k in m['shots']:
  summary[group][str(k)]={}
  for field in ('pixel_auroc','pixel_ap','aupro_030'):
   vals=[]
   for s in m['seeds']:
    xs=[r['metrics'][field] for r in records if r['class'] in names and r['seed']==s and r['k']==k];assert len(xs)==len(names);vals.append(float(np.mean(xs)))
   summary[group][str(k)][field]={'mean':float(np.mean(vals)),'std_sample':float(np.std(vals,ddof=1)),'seeds':vals}
assert len(records)==144;dest=Path('relative_pixel_results.json');assert not dest.exists();dest.write_text(json.dumps({'status':'COMPLETE_SELF_CHECK_REQUIRED','manifest_sha256':expected,'score_seal_sha256':core.sha(scores/'seal.json'),'pixel_grid':448,'summary':summary,'cells':records},indent=2)+'\n');print('MATCHED_PIXEL_COMPLETE',json.dumps(summary),flush=True)
