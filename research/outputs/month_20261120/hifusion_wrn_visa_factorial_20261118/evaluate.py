"""Evaluate sealed WRN factorial; paired category bootstrap, no fitting."""
import os,sys,json,time,hashlib,statistics,importlib.util
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
P=Path.home()/'projects/related_baselines_setup_20261117';OUT=P/'hifusion_wrn_visa_factorial_20261118';SRC=Path.home()/'runs/visa12_shot_comparison_20261116/source';sys.path.insert(0,str(SRC));import pilot_core as core
mf=P/'course_runtime/course_manifest.json';full=Path.home()/'runs/visa12_shot_comparison_20261116/inputs/full_manifest.json';m=json.loads(mf.read_text());seal=json.loads((OUT/'production/complete.json').read_text());assert seal['status']=='SCORES_SEALED' and seal['manifest_sha256']==core.sha(mf);rows={r['image']:r for r in json.loads(full.read_text())['samples']};rgb=SRC/'assets/rgb'
spec=importlib.util.spec_from_file_location('ev',P/'crop6_evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev);records=[];arms=('q00','q01','q10','q11');keep=np.ones((28,28),bool)
for cls,v in m['classes'].items():
 d=OUT/'production'/cls;idx=json.loads((d/'index.json').read_text());ids=v['seeds']['0']['4']['calibration']+v['test'];assert idx['ids']==ids
 for s in m['seeds']:
  for k in m['shots']:assert idx['refs'][str(s)][str(k)]==v['seeds'][str(s)][str(k)]['references']
 paths=[d/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz') for im in ids];upper=0.
 for im,p in zip(ids,paths):
  with np.load(p) as z:
   assert z['image'].item()==im;upper=max(upper,*[float(z[a].max()) for a in arms])
 upper=upper*1.00001+1e-6;ys=np.array([bool(rows[im]['label']) for im in v['test']]);h={(ki,si,ai):[ev.PixelHistogram(0,upper,b) for b in (65536,131072)] for ki in range(4) for si in range(3) for ai in range(4)};scores=np.empty((len(ids),4,3,4))
 for i,(im,p) in enumerate(zip(ids,paths)):
  if i>=20:
   row=rows[im];gt=np.zeros((448,448),bool)
   if row['label']:
    assert core.sha(rgb/row['mask'])==row['mask_audit']['sha256']
    with Image.open(rgb/row['mask']) as imgt:gt=np.asarray(imgt.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
   _,n,_,weights=ev.components(gt)
  with np.load(p) as z:
   wh=tuple(z['wh']);W=z['q00'];D01=z['q01'];D10=z['q10'];D11=z['q11']
   for ki in range(4):
    for si in range(3):
     w=core.render_whole(W[ki,si]);maps=(w,.5*w+.5*core.render_whole(D01[ki,si]),.5*w+.5*core.stitch(D10[ki,si],wh,keep),.5*w+.5*core.stitch(D11[ki,si],wh,keep))
     for ai,a in enumerate(maps):
      assert np.isfinite(a).all() and a.min()>=0 and a.max()<upper;scores[i,ki,si,ai]=core.top(a)
      if i>=20:
       for hist in h[ki,si,ai]:hist.add(a,gt,weights,n)
  if i%40==0:print('EVAL_PROGRESS',cls,i,len(ids),flush=True)
 for ki,k in enumerate(m['shots']):
  for si,s in enumerate(m['seeds']):
   for ai,arm in enumerate(arms):
    a,b=[x.result() for x in h[ki,si,ai]];delta=max(abs(a[x]-b[x]) for x in ('pixel_auroc','pixel_ap','aupro_030'));x=scores[:,ki,si,ai];thr=float(np.quantile(x[:20],.95));pred=x[20:]>thr;records.append({'class':cls,'k':k,'seed':s,'arm':arm,'image_auroc':float(roc_auc_score(ys,x[20:])),'pixel_auroc':a['pixel_auroc'],'pixel_ap':a['pixel_ap'],'aupro_030':a['aupro_030'],'recall':float((pred&ys).sum()/ys.sum()),'fpr':float((pred&~ys).sum()/(~ys).sum()),'bin_max_delta':delta,'bin_review_required':bool(delta>.001)})
 print('EVAL_CLASS',cls,flush=True)
assert len(records)==12*4*3*4
result={'status':'COMPLETE_SELF_CHECK_REQUIRED','manifest_sha256':core.sha(mf),'seal_sha256':core.sha(OUT/'production/complete.json'),'records':records,'shots':{},'bin_review_count':sum(x['bin_review_required'] for x in records),'bin_max_delta':max(x['bin_max_delta'] for x in records)}
for k in m['shots']:
 summary={};classes={}
 for arm in arms:
  summary[arm]={}
  for metric in ('image_auroc','pixel_auroc','pixel_ap','aupro_030','recall','fpr'):
   vals=[statistics.mean(x[metric] for x in records if x['k']==k and x['seed']==s and x['arm']==arm) for s in m['seeds']];summary[arm][metric]={'mean':statistics.mean(vals),'std_sample':statistics.stdev(vals),'seeds':vals}
 for cls in m['classes']:
  a={arm:statistics.mean(x['pixel_ap'] for x in records if x['class']==cls and x['k']==k and x['arm']==arm) for arm in arms};classes[cls]={'q0_reference':a['q01']-a['q00'],'q1_reference':a['q11']-a['q10'],'interaction':a['q11']-a['q10']-a['q01']+a['q00'],'arms':a}
 rng=np.random.default_rng(20261118);idx=rng.integers(0,12,(10000,12));effects={}
 for name in ('q0_reference','q1_reference','interaction'):
  a=np.array([classes[c][name] for c in m['classes']]);effects[name]={'mean':float(a.mean()),'class_bootstrap_95':np.quantile(a[idx].mean(1),[.025,.975]).tolist()}
 result['shots'][str(k)]={'summary':summary,'class_effects':classes,'paired_effects':effects}
core.save(OUT/'results.json',result);print('EVALUATION_COMPLETE',flush=True)
