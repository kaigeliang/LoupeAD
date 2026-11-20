"""Post-seal factorial metric evaluation and paired class-bootstrap contrasts."""
import os,sys,json,hashlib,statistics,importlib.util,argparse
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
home=Path.home();parent=home/'projects/related_baselines_setup_20261117';runtime=parent/'course_runtime';base=parent/'mvtec_factorial_20261118';course=parent/'mvtec_course_20261118';old=home/'runs/visa12_shot_comparison_20261116';src=old/'source';sys.path.insert(0,str(src));import pilot_core as core
sha=core.sha;ap=argparse.ArgumentParser();ap.add_argument('--k',type=int,choices=[1,2,4,8],required=True);args=ap.parse_args();k=args.k;d=base/f'k{k}';manifest=course/'manifest.json';expected=json.loads((course/'frozen_receipt.json').read_text())['manifest_sha256'];assert sha(manifest)==expected;m=json.loads(manifest.read_text());seal=json.loads((d/'complete.json').read_text());assert seal['status']=='SCORES_COMPLETE' and seal['manifest_sha256']==expected and seal['k']==k
full=course/'ground_truth.json';assert sha(full)==json.loads((course/'frozen_receipt.json').read_text())['ground_truth_sha256'];rows=json.loads(full.read_text());rgb=Path.home()/'projects/aiaa3201-mvtec-ad-baselines/data/mvtec_ad/raw';oldgrid=course/'hifusion_native_grids'
loader=importlib.util.spec_from_file_location('ev',parent/'crop6_evaluate.py');ev=importlib.util.module_from_spec(loader);loader.loader.exec_module(ev)
output=base/f'k{k}_metrics';assert not output.exists();output.mkdir();arms=['q0r0','q0r1','q1r0','q1r1','original_lo_full','original_hi_full'];records=[];metrics=['image_auroc','pixel_auroc','pixel_ap','aupro_030','recall','fpr'];ki=m['shots'].index(k)
for cls,v in m['classes'].items():
 cal=v['seeds']['0']['1']['calibration'];ids=cal+v['test'];idx=json.loads((d/cls/'index.json').read_text());assert idx['ids']==ids and idx['k']==k
 for seed in m['seeds']:assert idx['references'][str(seed)]==v['seeds'][str(seed)][str(k)]['references']
 y=np.array([bool(rows[im]['label']) for im in v['test']]);assert y.any() and (~y).any();scores=np.empty((len(ids),3,6),np.float64)
 hs={(si,ai):[ev.PixelHistogram(0.,2.0001,b) for b in (65536,131072)] for si in range(3) for ai in range(6)}
 for i,im in enumerate(ids):
  p=d/cls/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz');q=oldgrid/cls/(hashlib.sha256(im.encode()).hexdigest()[:20]+'.npz')
  with np.load(p,allow_pickle=False) as z,np.load(q,allow_pickle=False) as o:
   assert z['image'].item()==o['image'].item()==im and z['original_grid_sha256'].item()==sha(q);keep=o['keep'];wh=tuple(o['wh'].tolist());is_test=i>=20
   if is_test:
    gt=np.zeros((448,448),dtype=bool);row=rows[im]
    if row['label']:
     assert sha(rgb/row['mask'])==row['mask_sha256']
     with Image.open(rgb/row['mask']) as x:gt=np.asarray(x.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
    _,n,_,weights=ev.components(gt)
   for si in range(3):
    w=core.render_whole(o['W'][si,ki]);b01=core.render_whole(z['u01'][si]);b10=core.stitch(z['u10'][si],wh,keep);b11=core.stitch(z['u11'][si],wh,keep);blo=core.stitch(o['L'][si,ki],wh,keep);bhi=core.stitch(o['H'][si,ki],wh,keep)
    maps=[w,.5*w+.5*b01,.5*w+.5*b10,.5*w+.5*b11,.5*w+.5*blo,.5*w+.5*bhi]
    for ai,amap in enumerate(maps):
     assert np.isfinite(amap).all() and amap.min()>=0 and amap.max()<=2.0001
     scores[i,si,ai]=core.top(amap)
     if is_test:
      for h in hs[si,ai]:h.add(amap,gt,weights,n)
  if i%40==0:print('EVAL_PROGRESS',k,cls,i+1,len(ids),flush=True)
 for si,seed in enumerate(m['seeds']):
  for ai,arm in enumerate(arms):
   vals=scores[20:,si,ai];thr=float(np.quantile(scores[:20,si,ai],.95,method='linear'));pred=vals>thr;auc=float(roc_auc_score(y,vals));pos=vals[y];neg=vals[~y];assert abs(auc-((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg)))<1e-12
   x,higher=[h.result() for h in hs[si,ai]];delta=max(abs(x[j]-higher[j]) for j in ('pixel_auroc','pixel_ap','aupro_030'))
   records.append({'class':cls,'seed':seed,'k':k,'arm':arm,'image_auroc':auc,'pixel_auroc':x['pixel_auroc'],'pixel_ap':x['pixel_ap'],'aupro_030':x['aupro_030'],'recall':float((pred&y).sum()/y.sum()),'fpr':float((pred&~y).sum()/(~y).sum()),'threshold':thr,'bin_max_delta':delta,'bin_review_required':delta>.001})
 print('EVAL_CLASS_COMPLETE',k,cls,flush=True)
assert len(records)==15*3*6
summary={}
for arm in arms:
 summary[arm]={}
 for metric in metrics:
  vals=[statistics.mean(r[metric] for r in records if r['arm']==arm and r['seed']==seed) for seed in m['seeds']]
  summary[arm][metric]={'mean':statistics.mean(vals),'std_sample':statistics.stdev(vals),'seeds':vals}
paired={};perclass={};means={}
for cls in m['classes']:
 by={a:statistics.mean(x['pixel_ap'] for x in records if x['class']==cls and x['arm']==a) for a in arms}
 perclass[cls]={'reference_effect_when_query_whole':by['q0r1']-by['q0r0'],'reference_effect_when_query_Lo':by['q1r1']-by['q1r0'],'query_effect':((by['q1r0']-by['q0r0'])+(by['q1r1']-by['q0r1']))/2,'reference_effect':((by['q0r1']-by['q0r0'])+(by['q1r1']-by['q1r0']))/2,'interaction':by['q1r1']-by['q1r0']-by['q0r1']+by['q0r0'],'matched_vs_original_lo':by['q1r1']-by['original_lo_full'],'arm_means':by}
rng=np.random.default_rng(20261118);ix=rng.integers(0,15,size=(10000,15));names=list(m['classes'])
for effect in ('reference_effect_when_query_whole','reference_effect_when_query_Lo','query_effect','reference_effect','interaction','matched_vs_original_lo'):
 a=np.array([perclass[c][effect] for c in names]);boot=a[ix].mean(axis=1);paired[effect]={'mean':float(a.mean()),'class_bootstrap_percentile_95':[float(x) for x in np.quantile(boot,[.025,.975])],'unit':'class resampling after averaging 3 paired seeds; conditional on images and references'}
res={'status':'COMPLETE_SELF_CHECKED_NOT_INDEPENDENT','manifest_sha256':expected,'producer_seal_sha256':sha(d/'complete.json'),'k':k,'summary':summary,'paired_pixel_ap_effects':paired,'per_class_pixel_ap':perclass,'bin_review_count':sum(x['bin_review_required'] for x in records),'bin_max_delta':max(x['bin_max_delta'] for x in records),'records':records}
(output/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n');print('FACTORIAL_EVALUATION_COMPLETE',k,'bin_review',res['bin_review_count'],flush=True)
