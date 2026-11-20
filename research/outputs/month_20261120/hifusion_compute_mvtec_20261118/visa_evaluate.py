"""Evaluate only after large-map production seal, using frozen 448 metrics and q95."""
import os,sys,json,hashlib,statistics,importlib.util
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',CUDA_VISIBLE_DEVICES='')
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
base=Path('/mnt/data/kaigeliang/hiad_course_20261117');out=Path('/mnt/data/kaigeliang/hifusion_compute_match_20261118');sys.path.insert(0,'/mnt/data/kaigeliang/p3_native_crop6_v1_20261023');import pilot_core as core
mf=base/'course_runtime/course_manifest.json';full=base/'course_runtime/full_manifest.json';manifest=json.loads(mf.read_text());rows={r['image']:r for r in json.loads(full.read_text())['samples']};data=base/'data';seal=json.loads((out/'production/complete.json').read_text());selection=json.loads((out/'selection.json').read_text());assert seal['status']=='SCORES_SEALED' and seal['manifest_sha256']==core.sha(mf) and seal['selection_sha256']==core.sha(out/'selection.json');scales=sorted(set([1008,selection['selected']]));
spec=importlib.util.spec_from_file_location('ev',base/'course_runtime/crop6_evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
records=[]
for cls,v in manifest['classes'].items():
 ids=v['seeds']['0']['4']['calibration']+v['test'];index=json.loads((out/'production'/cls/'complete.json').read_text());assert index['ids']==ids
 hs={(s,side):[ev.PixelHistogram(0,2.0001,b) for b in (65536,131072)] for s in manifest['seeds'] for side in scales};scores={(s,side):[] for s in manifest['seeds'] for side in scales}
 for i,im in enumerate(ids):
  key=hashlib.sha256(im.encode()).hexdigest()[:20];z=np.load(out/'production'/cls/(key+'.npz'));assert z['image'].item()==im
  if i>=20:
   row=rows[im];gt=np.zeros((448,448),bool)
   if row['label']:
    assert core.sha(data/row['mask'])==row['mask_audit']['sha256']
    with Image.open(data/row['mask']) as f:gt=np.asarray(f.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
   _,n,_,weights=ev.components(gt)
  for s in manifest['seeds']:
   for side in scales:
    a=z[f's{s}_r{side}'];scores[s,side].append(core.top(a))
    if i>=20:
     for h in hs[s,side]:h.add(a,gt,weights,n)
  z.close()
  if i%40==0:print('EVAL_PROGRESS',cls,i,len(ids),flush=True)
 y=np.array([bool(rows[x]['label']) for x in v['test']]);assert y.any() and (~y).any()
 for s in manifest['seeds']:
  for side in scales:
   x=np.asarray(scores[s,side]);thr=float(np.quantile(x[:20],.95,method='linear'));pred=x[20:]>thr;low,high=[h.result() for h in hs[s,side]];delta=max(abs(low[k]-high[k]) for k in ('pixel_auroc','pixel_ap','aupro_030'));records.append({'class':cls,'seed':s,'side':side,'image_auroc':float(roc_auc_score(y,x[20:])),'recall':float((pred&y).sum()/y.sum()),'fpr':float((pred&~y).sum()/(~y).sum()),'threshold':thr,'pixel_auroc':low['pixel_auroc'],'pixel_ap':low['pixel_ap'],'aupro_030':low['aupro_030'],'bin_max_delta':delta,'bin_review_required':delta>.001})
 print('EVAL_CLASS',cls,flush=True)
summary={}
for side in scales:
 summary[str(side)]={}
 for metric in ('image_auroc','pixel_auroc','pixel_ap','aupro_030','recall','fpr'):
  vals=[statistics.mean(r[metric] for r in records if r['side']==side and r['seed']==s) for s in manifest['seeds']];summary[str(side)][metric]={'mean':statistics.mean(vals),'std_sample':statistics.stdev(vals),'seeds':vals}
result={'status':'COMPLETE_SELF_CHECK_REQUIRED','manifest_sha256':core.sha(mf),'score_seal_sha256':core.sha(out/'production/complete.json'),'scales':scales,'summary':summary,'records':records,'bin_review_count':sum(x['bin_review_required'] for x in records),'max_bin_delta':max(x['bin_max_delta'] for x in records)};core.save(out/'results.json',result);print('VISA_EVAL_COMPLETE',flush=True)
