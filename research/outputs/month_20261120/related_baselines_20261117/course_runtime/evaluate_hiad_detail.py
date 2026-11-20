"""Evaluate sealed original or low-detail HiAD with the original course metrics."""
import os,json,hashlib,argparse
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from sklearn.metrics import roc_auc_score,average_precision_score
import importlib.util
root=Path(__file__).resolve().parent;parent=root.parent
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('arm', choices=('original','low'))
parser.add_argument('--cache-available', action='store_true')
args=parser.parse_args()
mp=root/'course_manifest.json';assert sha(mp)=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
m=json.loads(mp.read_text());method='hiad_tai' if args.arm=='original' else 'hiad_tai_low_detail'
full=root/'full_manifest.json';assert sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';rows={r['image']:r for r in json.loads(full.read_text())['samples']};rgb=parent/'data'
loader=importlib.util.spec_from_file_location('crop6_evaluate',root/'crop6_evaluate.py');ev=importlib.util.module_from_spec(loader);loader.loader.exec_module(ev)
result_path=root/(method+'_course_results.json')
if result_path.exists():
 assert json.loads(result_path.read_text())['status']=='COMPLETE_SELF_CHECKED'
 raise SystemExit(0)
output_roots=[parent/'outputs',parent/'outputs_original_resume'] if args.arm=='original' else [parent/'outputs_low_detail']
seal_path=parent/'logs'/f'hiad-{args.arm}-full-seals.json'
seals=None if args.cache_available else json.loads(seal_path.read_text())['sha256']
cache=root/(method+'_course_cell_metrics');cache.mkdir(exist_ok=True)
for cls,c in m['classes'].items():
 masks=[]
 for im in c['test']:
  row=rows[im];gt=np.zeros((448,448),dtype=bool)
  if row['label']:
   assert sha(rgb/row['mask'])==row['mask_audit']['sha256']
   with Image.open(rgb/row['mask']) as x:gt=np.asarray(x.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
  _,n,_,weights=ev.components(gt);masks.append((gt,n,weights))
 y=np.array([bool(rows[im]['label']) for im in c['test']]);assert y.any() and (~y).any()
 for seed in m['seeds']:
  for k in m['shots']:
   cell=c['seeds'][str(seed)][str(k)];key=f'{cls}_s{seed}_k{k}';changed=False
   candidates=[d/key/'scores.npz' for d in output_roots if (d/key/'scores.npz').is_file()]
   if not candidates and args.cache_available:
    continue
   assert len(candidates)==1,(key,candidates)
   path=candidates[0]
   filehash=sha(path);dest=cache/(key+'.json')
   if seals is not None: assert filehash==seals[key],key
   if dest.exists():
    cached=json.loads(dest.read_text());assert cached['source_sha256']==filehash and cached['manifest_sha256']==sha(mp);continue
   with np.load(path,allow_pickle=False) as z:
    assert z['ids'].tolist()==cell['calibration']+c['test'];scores=z['scores'];maps=z['maps'];assert scores.shape==(len(y)+20,) and maps.shape[0]==len(scores) and np.isfinite(scores).all() and np.isfinite(maps).all()
    test=scores[20:];th=float(np.quantile(scores[:20],.95,method='linear'));pred=test>th;auc=float(roc_auc_score(y,test));pos=test[y];neg=test[~y];assert abs(auc-float(((pos[:,None]>neg).sum()+.5*(pos[:,None]==neg).sum())/(len(pos)*len(neg))))<1e-12
    lo=float(maps[20:].min());hi=float(maps[20:].max());assert lo<hi
    low=ev.PixelHistogram(lo,hi+max((hi-lo)*1e-6,1e-7),65536);high=ev.PixelHistogram(lo,hi+max((hi-lo)*1e-6,1e-7),131072)
    for imap,(gt,n,weights) in zip(maps[20:],masks):
     amap=imap.astype(np.float32)
     if amap.shape!=(448,448):amap=cv2.resize(amap,(448,448),interpolation=cv2.INTER_LINEAR)
     low.add(amap,gt,weights,n);high.add(amap,gt,weights,n)
    a,b=low.result(),high.result();delta=max(abs(a[f]-b[f]) for f in ('pixel_auroc','pixel_ap','aupro_030'))
    result={'class':cls,'seed':seed,'k':k,'source':str(path.relative_to(parent)),'source_sha256':filehash,'manifest_sha256':sha(mp),'references_changed':changed,'map_dtype':str(maps.dtype),'image_auroc':auc,'image_ap':float(average_precision_score(y,test)),'threshold':th,'tp':int((pred&y).sum()),'fp':int((pred&~y).sum()),'positives':int(y.sum()),'negatives':int((~y).sum()),'pixels':a,'pixels_131072':b,'bin_max_delta':delta,'bin_review_required':bool(delta>.001)}
   temp=dest.with_suffix('.json.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');os.replace(temp,dest);print('EXTERNAL_CELL_COMPLETE',method,key,flush=True)
if args.cache_available: raise SystemExit(0)
cells=[json.loads(p.read_text()) for p in sorted(cache.glob('*.json'))];assert len(cells)==144
summary={};required={'candle','capsules','cashew','chewinggum','fryum','pipe_fryum'}
for group,names in [('visa12',set(m['classes'])),('course6',required)]:
 summary[group]={}
 for k in m['shots']:
  summary[group][str(k)]={}
  for f in ('image_auroc','image_ap','recall','fpr','pixel_auroc','pixel_ap','aupro_030'):
   values=[]
   for seed in m['seeds']:
    xs=[x for x in cells if x['class'] in names and x['seed']==seed and x['k']==k];assert len(xs)==len(names)
    values.append(float(np.mean([x['tp']/x['positives'] if f=='recall' else x['fp']/x['negatives'] if f=='fpr' else x['pixels'][f] if f.startswith('pixel_') or f=='aupro_030' else x[f] for x in xs])))
   summary[group][str(k)][f]={'mean':float(np.mean(values)),'std_sample':float(np.std(values,ddof=1)),'seeds':values}
dest=result_path;assert not dest.exists();temp=dest.with_suffix('.json.tmp');temp.write_text(json.dumps({'status':'COMPLETE_SELF_CHECKED','manifest_sha256':sha(mp),'threshold':'q95 normal20 linear strict >','pixel_bins':[65536,131072],'summary':summary,'cells':cells},indent=2)+'\n');os.replace(temp,dest);print('EXTERNAL_COMPLETE',method,json.dumps(summary),flush=True)
