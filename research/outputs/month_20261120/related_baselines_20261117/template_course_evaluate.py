"""Evaluate a fully sealed template run. CPU only; never writes producer data."""
import hashlib
import importlib.util
import json
import math
import os
import statistics
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

home = Path.home()
parent = home/'projects/related_baselines_setup_20261117'
root = parent/'course_runtime'
source = root/'template_course_common'
rgb = home/'runs/visa12_shot_comparison_20261116/source/assets/rgb'
full_file = home/'runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'
manifest_file = root/'course_manifest.json'
sha_expected = 'b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()

assert sha(manifest_file) == sha_expected
assert sha(full_file) == '044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c'
seal = json.loads((source/'complete.json').read_text())
assert seal['status'] == 'SCORES_COMPLETE' and seal['manifest_sha256'] == sha_expected and len(seal['classes']) == 12
m = json.loads(manifest_file.read_text())
rows = {r['image']:r for r in json.loads(full_file.read_text())['samples']}
spec=importlib.util.spec_from_file_location('crop_eval',parent/'crop6_evaluate.py')
ev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
out=root/'template_course_metrics'
if out.exists(): raise RuntimeError(f'Refusing to overwrite {out}')
out.mkdir()
records=[]
for cls, v in m['classes'].items():
    folder=source/cls
    idx=json.loads((folder/'index.json').read_text())
    assert idx['manifest_sha256']==sha_expected and sha(folder/'scores.npy')==idx['scores_sha256'] and sha(folder/'maps.npy')==idx['maps_sha256']
    ids=v['seeds']['0']['1']['calibration']+v['test']
    assert idx['ids']==ids and len(idx['configs'])==12
    scores=np.load(folder/'scores.npy',allow_pickle=False)
    maps=np.load(folder/'maps.npy',allow_pickle=False,mmap_mode='r')
    assert scores.shape==(len(ids),12) and maps.shape==(len(ids),12,448,448) and maps.dtype==np.float16
    labels=np.array([bool(rows[im]['label']) for im in v['test']])
    assert labels.any() and (~labels).any()
    hist=[[ev.PixelHistogram(0,1.0001,b) for b in (65536,131072)] for _ in range(12)]
    for i,im in enumerate(v['test']):
        gt=np.zeros((448,448),dtype=bool)
        row=rows[im]
        if row['label']:
            path=rgb/row['mask']
            assert sha(path)==row['mask_audit']['sha256']
            with Image.open(path) as x:
                gt=np.asarray(x.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
        _,n,_,weights=ev.components(gt)
        for j in range(12):
            amap=maps[20+i,j].astype(np.float32)
            assert np.isfinite(amap).all() and float(amap.min())>=0 and float(amap.max())<=1.0001
            for h in hist[j]: h.add(amap,gt,weights,n)
        if i%40==0: print('TEMPLATE_EVAL_PROGRESS',cls,i+1,len(v['test']),flush=True)
    for j,config in enumerate(idx['configs']):
        s,k=config['seed'],config['k']
        assert config['references']==v['seeds'][str(s)][str(k)]['references']
        vals=scores[20:,j].astype(np.float64)
        t=float(np.quantile(scores[:20,j],.95,method='linear'))
        pred=vals>t
        auc=float(roc_auc_score(labels,vals))
        p,n=vals[labels],vals[~labels]
        assert abs(auc-float(((p[:,None]>n).sum()+.5*(p[:,None]==n).sum())/(len(p)*len(n))))<1e-12
        a,b=(h.result() for h in hist[j])
        delta=max(abs(a[f]-b[f]) for f in ('pixel_auroc','pixel_ap','aupro_030'))
        records.append({'class':cls,'seed':s,'k':k,'image_auroc':auc,'image_ap':float(average_precision_score(labels,vals)),
          'threshold':t,'tp':int((pred&labels).sum()),'fp':int((pred&~labels).sum()),'positives':int(labels.sum()),'negatives':int((~labels).sum()),
          'pixels':a,'pixels_131072':b,'bin_max_delta':delta,'bin_review_required':delta>.001})
    print('TEMPLATE_EVAL_CLASS_COMPLETE',cls,flush=True)
assert len(records)==144 and len({(r['class'],r['seed'],r['k']) for r in records})==144
groups={'visa12':set(m['classes']),'course6':{'candle','capsules','cashew','chewinggum','fryum','pipe_fryum'}}
summary={}
for group,names in groups.items():
    summary[group]={}
    for k in m['shots']:
        summary[group][str(k)]={}
        for field in ('image_auroc','pixel_auroc','pixel_ap','aupro_030','recall','fpr'):
            vals=[]
            for seed in m['seeds']:
                xs=[x for x in records if x['class'] in names and x['k']==k and x['seed']==seed]
                assert len(xs)==len(names)
                def get(x):
                    if field=='recall':return x['tp']/x['positives']
                    if field=='fpr':return x['fp']/x['negatives']
                    if field=='image_auroc':return x[field]
                    return x['pixels'][field]
                vals.append(statistics.mean(map(get,xs)))
            summary[group][str(k)][field]={'mean':statistics.mean(vals),'std_sample':statistics.stdev(vals),'seeds':vals}
result={'status':'COMPLETE_SELF_CHECKED_NOT_INDEPENDENT_REPLAY','manifest_sha256':sha_expected,
 'scores_seal_sha256':sha(source/'complete.json'),'pixel_grid':448,'pixel_range':[0,1.0001],
 'map_dtype':'float16','threshold':'q95 normal20 numpy linear strict greater','summary':summary,'cells':records}
(out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print('TEMPLATE_EVALUATION_COMPLETE',flush=True)
