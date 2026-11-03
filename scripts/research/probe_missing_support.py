"""CPU reconstruction of fixed stored-feature controls, no encoder or fitting.

Usage: python probe_missing_support.py PROTOCOL PROJECT OUTPUT
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
import ast,hashlib,json,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA

start=time.monotonic();protocol,project,out=map(Path,sys.argv[1:]);p=json.loads(protocol.read_text())
torch.set_num_threads(4);run=project/'runs/course_p1p2_visa12_v1';sources={};cache={}
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def read(f):return json.loads(f.read_text())
source=project/'third_party/AnomalyDINO/src/backbones.py';assert sha(source)==p['backbones_sha256']
tree=ast.parse(source.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='DINOv2Wrapper')
method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='compute_background_mask')
env=dict(np=np,cv2=cv2,PCA=PCA);exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),env)
def feature(image,angle=0):
    path=run/'features/common448'/(key(image+'|'+str(angle))+'.npz');meta=read(path.with_suffix('.json'))
    assert meta['image']==image and meta['angle']==angle and sha(path)==meta['array_sha256']
    assert meta['identity_sha256']==p['identity']
    sources[str(path)]=meta['array_sha256']
    with np.load(path,allow_pickle=False) as z:f=z['features'].copy();assert tuple(z['grid'])==(32,32)
    return f
def norm(f):return torch.nn.functional.normalize(torch.from_numpy(f),dim=1)
def amap(d):return gaussian_filter(cv2.resize(d.reshape(32,32),(448,448),interpolation=cv2.INTER_LINEAR),sigma=4).astype(np.float32)
rows=[]
for case in p['cases']:
    assert time.monotonic()-start<p['budget']['wall_seconds']
    image=case['image'];category=image.split('/')[0];f=feature(image);q=norm(f)
    np.random.seed(0);keep=env['compute_background_mask'](None,f,(32,32),threshold=10,masking_type=True).reshape(32,32)
    gt=np.zeros((448,448),bool)
    if case['mask']:
        path=project/'data/visa12/raw'/case['mask'];assert sha(path)==case['mask_sha256']
        gt=np.asarray(Image.open(path).convert('L').resize((448,448),Image.Resampling.NEAREST))>0
    support=cv2.resize(gt.astype(np.float32),(32,32),interpolation=cv2.INTER_AREA)>0
    if cache.get('category')!=category:cache=dict(category=category,banks={})
    for seed in p['seeds']:
        config=f'ad_common448_k4_s{seed}';base=run/'predictions'/config/category/key(image)
        meta=read(base.with_suffix('.json'));path=base.with_suffix('.npz');assert sha(path)==meta['map_sha256']
        with np.load(path,allow_pickle=False) as z:old=z['native'].copy();oldmap=z['map'].copy()
        assert abs(float(keep.mean())-meta['extra']['mask_kept_fraction'])<1e-12
        assert np.array_equal(old>0,keep),('keep differs from saved positive distances',image,seed)
        refs=meta['extra']['reference_ids'];assert len(refs)==4
        distances=[]
        for ref in refs:
            if ref not in cache['banks']:
                cache['banks'][ref]=norm(np.concatenate([feature(ref,a) for a in p['angles']]))
            bank=cache['banks'][ref]
            with torch.inference_mode():d=torch.cat([(1-(part@bank.T).max(1).values).clamp_min(0) for part in q.split(128)]).numpy()
            distances.append(d)
        raw=np.stack(distances).min(0).reshape(32,32);kept=np.where(keep,raw,0)
        error=float(np.max(np.abs(kept-old)));assert error<p['parity_tolerance'],(image,error)
        km=amap(kept);rm=amap(raw);assert np.max(np.abs(km-oldmap))<p['parity_tolerance']
        detail=read(run/'metrics'/config/(category+'.json'));pred=next(x for x in detail['predictions'] if x['image']==image)
        scores=[float(np.sort(x.ravel())[-10:].mean()) for x in [kept,raw]]
        assert abs(scores[0]-pred['score'])<p['parity_tolerance']
        row=dict(image=image,label=case['label'],seed=seed,keep_fraction=float(keep.mean()),
            support_tokens=int(support.sum()),support_kept=int((support&keep).sum()),parity_error=error,
            image_threshold=pred['threshold'],pixel_threshold=pred['map_threshold'],kept_score=scores[0],raw_score=scores[1],
            kept_alert=scores[0]>pred['threshold'],raw_alert=scores[1]>pred['threshold'])
        for name,x,map_ in [('kept',kept,km),('raw',raw,rm)]:
            row[name+'_gt_token_peak']=float(x[support].max()) if support.any() else None
            row[name+'_gt_map_peak']=float(map_[gt].max()) if gt.any() else None
            row[name+'_gt_hit']=bool((map_[gt]>pred['map_threshold']).any()) if gt.any() else None
        rows.append(row)
    print('finished',image,flush=True)
assert len(rows)==51 and time.monotonic()-start<p['budget']['wall_seconds']
result=dict(status='RECONSTRUCTION_VERIFIED',rows=rows,sources=sources,seconds=time.monotonic()-start,
    protocol_sha256=sha(protocol),script_sha256=sha(Path(__file__)),gpu=False,encoder_forwards=0,boundary=p['boundary'])
with out.open('x') as file:json.dump(result,file,indent=2);file.write('\n')
print('RECONSTRUCTION_VERIFIED',len(rows),result['seconds'])
