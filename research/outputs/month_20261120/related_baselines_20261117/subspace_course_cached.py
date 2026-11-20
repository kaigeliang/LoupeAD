"""SubspaceAD author model, frozen course refs and label-free prediction export.

The upstream source is copied and minimally patched in an isolated directory:
export unnormalized scores/maps, then skip GT loading and built-in metrics.
--smoke compares its two normal-calibration scores to the previous author's
matched_main entry point. --run requires a successful smoke receipt.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

home=Path.home()
old=home/'runs/subspacead_comparison_20261114'
root=home/'projects/related_baselines_setup_20261117/course_runtime'
rgb=home/'runs/visa12_shot_comparison_20261116/source/assets/rgb'
full=home/'runs/visa12_shot_comparison_20261116/inputs/full_manifest.json'
mf=root/'course_manifest.json'
expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

assert sha(mf)==expected and sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c'
m=json.loads(mf.read_text())
hashes={x['image']:x['image_audit']['sha256'] for x in json.loads(full.read_text())['samples']}
parser=argparse.ArgumentParser()
parser.add_argument('--smoke',action='store_true')
parser.add_argument('--smoke-k8',action='store_true')
args=parser.parse_args()
assert not (args.smoke and args.smoke_k8)
smoke_mode=args.smoke or args.smoke_k8
if not smoke_mode:
    for name in ('subspace_course_smoke', 'subspace_course_smoke_k8'):
        smoke=root/name/'smoke_receipt.json'
        assert smoke.exists() and json.loads(smoke.read_text())['status']=='PASS', 'SMOKE_NOT_PASS'
assert not smoke_mode, 'This continuation is for the formal matrix only'
cache_smoke=root/'subspace_query_cache_smoke/receipt.json'
assert cache_smoke.exists() and json.loads(cache_smoke.read_text())['status']=='PASS', 'QUERY_CACHE_NOT_PASS'
dest=root/'subspace_course_cached'
if dest.exists():raise RuntimeError(f'Refusing to overwrite {dest}')
assert shutil.disk_usage(root).free>25*1024**3
dest.mkdir()
cached_main=root/'subspace_query_cache_smoke/cached_main.py'
assert sha(cached_main)==json.loads(cache_smoke.read_text())['cached_main_sha256']
patched=dest/'label_free_cached_main.py'
patched.write_bytes(cached_main.read_bytes())
protocol={'status':'FROZEN_BEFORE_SCORING','manifest_sha256':expected,'author_repository':'https://github.com/CLendering/SubspaceAD',
 'author_commit':'ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7','base_main_sha256':sha(old/'code/main.py'),
 'patched_main_sha256':sha(patched),'controller_sha256':sha(Path(__file__)),
 'weight_sha256_expected':'c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051',
 'configuration':'author DINOv2-G register 672, layers -12..-18 mean, 30 rotation augmentation, PCA 0.99',
 'references':'exact course IDs; k_shot samples all K supplied symlinks','calibration':'20 sorted first normal train only for later q95',
 'export':'raw author image score and raw 672 map bilinearly projected to 448 float16; no GT labels or masks read by producer',
 'scope':'VisA12 K1/2/4/8 seeds 0/1/2', 'query_cache':'float32 exact frozen encoder tokens and saliency keyed by input SHA256; normal-only miss/hit parity checked',
 'extractor_sha256':sha(old/'code/src/subspacead/core/extractor.py')}
assert sha(old/'weights/dinov2-g-registers/model.safetensors')==protocol['weight_sha256_expected']
(dest/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
env=os.environ.copy()
env.update({'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONPATH':f'{old}/deps:{old}/code:{old}/code/src','PYTHONUNBUFFERED':'1','SUBSPACE_QUERY_CACHE':str(dest/'query_cache')})
python=str(home/'venvs/aiaa3201-p1p2/bin/python')
classes=['candle'] if smoke_mode else ['candle','capsules','cashew','chewinggum','fryum','pipe_fryum','macaroni1','macaroni2','pcb1','pcb2','pcb3','pcb4']
verified=set()
def checked_link(im,link):
    if im not in verified:
        assert sha(rgb/im)==hashes[im], f'INPUT_HASH {im}'
        verified.add(im)
    link.symlink_to(rgb/im)

records=[]
start=time.monotonic()
for cls in classes:
 for k in ((8,) if args.smoke_k8 else (1,) if args.smoke else m['shots']):
  for seed in ((0,) if smoke_mode else m['seeds']):
   assert time.monotonic()-start<14*86400 and shutil.disk_usage(root).free>15*1024**3
   assert sha(old/'code/src/subspacead/core/extractor.py')==protocol['extractor_sha256'], 'EXTRACTOR_CHANGED'
   cell=m['classes'][cls]['seeds'][str(seed)][str(k)]
   refs=cell['references']
   queries=cell['calibration'][:2] if smoke_mode else cell['calibration']+m['classes'][cls]['test']
   assert len(refs)==k and not set(refs)&set(queries) and len(queries)==len(set(queries))
   key=f'{cls}_s{seed}_k{k}'
   previous=root/'subspace_course/cells'/key
   if (previous/'complete.json').exists():
    prior=json.loads((previous/'complete.json').read_text())
    identity=json.loads((previous/'identity.json').read_text())
    files=sorted(previous.rglob('raw448/q*.npz'))
    assert prior['status']=='SCORES_COMPLETE' and identity['references']==refs and identity['query_ids']==queries
    assert len(files)==len(queries) and [f.stem for f in files]==[f'q{i:05}' for i in range(len(queries))]
    link=dest/'cells'/key;link.parent.mkdir(parents=True,exist_ok=True);link.symlink_to(previous,target_is_directory=True)
    rec={'class':cls,'seed':seed,'k':k,'queries':len(queries),'status':'SCORES_COMPLETE','source':'reused_prior_completed_cell'}
    records.append(rec)
    (dest/'progress.json').write_text(json.dumps({'completed':len(records),'total':144,'last':rec},indent=2)+'\n')
    print('REUSE_COMPLETE',json.dumps(rec),flush=True)
    continue
   dataset=dest/'views'/key
   train=dataset/cls/'train/good';test=dataset/cls/'test/good'
   train.mkdir(parents=True);test.mkdir(parents=True)
   for i,ref in enumerate(refs):checked_link(ref,train/f'r{i:05}.JPG')
   for i,im in enumerate(queries):checked_link(im,test/f'q{i:05}.JPG')
   cell_dir=dest/'cells'/key;cell_dir.mkdir(parents=True)
   (cell_dir/'identity.json').write_text(json.dumps({'class':cls,'seed':seed,'k':k,'references':refs,'query_ids':queries},indent=2)+'\n')
   def command(entry,output):
    return [python,'-u',str(entry),'--dataset_name','visa','--dataset_path',str(dataset),'--categories',cls,
      '--image_res','672','--k_shot',str(k),'--layers=-12,-13,-14,-15,-16,-17,-18',
      '--model_ckpt',str(old/'weights/dinov2-g-registers'),'--aug_count','30','--pca_ev','0.99',
      '--seed',str(seed),'--agg_method','mean','--vis_count','0','--outdir',str(output)]
   def execute(entry,output,log):
    print('START',key,entry.name,flush=True)
    with log.open('w') as f:
     r=subprocess.run(command(entry,output),cwd=old,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3600)
    assert r.returncode==0,(key,entry.name,r.returncode,log)
   execute(patched,cell_dir/'adapted',cell_dir/'adapted.log')
   files=sorted((cell_dir/'adapted').rglob('raw448/q*.npz'))
   assert len(files)==len(queries) and [x.stem for x in files]==[f'q{i:05}' for i in range(len(queries))]
   if smoke_mode:
    import csv,numpy as np
    execute(old/'code/matched_main.py',cell_dir/'author',cell_dir/'author.log')
    files_csv=list((cell_dir/'author').rglob(f'{cls}_scores.csv'));assert len(files_csv)==1
    with files_csv[0].open() as f:author={Path(x['path']).stem:float(x['score']) for x in csv.DictReader(f)}
    deltas=[]
    for f in files:
     with np.load(f,allow_pickle=False) as z:
      a=z['anomaly_map'];score=float(z['score']);assert a.shape==(448,448) and a.dtype==np.float16 and np.isfinite(a).all()
     deltas.append(abs(score-author[f.stem]))
    assert max(deltas)<2e-5,('AUTHOR_SCORE_PARITY',deltas)
    (dest/'smoke_receipt.json').write_text(json.dumps({'status':'PASS','scope':f'candle K{k} seed0, 2 normal calibration queries, same official checkpoint and frozen refs',
      'author_score_abs_deltas':deltas,'max_tolerance':2e-5,'map_shape':[448,448],'note':'score parity only; author maps not compared'},indent=2)+'\n')
   rec={'class':cls,'seed':seed,'k':k,'queries':len(queries),'status':'SCORES_COMPLETE'}
   records.append(rec)
   (cell_dir/'complete.json').write_text(json.dumps(rec,indent=2)+'\n')
   (dest/'progress.json').write_text(json.dumps({'completed':len(records),'total':1 if smoke_mode else 144,'last':rec},indent=2)+'\n')
   print('COMPLETE',json.dumps(rec),flush=True)
(dest/'complete.json').write_text(json.dumps({'status':'SCORES_COMPLETE','manifest_sha256':expected,'cells':records},indent=2)+'\n')
print('ALL_COMPLETE',flush=True)
