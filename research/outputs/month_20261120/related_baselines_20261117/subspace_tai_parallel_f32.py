"""TAI SubspaceAD normal-only parity smoke or one of four course shards.

Requires audited prior author-code cache patch, exact checkpoint and data IDs.
Smokes must pass before formal shards. No test labels/masks enter inference.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

base=Path('/mnt/data/kaigeliang/subspace_course_parallel_20261117')
hiad=Path('/mnt/data/kaigeliang/hiad_course_20261117')
sys.path[:0]=[str(base/'source/extra_deps'),str(base/'source/deps'),str(hiad/'compat_site'),str(hiad/'extra_site')]
rgb=hiad/'data';runtime=hiad/'course_runtime';mf=runtime/'course_manifest.json';full=runtime/'full_manifest.json'
expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert sha(mf)==expected and sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c'
weight=base/'weights/dinov2-g-registers'
assert sha(weight/'model.safetensors')=='c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051'
patched=base/'source/subspace_cached_main_f32.py'
assert sha(patched)=='7d7e944cbe621af7f594ebcc93d7c4845d228c71d3981a53c99746f1bb952a8a'
m=json.loads(mf.read_text());hashes={x['image']:x['image_audit']['sha256'] for x in json.loads(full.read_text())['samples']}
ap=argparse.ArgumentParser();group=ap.add_mutually_exclusive_group(required=True)
group.add_argument('--smoke',type=int,choices=[1,8]);group.add_argument('--shard',type=int,choices=range(4));ap.add_argument('--aligned-opencv',action='store_true');args=ap.parse_args()
smoke=args.smoke is not None
assert not smoke, 'Use the dedicated cross-host float32 smoke instead.'
if args.aligned_opencv or not smoke:
 import cv2
 assert cv2.__version__=='4.10.0',('OPENCV_VERSION',cv2.__version__)
if not smoke:
 for k in (1,8):
  rec=base/f'outputs/crosshost_f32_compare_k{k}.json'
  assert rec.exists() and json.loads(rec.read_text())['status']=='PASS',f'SMOKE_K{k}_NOT_PASS'
out=base/'outputs'/((f'smoke_k{args.smoke}_opencv410' if args.aligned_opencv else f'smoke_k{args.smoke}') if smoke else f'shard{args.shard}')
if out.exists():raise RuntimeError(f'Refusing overwrite {out}')
out.mkdir(parents=True)
cache=out/'query_cache';cache.mkdir()
(base/'tmp').mkdir(exist_ok=True)
(base/'hf-cache').mkdir(exist_ok=True)
env=os.environ.copy();env.update({'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
 'PYTHONPATH':f'{base}/source/extra_deps:{base}/source/deps:{base}/source/code:{base}/source/code/src:{hiad}/compat_site:{hiad}/extra_site',
 'SUBSPACE_QUERY_CACHE':str(cache),'PYTHONUNBUFFERED':'1','TMPDIR':str(base/'tmp'),'HF_HOME':str(base/'hf-cache'),
 'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
python=str(hiad/'.venv/bin/python')
classes=[['candle','capsules','cashew'],['chewinggum','fryum','pipe_fryum'],['macaroni1','macaroni2','pcb1'],['pcb2','pcb3','pcb4']]
chosen=['candle'] if smoke else classes[args.shard]
protocol={'status':'FROZEN_BEFORE_SCORING','manifest_sha256':expected,'controller_sha256':sha(Path(__file__)),
 'author_commit':'ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7','cached_main_sha256':sha(patched),
 'model_sha256':sha(weight/'model.safetensors'),'device':os.environ.get('CUDA_VISIBLE_DEVICES','unbound'),
 'query_cache':'float32 tokens keyed by source image SHA256','configuration':'DINOv2-G registers 672, 7 layers mean, 30 rotations, PCA 0.99',
 'output':'label-free raw image score and 448 float32 map projected from author 672','classes':chosen,'smoke':smoke}
(out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
verified=set();records=[];start=time.monotonic()
def link(im,p):
 if im not in verified:
  assert sha(rgb/im)==hashes[im],f'INPUT_HASH {im}'
  verified.add(im)
 p.symlink_to(rgb/im)
for cls in chosen:
 for k in ([args.smoke] if smoke else m['shots']):
  for seed in ([0] if smoke else m['seeds']):
   assert time.monotonic()-start<14*86400 and shutil.disk_usage(base).free>100*1024**3
   cell=m['classes'][cls]['seeds'][str(seed)][str(k)];refs=cell['references']
   queries=cell['calibration'][:2] if smoke else cell['calibration']+m['classes'][cls]['test']
   assert len(refs)==k and not set(refs)&set(queries) and len(queries)==len(set(queries))
   key=f'{cls}_s{seed}_k{k}';dataset=out/'views'/key
   train=dataset/cls/'train/good';test=dataset/cls/'test/good';train.mkdir(parents=True);test.mkdir(parents=True)
   for i,im in enumerate(refs):link(im,train/f'r{i:05}.JPG')
   for i,im in enumerate(queries):link(im,test/f'q{i:05}.JPG')
   d=out/'cells'/key;d.mkdir(parents=True)
   (d/'identity.json').write_text(json.dumps({'class':cls,'seed':seed,'k':k,'references':refs,'query_ids':queries},indent=2)+'\n')
   cmd=[python,'-u',str(patched),'--dataset_name','visa','--dataset_path',str(dataset),'--categories',cls,
    '--image_res','672','--k_shot',str(k),'--layers=-12,-13,-14,-15,-16,-17,-18','--model_ckpt',str(weight),
    '--aug_count','30','--pca_ev','0.99','--seed',str(seed),'--agg_method','mean','--vis_count','0','--outdir',str(d/'adapted')]
   print('START',key,flush=True)
   with (d/'adapted.log').open('w') as f:r=subprocess.run(cmd,cwd=base/'source',env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3600)
   assert r.returncode==0,(key,r.returncode)
   files=sorted((d/'adapted').rglob('raw448/q*.npz'))
   assert len(files)==len(queries) and [p.stem for p in files]==[f'q{i:05}' for i in range(len(queries))]
   if smoke:
    import numpy as np
    reference=sorted((base/f'source/ref_k{k}').glob('q*.npz'));assert len(reference)==len(files)==2
    differences=[]
    for f,prior in zip(files,reference):
     assert f.stem==prior.stem
     with np.load(f,allow_pickle=False) as a,np.load(prior,allow_pickle=False) as b:
      ds=abs(float(a['score'])-float(b['score']));dm=float(np.max(np.abs(a['anomaly_map'].astype(np.float32)-b['anomaly_map'].astype(np.float32))))
      assert ds<2e-5 and dm<.001,(k,f.stem,ds,dm)
      differences.append({'image':f.stem,'score_abs':ds,'map_abs':dm})
    (out/'receipt.json').write_text(json.dumps({'status':'PASS','scope':f'candle K{k} seed0, 2 normal calibration images; TAI vs original server','results':differences,'score_tolerance':2e-5,'map_tolerance':.001},indent=2)+'\n')
   rec={'class':cls,'seed':seed,'k':k,'queries':len(queries),'status':'SCORES_COMPLETE'};records.append(rec)
   (d/'complete.json').write_text(json.dumps(rec,indent=2)+'\n')
   (out/'progress.json').write_text(json.dumps({'completed':len(records),'total':1 if smoke else 36,'last':rec},indent=2)+'\n')
   print('COMPLETE',json.dumps(rec),flush=True)
(out/'complete.json').write_text(json.dumps({'status':'SCORES_COMPLETE','manifest_sha256':expected,'cells':records},indent=2)+'\n')
print('SHARD_COMPLETE',flush=True)
