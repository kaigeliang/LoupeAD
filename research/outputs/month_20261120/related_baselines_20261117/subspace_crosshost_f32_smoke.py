"""Run K1 or K8 normal-only SubspaceAD smoke with unquantized float32 maps."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ap=argparse.ArgumentParser();ap.add_argument('--host',choices=['original','tai'],required=True);ap.add_argument('--k',type=int,choices=[1,8],required=True);args=ap.parse_args()
if args.host=='original':
 home=Path.home();base=home/'projects/related_baselines_setup_20261117/course_runtime';old=home/'runs/subspacead_comparison_20261114'
 source=base/'subspace_cached_main_f32.py';dataset=base/('subspace_course_smoke' if args.k==1 else 'subspace_course_smoke_k8')/f'views/candle_s0_k{args.k}'
 weight=old/'weights/dinov2-g-registers';python=home/'venvs/aiaa3201-p1p2/bin/python'
 pythonpath=f'{old}/deps:{old}/code:{old}/code/src';cwd=old;dest=base/f'subspace_crosshost_f32_k{args.k}'
else:
 base=Path('/mnt/data/kaigeliang/subspace_course_parallel_20261117');hiad=Path('/mnt/data/kaigeliang/hiad_course_20261117')
 source=base/'source/subspace_cached_main_f32.py';dataset=base/f'outputs/smoke_k{args.k}/views/candle_s0_k{args.k}'
 weight=base/'weights/dinov2-g-registers';python=hiad/'.venv/bin/python'
 pythonpath=f'{base}/source/extra_deps:{base}/source/deps:{base}/source/code:{base}/source/code/src:{hiad}/compat_site:{hiad}/extra_site';cwd=base/'source';dest=base/f'outputs/crosshost_f32_k{args.k}'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='7d7e944cbe621af7f594ebcc93d7c4845d228c71d3981a53c99746f1bb952a8a'
if dest.exists():raise RuntimeError(f'Refusing overwrite {dest}')
dest.mkdir(parents=True);cache=dest/'cache';cache.mkdir()
env=os.environ.copy();env.update({'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONPATH':pythonpath,'SUBSPACE_QUERY_CACHE':str(cache),'PYTHONUNBUFFERED':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
if args.host=='tai':env.update({'TMPDIR':str(base/'tmp'),'HF_HOME':str(base/'hf-cache')})
cmd=[str(python),'-u',str(source),'--dataset_name','visa','--dataset_path',str(dataset),'--categories','candle',
 '--image_res','672','--k_shot',str(args.k),'--layers=-12,-13,-14,-15,-16,-17,-18','--model_ckpt',str(weight),
 '--aug_count','30','--pca_ev','0.99','--seed','0','--agg_method','mean','--vis_count','0','--outdir',str(dest/'adapted')]
print('START_F32',args.host,args.k,flush=True)
with (dest/'adapted.log').open('w') as f:r=subprocess.run(cmd,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3600)
assert r.returncode==0,r.returncode
files=sorted((dest/'adapted').rglob('raw448/q*.npz'));assert len(files)==2
(dest/'complete.json').write_text(json.dumps({'status':'SCORES_COMPLETE','host':args.host,'k':args.k,'queries':2,'map_dtype':'float32'},indent=2)+'\n')
print('F32_SMOKE_COMPLETE',args.host,args.k,flush=True)
