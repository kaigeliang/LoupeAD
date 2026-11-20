import pathlib,subprocess,os,time,json,datetime
root=pathlib.Path.home()/'runs/subspacead_comparison_20261114';os.chdir(root)
manifest=json.load(open('manifest.json')); env=os.environ.copy();env.update({'OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONPATH':'deps:code:code/src','PYTHONUNBUFFERED':'1'})
records=[]
for seed in (17,29,43):
 for cat in sorted(manifest['classes']):
  original=f'full_{cat}_seed{seed}'
  if list(pathlib.Path(original).rglob('benchmark_results.csv')) and list(pathlib.Path(original).rglob(f'{cat}_scores.csv')):
   print(f'SKIP_COMPLETE {cat} seed={seed}',flush=True);continue
  out=original if not pathlib.Path(original).exists() else original+'_retry1'
  if pathlib.Path(out).exists():raise SystemExit(f'STOP: output already exists: {out}')
  log=pathlib.Path(out+'.log');
  while True:
   r=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
   try: free=int(r.stdout.splitlines()[0].strip())
   except Exception: free=0
   if free>=32000:break
   print(f'WAIT_GPU {cat} seed={seed} free_mib={free}',flush=True);time.sleep(60)
  cmd=[str(pathlib.Path.home()/'venvs/aiaa3201-p1p2/bin/python'),'-u','code/matched_main.py','--dataset_name','visa','--dataset_path',f'data/matched/{seed}','--categories',cat,'--image_res','672','--k_shot','4','--layers=-12,-13,-14,-15,-16,-17,-18','--model_ckpt','weights/dinov2-g-registers','--aug_count','30','--pca_ev','0.99','--seed',str(seed),'--agg_method','mean','--vis_count','0','--outdir',out]
  print(f'START {datetime.datetime.now().isoformat()} {cat} seed={seed}',flush=True)
  with log.open('w') as f:
   try:r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=3600); rc=r.returncode
   except subprocess.TimeoutExpired:rc=124
  files=list(pathlib.Path(out).rglob('benchmark_results.csv'));scores=list(pathlib.Path(out).rglob(f'{cat}_scores.csv'))
  rec={'category':cat,'seed':seed,'returncode':rc,'metrics':len(files),'score_files':len(scores)};records.append(rec);pathlib.Path('controller_resume_receipt.json').write_text(json.dumps(records,indent=2))
  print(f'END {datetime.datetime.now().isoformat()} {rec}',flush=True)
  if rc!=0 or len(files)!=1 or len(scores)!=1:raise SystemExit('STOP: missing output or nonzero exit')
print('ALL_COMPLETE',flush=True)
