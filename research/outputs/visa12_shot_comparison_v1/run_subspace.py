"""Native two-pass PCA; bounded new cells plus sealed K4 reuse."""
from prepare import ROOT,OLD,PRIOR,read,save,sha,verify_preflight
import os,subprocess,time,sys
START=time.monotonic()
def main():
 p=read(ROOT/'protocol.json');pre=verify_preflight();assert pre['protocol_sha256']==sha(ROOT/'protocol.json');records=[]
 for f,h in pre['source_hashes'].items():assert sha(__import__('pathlib').Path(f))==h,f
 env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1',PYTHONPATH=f'{OLD}/deps:{PRIOR}/runtime_code:{PRIOR}/runtime_code/src',CUDA_VISIBLE_DEVICES=p['gpu_uuid'])
 for cell in pre['cells']:
  remaining=p['subspace_wall_seconds']-(time.monotonic()-START);assert remaining>0,'SUBSPACE_WALL_CAP'
  while True:
   free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
   if free>=24576:break
   assert time.monotonic()-START<p['subspace_wall_seconds'],'QUEUE_CAP';print('WAIT_GPU',free,flush=True);time.sleep(30)
  tag=cell['cell'];out=ROOT/'subspace'/f'{tag}.json';assert not out.exists()
  env.update(DUALSCALE_QUERIES=cell['queries'],DUALSCALE_OUTPUT=str(out),CELL_FORWARD_CAP=str(cell['forward_views']))
  runner=ROOT/'subspace_image_only.py';assert sha(runner)==p['code_hashes']['subspace_image_only.py']
  cmd=[sys.executable,'-u',str(runner),'--dataset_name','visa','--dataset_path',str(ROOT/'data'/f"k{cell['k']}"/str(cell['seed'])),'--categories',cell['class_name'],'--image_res','672','--k_shot',str(cell['k']),'--layers=-12,-13,-14,-15,-16,-17,-18','--model_ckpt','weights/dinov2-g-registers','--aug_count','30','--pca_ev','0.99','--seed',str(cell['seed']),'--agg_method','mean','--vis_count','0','--outdir',str(ROOT/'subspace'/tag)]
  print('START',tag,flush=True)
  with (ROOT/'subspace'/f'{tag}.log').open('w') as log:subprocess.run(cmd,cwd=OLD,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(5400,p['subspace_wall_seconds']-(time.monotonic()-START)))
  result=read(out);assert result['forward_views']==cell['forward_views'];assert len(result['rows'])==len(read(__import__('pathlib').Path(cell['queries'])))
  records.append(dict(cell=tag,sha256=sha(out),forward_views=result['forward_views']));save(ROOT/'subspace_progress.json',dict(status='RUNNING',cells=records,elapsed_seconds=time.monotonic()-START))
 assert sum(x['forward_views'] for x in records)==p['subspace_forward_views']
 save(ROOT/'subspace_seal.json',dict(status='SEALED',cells=records+pre['reused_subspace'],new_forward_views=sum(x['forward_views'] for x in records),protocol_sha256=sha(ROOT/'protocol.json'),preflight_sha256=sha(ROOT/'preflight.json'),elapsed_seconds=time.monotonic()-START));print('SUBSPACE_SEALED',flush=True)
if __name__=='__main__':main()
