"""Sequential bounded runners, durable status, no automatic retries."""
from prepare import ROOT,read,save,sha
import subprocess,sys,time,os
START=time.monotonic()
def status(state,**kw):save(ROOT/'controller_status.json',dict(status=state,elapsed_seconds=time.monotonic()-START,**kw))
def main():
 p=read(ROOT/'protocol.json');env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=p['gpu_uuid'],PYTHONUNBUFFERED='1')
 for script,cap,state in [('produce.py',p['small_wall_seconds']+120,'SMALL_RUNNING'),('run_subspace.py',p['subspace_wall_seconds']+120,'SUBSPACE_RUNNING'),('evaluate.py',3600,'EVALUATING')]:
  if script=='produce.py':
   while True:
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if free>=10240:break
    assert time.monotonic()-START<7200,'QUEUE_CAP';status('WAIT_GPU',free_mib=free);time.sleep(30)
  assert time.monotonic()-START+cap<p['total_wall_seconds'],'TOTAL_BUDGET'
  assert sha(ROOT/script)==p['code_hashes'][script]
  status(state)
  with (ROOT/(script.replace('.py','.log'))).open('w') as log:subprocess.run([sys.executable,'-u',str(ROOT/script)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=cap)
  assert sum(f.stat().st_size for f in ROOT.rglob('*') if f.is_file() and not f.is_symlink())<p['disk_cap_bytes'],'DISK_CAP'
 status('COMPLETE_REVIEW_REQUIRED')
if __name__=='__main__':
 try:main()
 except Exception as e:status('STOPPED_REVIEW_REQUIRED',error=repr(e));raise
