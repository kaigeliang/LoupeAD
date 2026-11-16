"""Bounded structural run and completion-time matched comparison; no GPU retries."""
from pathlib import Path
import subprocess,os,time,json,sys
ROOT=Path(__file__).resolve().parent;os.chdir(ROOT)
SUB=Path.home()/'runs/hifusion_dualscale_memory_20261116'
started=time.monotonic();env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='GPU-33996de9-eec4-e94b-5ce9-97e14150f401';env['PYTHONUNBUFFERED']='1'
def remaining():
 value=21600-(time.monotonic()-started);assert value>0,'TOTAL_WALL_CAP';return value
def status(state,**kw):(ROOT/'controller_status.json').write_text(json.dumps({'status':state,'elapsed_seconds':time.monotonic()-started,**kw},indent=2)+'\n')
try:
 while True:
  free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
  if free>=10240:break
  assert time.monotonic()-started<21600,'QUEUE_CAP';status('WAIT_GPU',free_mib=free);time.sleep(min(30,remaining()))
 status('PRODUCING')
 with (ROOT/'produce.log').open('w') as log:subprocess.run([sys.executable,'-u','produce.py'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(14460,remaining()))
 subprocess.run([sys.executable,'evaluate.py'],check=True,timeout=remaining());status('CANDIDATE_COMPLETE_SUBSPACE_PENDING')
 while json.loads((ROOT/'results.json').read_text())['status']!='COMPLETE':
  assert time.monotonic()-started<21600,'SUBSPACE_WAIT_CAP'
  if (SUB/'failure.json').exists():raise RuntimeError('SUBSPACE_FAILURE_REQUIRES_REVIEW')
  if (SUB/'run.log').exists():
   tail=(SUB/'run.log').read_text()[-10000:]
   if 'EXIT_CODE=' in tail and not tail.rstrip().endswith('EXIT_CODE=0'):raise RuntimeError('SUBSPACE_EXIT_REQUIRES_REVIEW')
  receipt=SUB/'subspace/controller_receipt.json'
  if receipt.exists() and json.loads(receipt.read_text()).get('status')=='COMPLETE':
   subprocess.run([sys.executable,'evaluate.py'],check=True,timeout=remaining())
   if json.loads((ROOT/'results.json').read_text())['status']!='COMPLETE':time.sleep(min(30,remaining()))
  else:time.sleep(min(30,remaining()))
 remaining();status('COMPLETE_REVIEW_REQUIRED')
except Exception as e:status('STOPPED_REVIEW_REQUIRED',error=repr(e));raise
