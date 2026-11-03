import json, os, subprocess, time, traceback
from pathlib import Path
root=Path(__file__).parent
p=json.loads((root/'protocol.json').read_text())
python='/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python'
start=time.monotonic()
state={'status':'RUNNING','freeze_commit':'728124e','stages':[],'pid':os.getpid()}
def save(): (root/'pipeline_status.json').write_text(json.dumps(state,indent=2))
save()
try:
 for name in ['profile_progressive_baseline.py','run_progressive_decision.py']:
  remaining=p['global_process_seconds']-(time.monotonic()-start)
  assert remaining>0
  with (root/(name+'.log')).open('x') as log:
   then=time.monotonic()
   result=subprocess.run([python,str(root/'source'/name),'--protocol',str(root/'protocol.json'),'--run',str(root)],stdout=log,stderr=subprocess.STDOUT,timeout=remaining,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
  state['stages'].append({'script':name,'returncode':result.returncode,'seconds':time.monotonic()-then});save()
  assert result.returncode==0
 state['status']='COMPLETE'
except Exception as exc:
 state['status']='FAILED_PRESERVED';state['error']=repr(exc);state['traceback']=traceback.format_exc()
finally:
 state['seconds']=time.monotonic()-start
 state['gpu_after']=subprocess.run(['nvidia-smi','--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout
 save()
