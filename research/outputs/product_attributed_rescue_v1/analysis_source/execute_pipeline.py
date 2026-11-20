import datetime,hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
r=Path(__file__).resolve().parent.parent
p=r/'source/protocol.json';conf=json.loads(p.read_text())
def save(name,obj):
 with (r/name).open('x') as f:json.dump(obj,f,indent=2)
try:
 save('launch.json',dict(pid=os.getpid(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),commit=sys.argv[1]))
 with (r/'gpu_before.txt').open('x') as f:subprocess.run(['nvidia-smi'],stdout=f,check=True)
 for stage,cmd in [('prediction',[sys.executable,str(r/'source/product_attributed_rescue.py'),'--protocol',str(p),'--output',str(r/'results')]),('evaluation',[sys.executable,str(r/'source/evaluate_product_attribution.py'),'--protocol',str(p),'--run',str(r/'results')])]:
  with (r/(stage+'.log')).open('x') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 save('pipeline_status.json',dict(status='COMPLETE',utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
except Exception:
 save('pipeline_status.json',dict(status='FAILED',traceback=traceback.format_exc(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
 raise
finally:
 with (r/'gpu_after.txt').open('x') as f:subprocess.run(['nvidia-smi'],stdout=f)
