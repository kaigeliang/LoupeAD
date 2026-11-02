import subprocess,sys,time,json,datetime,hashlib,os
from pathlib import Path
s=Path(__file__).parent
p=json.loads((s/'protocol.json').read_text())
t=time.monotonic()
with (s/'run.log').open('x') as f:
 try:
  r=subprocess.run([sys.executable,'-u',str(s/'diagnose_normal_context.py'),'--protocol',str(s/'protocol.json'),'--output',p['output_root']],stdout=f,stderr=subprocess.STDOUT,timeout=330,env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2','XFORMERS_DISABLED':'1'})
  code=r.returncode;error=None
 except Exception as exc:code=124;error=repr(exc)
with (s/'process_receipt.json').open('x') as f:json.dump({'status':'COMPLETE' if code==0 else 'FAILED','exit_code':code,'error':error,'seconds':time.monotonic()-t,'completed_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'log_sha256':hashlib.sha256((s/'run.log').read_bytes()).hexdigest()},f,indent=2)
sys.exit(code)
