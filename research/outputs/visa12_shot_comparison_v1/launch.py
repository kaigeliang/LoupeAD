"""One-time bounded CPU-preparation gate for the reviewed GPU controller."""
from pathlib import Path
import json,time,subprocess,sys,os,hashlib
ROOT=Path(__file__).resolve().parent
START=time.monotonic()
def save(name,x):(ROOT/name).write_text(json.dumps(x,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
try:
 p=json.loads((ROOT/'protocol.json').read_text());review=json.loads((ROOT/'independent_prelaunch_review.json').read_text())
 assert review['status']=='PASS' and review['protocol_sha256']==sha(ROOT/'protocol.json')
 save('launch_status.json',dict(status='WAIT_CPU_PREFLIGHT',elapsed_seconds=0))
 while not (ROOT/'preflight_seal.json').exists():
  assert time.monotonic()-START<3600,'CPU_PREPARATION_TIMEOUT'
  try:os.kill(int(sys.argv[1]),0)
  except ProcessLookupError:raise RuntimeError('CPU_PREPARATION_STOPPED_WITHOUT_SEAL')
  time.sleep(10)
 pre=json.loads((ROOT/'preflight_seal.json').read_text());assert pre['protocol_sha256']==sha(ROOT/'protocol.json') and pre['preflight_sha256']==sha(ROOT/'preflight.json')
 assert sha(ROOT/'controller.py')==p['code_hashes']['controller.py']
 save('launch_status.json',dict(status='CONTROLLER_STARTED',preflight_sha256=pre['preflight_sha256'],elapsed_seconds=time.monotonic()-START))
 subprocess.run([sys.executable,'-u',str(ROOT/'controller.py')],cwd=ROOT,check=True,timeout=p['total_wall_seconds'])
 save('launch_status.json',dict(status='COMPLETE_REVIEW_REQUIRED',elapsed_seconds=time.monotonic()-START))
except Exception as e:
 save('launch_status.json',dict(status='STOPPED_REVIEW_REQUIRED',error=repr(e),elapsed_seconds=time.monotonic()-START));raise
