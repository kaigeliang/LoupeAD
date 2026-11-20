#!/usr/bin/env python3
"""Temporary launcher: python phase_launch_monitor.py OUTDIR SECONDS -- command args..."""
import datetime, json, os, pathlib, signal, subprocess, sys, time
out=pathlib.Path(sys.argv[1]); limit=float(sys.argv[2]); assert sys.argv[3]=='--' and sys.argv[4:]
out.mkdir(parents=True,exist_ok=False)
def sample():
 def query(args):
  try: return subprocess.run(args, capture_output=True,text=True,timeout=5).stdout.strip()
  except Exception as e: return 'ERROR: '+repr(e)
 return {'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu':query(['nvidia-smi','--query-gpu=uuid,memory.used,memory.total,utilization.gpu','--format=csv,noheader']),'processes':query(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'])}
pre=sample(); start=time.monotonic()
with (out/'stdout.log').open('w') as log, (out/'resources.jsonl').open('w') as resources:
 proc=subprocess.Popen(sys.argv[4:],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 (out/'launch.json').write_text(json.dumps({'pid':proc.pid,'pgid':proc.pid,'command':sys.argv[4:],'hard_wall_seconds':limit,'preflight':pre},indent=2))
 timeout=False
 while proc.poll() is None:
  rec=sample();rec['elapsed_seconds']=time.monotonic()-start;resources.write(json.dumps(rec)+'\n');resources.flush()
  if time.monotonic()-start>=limit:
   timeout=True
   try: os.killpg(proc.pid,signal.SIGTERM)
   except ProcessLookupError: pass
   try: proc.wait(timeout=10)
   except subprocess.TimeoutExpired:
    try: os.killpg(proc.pid,signal.SIGKILL)
    except ProcessLookupError: pass
   break
  time.sleep(min(10,max(0.1,limit-(time.monotonic()-start))))
 rc=proc.wait(); final=sample(); (out/'execution.json').write_text(json.dumps({'returncode':rc,'timed_out':timeout,'elapsed_seconds':time.monotonic()-start,'postflight':final},indent=2))
sys.exit(124 if timeout else rc)
