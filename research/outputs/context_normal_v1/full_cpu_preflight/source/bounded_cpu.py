"""One-off resource monitor for our newly spawned CPU-only child process."""
import argparse,json,os,resource,signal,subprocess,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--seconds',type=int,required=True);p.add_argument('--rss-gib',type=int,required=True);p.add_argument('--as-gib',type=int,required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
out=Path(a.out);out.mkdir();env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
def limits():
 os.nice(10);resource.setrlimit(resource.RLIMIT_AS,(a.as_gib*1024**3,)*2)
start=time.monotonic();samples=[];violation=None
with (out/'command.log').open('x') as log:
 child=subprocess.Popen(a.command,stdout=log,stderr=subprocess.STDOUT,env=env,preexec_fn=limits,start_new_session=True)
 launch=dict(pid=child.pid,uid=os.getuid(),command=a.command,start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),max_seconds=a.seconds,max_rss_bytes=a.rss_gib*1024**3,max_address_bytes=a.as_gib*1024**3,threads=1,nice=10,CUDA_VISIBLE_DEVICES='')
 (out/'launch.json').write_text(json.dumps(launch,indent=2)+'\n')
 while child.poll() is None:
  try:
   fields={l.split(':',1)[0]:l.split(':',1)[1].strip() for l in Path(f'/proc/{child.pid}/status').read_text().splitlines() if ':' in l}
   rss=int(fields.get('VmRSS','0 kB').split()[0])*1024;threads=int(fields['Threads']);elapsed=time.monotonic()-start
   samples.append(dict(seconds=elapsed,rss_bytes=rss,threads=threads))
   if rss>a.rss_gib*1024**3 or threads>1 or elapsed>a.seconds:
    violation=dict(rss_bytes=rss,threads=threads,seconds=elapsed);os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
    break
  except FileNotFoundError:pass
  time.sleep(.25)
 code=child.wait()
r=dict(status='PASS_RESOURCE_BOUND' if code==0 and violation is None else 'FAILED_PRESERVED',exit_code=code,seconds=time.monotonic()-start,peak_sampled_rss_bytes=max((x['rss_bytes'] for x in samples),default=0),max_observed_threads=max((x['threads'] for x in samples),default=0),violation=violation,samples=samples)
(out/'resource_receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items() if k!='samples'}),flush=True)
raise SystemExit(0 if r['status']=='PASS_RESOURCE_BOUND' else 1)
