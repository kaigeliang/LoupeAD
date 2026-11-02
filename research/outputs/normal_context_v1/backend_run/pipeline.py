import datetime,hashlib,json,os,subprocess,sys,time
from pathlib import Path
run=Path(sys.argv[1]); py=sys.executable; src=run/'source'; proto=run/'protocol.json'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
protocol=json.loads(proto.read_text())
assert protocol['status']=='FROZEN'
for n,h in protocol['code_sha256'].items(): assert sha(src/n)==h,n
stages=[
 ('encoder_selftest',[py,str(src/'test_normal_context_encoder.py')],120),
 ('evaluator_selftest',[py,str(src/'evaluate_normal_context.py'),'--selftest'],120),
 ('auditor_selftest',[py,str(src/'audit_normal_context.py'),'--selftest'],120),
 ('prepare',[py,'-u',str(src/'run_normal_context_backend.py'),'prepare','--protocol',str(proto),'--run',str(run)],600),
 ('infer',[py,'-u',str(src/'run_normal_context_backend.py'),'infer','--protocol',str(proto),'--run',str(run)],3700),
 ('audit_predictions',[py,'-u',str(src/'audit_normal_context.py'),'--run-root',str(run),'--output',str(run/'audit_predictions'),'--stage','predictions'],1250),
 ('benchmark',[py,'-u',str(src/'run_normal_context_backend.py'),'benchmark','--protocol',str(proto),'--run',str(run)],1000),
 ('evaluate',[py,'-u',str(src/'evaluate_normal_context.py'),'--run-root',str(run),'--protocol',str(proto),'--output',str(run/'evaluation')],3700),
 ('audit_metrics',[py,'-u',str(src/'audit_normal_context.py'),'--run-root',str(run),'--output',str(run/'audit_metrics'),'--stage','metrics'],1250)]
start=time.monotonic(); receipt={'status':'RUNNING','pid':os.getpid(),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol_sha256':sha(proto),'pipeline_sha256':sha(Path(__file__)),'freeze_commit':'cf618db2bd038b55c1bba141be205d22c9e6c8d4','stages':[]}
def update(): (run/'pipeline_status.json').write_text(json.dumps(receipt,indent=2)+'\n')
update()
for name,cmd,limit in stages:
 receipt['active_stage']=name;update();print(json.dumps({'stage':name,'status':'START'}),flush=True)
 t=time.monotonic(); error=None
 try:
  with (run/(name+'.log')).open('x') as f:
   completed=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=limit,env={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'})
  code=completed.returncode
 except Exception as exc: code=124;error=repr(exc)
 receipt['stages'].append({'stage':name,'exit_code':code,'seconds':time.monotonic()-t,'error':error,'command':cmd,'log_sha256':sha(run/(name+'.log')) if (run/(name+'.log')).exists() else None})
 update();print(json.dumps(receipt['stages'][-1]),flush=True)
 if code: receipt['status']='FAILED';break
else: receipt['status']='COMPLETE'
receipt['elapsed_seconds']=time.monotonic()-start;receipt['completed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();receipt.pop('active_stage',None);update()
sys.exit(0 if receipt['status']=='COMPLETE' else 1)
