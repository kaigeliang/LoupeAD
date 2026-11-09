import hashlib,json,os,subprocess,sys,time
from pathlib import Path
root=Path('/data/disk1/home/kgliang033/projects/retrieval-evidence-implementation-20261109-cpu01')
out=Path('/data/disk1/home/kgliang033/runs/retrieval_evidence_implementation_cpu_20261109/attempt01')
out.mkdir(parents=True,exist_ok=False)
started=time.monotonic();stages=[]
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='6',MKL_NUM_THREADS='6',NUMEXPR_NUM_THREADS='6')
commands=[('unittest',['-m','unittest','scripts.retrieval_evidence.test_core','-v']),('metadata',['-m','scripts.retrieval_evidence','metadata','--output',str(out/'auxiliary_candidates.json')]),('official_cached_identity',['-m','scripts.retrieval_evidence.qualify','--output',str(out/'official_identity')])]
for name,args in commands:
    remaining=1800-(time.monotonic()-started)
    t=time.monotonic()
    try:
        with (out/(name+'.log')).open('x') as stream:
            p=subprocess.run([sys.executable,*args],cwd=root,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=max(.1,remaining))
        rc=p.returncode
    except subprocess.TimeoutExpired:
        rc=124
    stages.append(dict(name=name,returncode=rc,elapsed_seconds=time.monotonic()-t))
    print(name,rc,round(stages[-1]['elapsed_seconds'],3),flush=True)
    if rc:break
c=root/'research/outputs/retrieval_evidence_implementation_v1/implementation_contract.json'
r=dict(status='PASS' if len(stages)==3 and all(x['returncode']==0 for x in stages) else 'STOPPED',stages=stages,elapsed_seconds=time.monotonic()-started,source=str(root),output=str(out),interpreter=sys.executable,contract_sha256=hashlib.sha256(c.read_bytes()).hexdigest(),driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),CPU_cap_seconds=1800,encoder_calls=0,optimizer_updates=0,GPU_calls=0,new_RGB_or_GT_decodes=0)
(out/'cpu_workflow_receipt.json').write_text(json.dumps(r,indent=2)+'\n')
sys.exit(0 if r['status']=='PASS' else 1)
