"""One-shot bounded execution receipt; source and science protocol already frozen."""
from pathlib import Path
import os, json, subprocess, time, hashlib, datetime
R=Path('/data/disk1/home/kgliang033/runs/mixed_patch_content_v1_20261030')
S=R/'source'
P=Path('/data/disk1/home/kgliang033/projects/aiaa3201')
E='/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python'
O=S/'research/outputs/mixed_patch_content_v1'
F='/data/disk1/home/kgliang033/runs/reference_full_cohort_v1_20261030/reconstructed/case_bundle.json'
T='/data/disk1/home/kgliang033/runs/reference_token_causality_v1_20261030/extracted/case_bundle.json'
def save(name, value):
    with (R/name).open('x') as h: json.dump(value,h,indent=2); h.write('\n')
def snap():
    return subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip()
common=['--source-root',str(S),'--project-root',str(P),'--protocol',str(O/'protocol.json'),'--geometry',str(O/'preflight/geometry.json'),'--preflight',str(O/'preflight/preflight.json'),'--bundle',F,'--token-bundle',T,'--feature-manifest',str(S/'research/outputs/reference_token_causality_v1/feature_manifest.json'),'--device','cuda:0']
commands=[('production',[E,'-u',str(S/'scripts/research/probe_patch_content.py'),'--execute',*common,'--out',str(R/'production')]),('independent_evaluation',[E,'-u',str(S/'scripts/research/audit_patch_content.py'),*common,'--producer-bundle',str(R/'production/patch_bundle.json'),'--out',str(R/'independent_evaluation')])]
env=os.environ.copy()
env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',XFORMERS_DISABLED='1',CUDA_VISIBLE_DEVICES='GPU-33996de9-eec4-e94b-5ce9-97e14150f401')
before=snap(); assert 'GPU-33996de9-eec4-e94b-5ce9-97e14150f401' in before
save('launch.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pid=os.getpid(),source_commit='432cfb963027c3a115a037950bc5a04089116e58',protocol_sha256=hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest(),archive_sha256=hashlib.sha256((R/'source.tar.gz').read_bytes()).hexdigest(),launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),gpu_before=before,other_process=subprocess.check_output(['ps','-p','1165478','-o','user=,pid=,args='],text=True).strip(),commands=commands,timeout_seconds_per_stage=600,cwd=str(P),python=E))
results=[]
try:
    for name,command in commands:
        start=time.monotonic()
        with (R/(name+'.log')).open('x') as log:
            try:
                result=subprocess.run(command,cwd=P,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=600)
                result=dict(stage=name,returncode=result.returncode,elapsed_seconds=time.monotonic()-start)
            except subprocess.TimeoutExpired:
                result=dict(stage=name,returncode=124,elapsed_seconds=time.monotonic()-start,timeout=True)
        results.append(result); save(name+'_completion.json',result)
        print(json.dumps(result),flush=True)
        if result['returncode'] != 0: break
finally:
    save('completion.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),status='PASS' if len(results)==2 and all(x['returncode']==0 for x in results) else 'FAILED',stages=results,gpu_after=snap()))
