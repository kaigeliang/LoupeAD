"""Durable serial authorized P1/P2 pipeline; stage failures never auto-retry."""
import argparse, fcntl, json, os, signal, subprocess, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.visa12_baselines.common import RUN,OUT,PROTOCOL,MANIFEST,protocol,read,save,sha


def utc():return datetime.now(timezone.utc).isoformat()
def gpu_snapshot():
    def query(args):return subprocess.check_output(['nvidia-smi',*args],text=True).strip()
    return {'gpu':query(['--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader']),
            'compute_pids':query(['--query-compute-apps=pid','--format=csv,noheader,nounits'])}


def completion_stages(python, legacy, attempt_id):
    # Each invocation re-audits current bytes; failed and successful prior
    # audits remain immutable, including when only aggregation failed.
    audit_out = OUT/'reuse_audits'/attempt_id
    return [('audit_old6',[python,'scripts/visa12/reuse_audit.py','--legacy-root',str(legacy),'--out',str(audit_out),'--recompute-pixels'],False),
            ('aggregate',[python,'scripts/visa12/aggregate.py','--reuse-receipt',str(audit_out/'reuse_receipt.json')],False)]


def freeze_scores(receipt):
    count=sum(1 for _ in (RUN/'predictions').glob('*/*/*.json'))
    if count!=52258:raise RuntimeError(f'Incomplete score export: {count}/52258')
    save(OUT/'score_freeze.json',dict(status='ALL_SCORES_EXPORTED',predictions=count,utc=utc(),source_commit=receipt['source_commit'],identity_sha256=read(RUN/'run_identity.json')['identity_sha256'],protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--legacy-root',type=Path,required=True);args=parser.parse_args()
    p,m=protocol();RUN.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    lock=(RUN/'pipeline.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lock=open('/tmp/aiaa3201-'+p['resources']['gpu_uuid']+'.lock','a');fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    snapshot=gpu_snapshot()
    if snapshot['compute_pids']:raise RuntimeError('GPU already has compute processes; not starting another job')
    if p['resources']['gpu_uuid'] not in snapshot['gpu']:raise RuntimeError('Authorized GPU missing')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES=p['resources']['gpu_uuid'],
             OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='6',XFORMERS_DISABLED='1',PYTHONUNBUFFERED='1')
    python=sys.executable;runner=[python,'scripts/visa12/run_baselines.py'];legacy=args.legacy_root.resolve()
    stages=[('prepare',[python,'scripts/visa12/prepare.py','--archive',str(legacy/'data/downloads/VisA_20220922.tar')],False),
            ('rgb',runner+['rgb'],False)]
    for method,track in [('ad','common448'),('ad','native_ad448'),('ac','common448'),('ac','native_ac518')]:
        stages.append((method+'_'+track+'_normal_parity',runner+[method,'--track',track,'--normal-only'],True))
    stages += [('template',runner+['template'],False),('ae',runner+['ae'],True)]
    for method,track in [('ad','common448'),('ad','native_ad448'),('ac','common448'),('ac','native_ac518')]:
        stages.append((method+'_'+track,runner+[method,'--track',track],True))
    attempt_id=uuid.uuid4().hex
    stages += [('evaluate_new6',[python,'scripts/visa12/evaluate.py'],False)]
    stages += completion_stages(python,legacy,attempt_id)
    attempt_dir=OUT/'pipeline_attempts'/attempt_id
    attempt_dir.mkdir(parents=True)
    previous=OUT/'execution_receipt.json'
    if previous.exists():
        (attempt_dir/'previous_execution_receipt.json').write_bytes(previous.read_bytes())
    receipt=dict(evidence_id='V12B-RUN-001',evidence_type='OUR_EXPERIMENT',verification_status='UNVERIFIED',
                 status='RUNNING',started_utc=utc(),pid=os.getpid(),python=python,attempt_id=attempt_id,
                 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),
                 protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),gpu_before=snapshot,
                 expected_class_configurations=174,expected_prediction_records=52258,stages=[],
                 authorization='User confirmed review complete and instructed start; P1/P2 new-six only',
                 raw_directory=str(RUN),gpu_stage_wall_seconds=0,resource_monitor_log=str(RUN/'resources.jsonl'))
    def publish():
        save(attempt_dir/'execution_receipt.json',receipt)
        save(OUT/'execution_receipt.json',receipt)
    publish();child=None
    def stop(signum,frame):
        if child and child.poll() is None:child.terminate()
        raise RuntimeError('Pipeline interrupted by signal '+str(signum))
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    try:
        for name,command,is_gpu in stages:
            # Every stage is resumable through immutable identity checks; no blind skipping.
            if name=='evaluate_new6':
                freeze_scores(receipt)
            stage=dict(name=name,command=command,gpu=is_gpu,started_utc=utc(),status='RUNNING',log=str(RUN/'logs'/f'{name}.log'))
            receipt['stages'].append(stage);receipt['active_stage']=name;publish()
            log=Path(stage['log']);log.parent.mkdir(parents=True,exist_ok=True);start=time.monotonic()
            with log.open('a') as stream:
                stream.write('\nSTART '+utc()+'\n');stream.flush()
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
                stage['pid']=child.pid;publish();next_snapshot=0
                while child.poll() is None:
                    if time.monotonic()>=next_snapshot:
                        try:
                            with (RUN/'resources.jsonl').open('a') as resource:
                                resource.write(json.dumps(dict(utc=utc(),stage=name,**gpu_snapshot()))+'\n')
                        except subprocess.SubprocessError:pass
                        next_snapshot=time.monotonic()+30
                    time.sleep(2)
                stage.update(exit_code=child.returncode,elapsed_seconds=time.monotonic()-start,finished_utc=utc(),status='COMPLETE' if child.returncode==0 else 'FAILED')
                if is_gpu:receipt['gpu_stage_wall_seconds']+=stage['elapsed_seconds']
                publish()
                if child.returncode:raise RuntimeError(f'Stage {name} failed with exit {child.returncode}; no automatic retry')
        receipt.update(status='BASELINE_MATRIX_EVALUATED',verification_status='VERIFIED',finished_utc=utc(),
                       report_readiness='Separate isolated efficiency, pixel oracle/monotonicity validation and qualitative review remain; not report-ready by this receipt alone')
        publish()
    except BaseException as error:
        receipt.update(status='STOPPED_ON_ERROR',verification_status='BLOCKED',error_type=type(error).__name__,error=str(error),finished_utc=utc(),automatic_retry=False)
        publish();raise

if __name__=='__main__':main()
