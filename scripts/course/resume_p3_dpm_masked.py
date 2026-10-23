"""Switch exact scheduling only after a completed, hashed configuration."""
import sys,os,time,signal,subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.common import read,save,sha
OUT=ROOT/'research/outputs/course_p3_dpm_v1';WORK=ROOT/'runs/course_p3_dpm_v1'

def main():
    os.chdir(ROOT);pid=int(sys.argv[1]);before=read(OUT/'masked_backend_preflight.json')
    assert before['status']=='PASS'
    receipt=OUT/'training/candle_17.json'
    while not receipt.exists():
        os.kill(pid,0);time.sleep(.25)
    recorded=read(receipt);checkpoint=WORK/'models/candle_17.pt'
    assert sha(checkpoint)==recorded['checkpoint_sha256']
    # The next configuration's teacher and identity checks precede any gradient.
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
    assert b'scripts/course/train_p3_dpm.py\x00train' in cmd
    os.kill(pid,signal.SIGTERM)
    start=time.time()
    while not (WORK/'s0_exit.json').exists():
        if time.time()-start>60:raise RuntimeError('Original pipeline did not exit')
        time.sleep(.25)
    old=read(WORK/'s0_exit.json');assert old['stage']=='training' and old['exit_code']!=0
    save(OUT/'original_pipeline_exit.json',old)
    # Preserve evidence that no next configuration update was logged or saved.
    log=(WORK/'logs/train.log').read_text()
    starts=[json.loads(s) for s in log.splitlines() if s.startswith('{')]
    assert not any(r.get('stage')=='TRAIN' and (r['class_name'],r['seed'])!=('candle',17) for r in starts)
    save(OUT/'scheduling_resume.json',dict(status='RESUMED_AT_COMPLETED_CONFIGURATION',
         checkpoint_sha256=sha(checkpoint),old_pid=pid,original_exit=old,
         backend_sha256=sha(ROOT/'scripts/course/dpm_masked_backend.py'),
         preflight_sha256=sha(OUT/'masked_backend_preflight.json'),
         completed_configs_preserved=['candle_17'],discarded_gradient_updates=0,
         reason='Omit exactly zero fixed-mask query terms; FP32 full banks and all update budgets unchanged',
         created_unix=time.time()))
    for stage,fn in [('training','train'),('s0_evaluation','evaluate_s0')]:
        path=WORK/'logs'/('train_masked.log' if fn=='train' else 's0_evaluation.log')
        with path.open('w') as out:
            result=subprocess.run([sys.executable,'-u','scripts/course/dpm_masked_backend.py',fn],stdout=out,stderr=subprocess.STDOUT)
        save(WORK/'s0_masked_exit.json',dict(stage=stage,exit_code=result.returncode,finished_unix=time.time()))
        if result.returncode:sys.exit(result.returncode)
    save(WORK/'s0_masked_exit.json',dict(stage='s0_complete',exit_code=0,finished_unix=time.time()))

if __name__=='__main__':main()
