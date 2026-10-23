"""Second exact scheduling switch at a completed checkpoint boundary."""
import sys,os,time,signal,subprocess,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.common import read,save,sha
OUT=ROOT/'research/outputs/course_p3_dpm_v1';WORK=ROOT/'runs/course_p3_dpm_v1'
def main():
    os.chdir(ROOT);pid=int(sys.argv[1]);proof=read(OUT/'selected_reference_preflight.json');assert proof['status']=='PASS'
    assert proof['source_sha256']==sha(ROOT/'scripts/course/dpm_selected_reference_backend.py')
    receipt=OUT/'training/candle_29.json'
    while not receipt.exists():os.kill(pid,0);time.sleep(.25)
    preserved={}
    for p in sorted((OUT/'training').glob('*.json')):
        r=read(p);model=WORK/'models'/(p.stem+'.pt');assert sha(model)==r['checkpoint_sha256'];preserved[p.stem]=sha(model)
    assert set(preserved)=={'candle_17','candle_29'}
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes();assert b'scripts/course/dpm_masked_backend.py\x00train' in cmd
    os.kill(pid,signal.SIGTERM);start=time.time()
    while not (WORK/'s0_masked_exit.json').exists():
        if time.time()-start>60:raise RuntimeError('Masked pipeline did not exit')
        time.sleep(.25)
    old=read(WORK/'s0_masked_exit.json');assert old['stage']=='training' and old['exit_code']==-15
    save(OUT/'masked_pipeline_exit.json',old)
    log=(WORK/'logs/train_masked.log').read_text();rr=[json.loads(s) for s in log.splitlines() if s.startswith('{')]
    assert not any(r.get('stage')=='TRAIN' and (r['class_name'],r['seed'])!=('candle',29) for r in rr)
    save(OUT/'selected_scheduling_resume.json',dict(status='RESUMED_AT_COMPLETED_CONFIGURATION',
         preserved_checkpoint_sha256=preserved,old_pid=pid,original_exit=old,discarded_gradient_updates=0,
         backend_sha256=proof['source_sha256'],preflight_sha256=sha(OUT/'selected_reference_preflight.json'),
         audit_source_sha256=sha(ROOT/'scripts/course/verify_p3_dpm_s0.py'),
         reason='Full FP32 nearest neighbours unchanged; selected reference gradients avoid dense bank backward',created_unix=time.time()))
    with (WORK/'logs/resources_selected.log').open('w') as out:
        subprocess.Popen([sys.executable,'scripts/course/monitor_p3_dpm_resources.py'],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    tasks=[('training',['scripts/course/dpm_selected_reference_backend.py','train'],'train_selected.log'),
           ('s0_evaluation',['scripts/course/dpm_selected_reference_backend.py','evaluate_s0'],'s0_evaluation.log'),
           ('s0_independent_audit',['scripts/course/verify_p3_dpm_s0.py'],'s0_independent_audit.log')]
    for stage,args,logname in tasks:
        with (WORK/'logs'/logname).open('w') as out:
            result=subprocess.run([sys.executable,'-u']+args,stdout=out,stderr=subprocess.STDOUT)
        save(WORK/'s0_selected_exit.json',dict(stage=stage,exit_code=result.returncode,finished_unix=time.time()))
        if result.returncode:sys.exit(result.returncode)
    save(WORK/'s0_selected_exit.json',dict(stage='s0_complete',exit_code=0,finished_unix=time.time()))
if __name__=='__main__':main()
