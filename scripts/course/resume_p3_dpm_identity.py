"""Preserve the failed identity check and continue only unfinished configs."""
import sys,time,subprocess,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.common import read,save,sha
from scripts.course.dpm_audited_identity_backend import install
OUT=ROOT/'research/outputs/course_p3_dpm_v1';WORK=ROOT/'runs/course_p3_dpm_v1'

def main():
    import os
    os.chdir(ROOT)
    assert not (OUT/'identity_guard_resume.json').exists(),'Do not duplicate a resumed run'
    old=read(WORK/'s0_selected_exit.json');assert old['stage']=='training' and old['exit_code']==1
    install() # All audit and frozen-source checks must pass before mutation.
    preserved={}
    for p in sorted((OUT/'training').glob('*.json')):
        receipt=read(p);model=WORK/'models'/(p.stem+'.pt')
        assert receipt['steps_per_arm']==1000 and sha(model)==receipt['checkpoint_sha256']
        preserved[p.stem]=sha(model)
    assert set(preserved)=={'candle_17','candle_29','candle_43'}
    failure=OUT/'identity_guard_failure';failure.mkdir(exist_ok=False)
    copies={WORK/'s0_selected_exit.json':'exit.json',WORK/'logs/train_selected.log':'train_selected.log',
            ROOT/'scripts/course/train_p3_dpm.py':'train_p3_dpm.py',
            ROOT/'scripts/course/dpm_selected_reference_backend.py':'dpm_selected_reference_backend.py'}
    for source,name in copies.items():shutil.copy2(source,failure/name)
    log=(failure/'train_selected.log').read_text()
    assert "AssertionError: ('capsules', 17," in log
    import json
    trace=[json.loads(line) for line in log.splitlines() if line.startswith('{')]
    assert not any(r.get('stage')=='TRAIN' and r.get('class_name')!='candle' for r in trace)
    save(OUT/'identity_guard_resume.json',dict(status='RESUMED_AFTER_NORMAL_NUMERICAL_GUARD_REPAIR',
        original_exit=old,preserved_checkpoint_sha256=preserved,discarded_gradient_updates=0,
        failure_sha256={name:sha(failure/name) for name in copies.values()},
        audit_sha256=sha(OUT/'identity_roundoff_audit.json'),
        runner_sha256=sha(Path(__file__)),wrapper_sha256=sha(ROOT/'scripts/course/dpm_audited_identity_backend.py'),
        scientific_changes=False,created_unix=time.time()))
    # The old failed exit is retained byte-for-byte in the failure directory.
    save(WORK/'s0_selected_exit.json',dict(stage='resuming_after_identity_audit',exit_code=0,started_unix=time.time()))
    with (WORK/'logs/resources_identity.log').open('w') as out:
        subprocess.Popen([sys.executable,'scripts/course/monitor_p3_dpm_resources.py'],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    tasks=[('training',['scripts/course/dpm_audited_identity_backend.py','train'],'train_identity.log'),
           ('s0_evaluation',['scripts/course/dpm_selected_reference_backend.py','evaluate_s0'],'s0_evaluation.log'),
           ('s0_independent_audit',['scripts/course/verify_p3_dpm_s0.py'],'s0_independent_audit.log')]
    for stage,args,logname in tasks:
        with (WORK/'logs'/logname).open('w') as out:
            result=subprocess.run([sys.executable,'-u']+args,stdout=out,stderr=subprocess.STDOUT)
        save(WORK/'s0_selected_exit.json',dict(stage=stage,exit_code=result.returncode,finished_unix=time.time()))
        if result.returncode:sys.exit(result.returncode)
    save(WORK/'s0_selected_exit.json',dict(stage='s0_complete',exit_code=0,finished_unix=time.time()))

if __name__=='__main__':main()
