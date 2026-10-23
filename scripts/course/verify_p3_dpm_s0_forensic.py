"""Finish scalar reconstruction while retaining a failed constraint audit.

Does NOT relax the spectral bound, change a checkpoint, or authorize S1.
The original audit remains intact; its failed exit, source and log are saved.
"""
import ast,inspect,sys,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from research.course.common import read,save,sha
from scripts.course import verify_p3_dpm_s0 as original
OUT=original.OUT;WORK=original.WORK

def main():
    failure=OUT/'s0_audit_failure'
    if not failure.exists():
        exit_record=read(WORK/'s0_selected_exit.json')
        assert exit_record['stage']=='s0_independent_audit' and exit_record['exit_code']==1
        failure.mkdir()
        for source,name in [(WORK/'s0_selected_exit.json','exit.json'),
                            (WORK/'logs/s0_independent_audit.log','audit.log'),
                            (ROOT/'scripts/course/verify_p3_dpm_s0.py','verify_p3_dpm_s0.py')]:
            shutil.copy2(source,failure/name)
        save(failure/'receipt.json',dict(created_unix=time.time(),
             sha256={p.name:sha(p) for p in failure.iterdir() if p.is_file()}))
    for n,h in read(failure/'receipt.json')['sha256'].items():assert sha(failure/n)==h
    assert sha(ROOT/'scripts/course/verify_p3_dpm_s0.py')==sha(failure/'verify_p3_dpm_s0.py')
    records=[]
    def record_constraint(cls,seed,norms):
        assert np.isfinite(norms).all(),(cls,seed,norms)
        state=torch.load(WORK/'models'/f'{cls}_{seed}.pt',map_location='cpu',weights_only=False)['state']
        u=state['U'].double();v=state['V'].double()
        _,a=torch.linalg.qr(u,mode='reduced');_,b=torch.linalg.qr(v,mode='reduced')
        alternate=torch.linalg.svdvals(a@b.transpose(1,2))[:,0].numpy()
        assert np.max(abs(norms-alternate))<1e-12
        for arm,norm in zip(original.ARMS[1:],norms):
            records.append(dict(class_name=cls,seed=seed,arm=arm,spectral_norm=float(norm),
                original_audit_guard=.250001,original_audit_guard_passed=bool(norm<=.250001),
                scientific_bound=.25,positive_excess=float(max(0,norm-.25))))
        return True # Constraint failures remain recorded as failures below.
    tree=ast.parse(inspect.getsource(original.main));changed=0
    for node in ast.walk(tree):
        if isinstance(node,ast.Assert) and ast.unparse(node.test)=='np.isfinite(norms).all() and norms.max() <= 0.250001':
            node.test=ast.parse('record_constraint(cls, seed, norms)',mode='eval').body;changed+=1
    assert changed==1
    original.record_constraint=record_constraint
    def save_reconstruction(path,obj):
        assert Path(path)==OUT/'independent_S0_audit.json'
        assert len(records)==108
        failed=[r for r in records if not r['original_audit_guard_passed']]
        assert failed and obj['gate_recomputed']=='NO_GO','Forensic runner cannot authorize GO'
        constraint=dict(status='FAIL',models=108,original_guard_failures=len(failed),
            maximum_spectral_norm=max(r['spectral_norm'] for r in records),records=records,
            checkpoints_changed=False,tolerance_relaxed=False,training_repeated=False,
            source_sha256=sha(Path(__file__)),original_audit_sha256=sha(ROOT/'scripts/course/verify_p3_dpm_s0.py'))
        save(OUT/'S0_constraint_audit.json',constraint)
        obj.update(status='PASS_RECONSTRUCTION_CONSTRAINT_CHECK_FAILED',
            metric_and_gate_reconstruction='PASS',spectral_constraint_audit='FAIL',
            constraint_audit_sha256=sha(OUT/'S0_constraint_audit.json'),
            forensic_source_sha256=sha(Path(__file__)),
            warning='Original spectral guard remains failed; diagnostic negative result only. No S1 permission.')
        save(path,obj)
    original.save=save_reconstruction
    exec(compile(ast.fix_missing_locations(tree),str(Path(__file__))+':record_failed_constraint','exec'),original.__dict__)
    original.main()
    print('FINAL: scalar reconstruction PASS; original spectral constraint audit FAIL; S1 NOT RUN',flush=True)

if __name__=='__main__':main()
