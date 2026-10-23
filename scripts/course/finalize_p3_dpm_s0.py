"""Validate and seal the completed DPM diagnostic negative result (CPU only)."""
import csv,json,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/outputs/course_p3_dpm_v1';WORK=ROOT/'runs/course_p3_dpm_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def rows(n):
    with (OUT/n).open() as f:return list(csv.DictReader(f))

def main():
    gate=read(OUT/'S0_gate.json');audit=read(OUT/'independent_S0_audit.json');report=read(OUT/'S0_report_receipt.json')
    assert gate['status']=='NO_GO' and gate['passed_classes']==3
    assert audit['status']=='PASS_RECONSTRUCTION_CONSTRAINT_CHECK_FAILED'
    assert audit['metric_and_gate_reconstruction']=='PASS' and audit['spectral_constraint_audit']=='FAIL'
    assert audit['gate_recomputed']=='NO_GO'
    assert sha(OUT/'README.md')==report['report_sha256'] and sha(OUT/'independent_S0_audit.json')==report['audit_sha256']
    assert sha(ROOT/'scripts/course/report_p3_dpm_s0.py')==report['source_sha256']
    assert sha(ROOT/'scripts/course/verify_p3_dpm_s0.py')==audit['source_sha256']
    assert sha(ROOT/'scripts/course/verify_p3_dpm_s0_forensic.py')==audit['forensic_source_sha256']
    assert sha(OUT/'S0_constraint_audit.json')==audit['constraint_audit_sha256']
    for n,h in audit['input_sha256'].items():assert sha(OUT/n)==h,n
    for protocol in ['data_protocol.json','training_protocol.json']:
        for n,h in read(OUT/protocol)['source_sha256'].items():assert sha(ROOT/n)==h,n
    for folder in ['identity_guard_failure','s0_audit_failure']:
        hashes=read(OUT/'identity_guard_resume.json')['failure_sha256'] if folder.startswith('identity') else read(OUT/folder/'receipt.json')['sha256']
        for n,h in hashes.items():assert sha(OUT/folder/n)==h,n
    for n,h in read(OUT/'execution/receipt.json')['log_sha256'].items():assert sha(OUT/'execution'/n)==h,n
    counts={n:len(rows(n)) for n in ['S0_metrics.csv','S0_paired_synthetic.csv','S0_normal_scores.csv']}
    assert list(counts.values())==[126,30240,12600]
    checkpoints={}
    for r in audit['checkpoints']:
        name=f"{r['class_name']}_{r['seed']}";receipt=read(OUT/'training'/(name+'.json'))
        assert receipt['steps_per_arm']==1000 and len(receipt['arms'])==6
        assert sha(WORK/'models'/(name+'.pt'))==receipt['checkpoint_sha256']==r['checkpoint_sha256']
        checkpoints[name]=receipt['checkpoint_sha256']
    assert len(checkpoints)==18
    for n,h in read(OUT/'identity_guard_resume.json')['preserved_checkpoint_sha256'].items():assert checkpoints[n]==h
    macro={r['arm']:r for r in rows('S0_macro.csv')}
    transitions=rows('S0_paired_transitions.csv')
    for r in transitions:
        other=macro[r['anchor']];mainrow=macro['M5']
        assert int(r['added_normal_FP'])-int(r['corrected_normal_FP'])==int(mainrow['normal_FP'])-int(other['normal_FP'])
        assert int(r['recovered_copy_FN'])-int(r['lost_copy_TP'])==int(r['anchor_copy_FN'])-int(r['main_copy_FN'])
        assert int(r['main_copy_FN'])==round(2880*(1-float(mainrow['unseen_detection'])))
        assert int(r['anchor_copy_FN'])==round(2880*(1-float(other['unseen_detection'])))
    stages={n:gate[n] for n in ['S1','S2','S3']};assert set(stages.values())=={'NOT_RUN_S0_GATE_FAILED'}
    assert (OUT/'RUN_CONCLUSION.md').is_file()
    exclusions={'artifact_manifest.json','completion_receipt.json'}
    artifacts={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in exclusions}
    save(OUT/'artifact_manifest.json',dict(status='SEALED_DIAGNOSTIC_RESULT',artifact_sha256=artifacts))
    save(OUT/'completion_receipt.json',dict(status='COMPLETE_DIAGNOSTIC_NO_GO_WITH_CONSTRAINT_AUDIT_FAILURE',
        authorized_required_stage_completed='S0',conditional_stages=stages,
        scientific_gate='NO_GO',scalar_reconstruction='PASS',spectral_constraint_audit='FAIL',
        numerical_constraint_failures=read(OUT/'S0_constraint_audit.json')['original_guard_failures'],
        completed_class_seed_configs=18,learned_arms_per_config=6,updates_per_arm=1000,total_per_arm_updates=108000,
        row_counts=counts,checkpoint_sha256=checkpoints,original_pipeline_exit=read(OUT/'execution/pipeline_exit.json'),
        real_anomaly_metrics='NOT_RUN',checkpoints_modified=False,tolerance_relaxed=False,
        artifact_manifest_sha256=sha(OUT/'artifact_manifest.json'),source_sha256=sha(Path(__file__)),
        final_report_sha256=sha(OUT/'README.md'),conclusion_sha256=sha(OUT/'RUN_CONCLUSION.md'),
        completed_unix=time.time(),warning='Delivery complete does not mean method success or all implementation checks passed.'))
    print('COMPLETE_DIAGNOSTIC / NO_GO; scalar reconstruction PASS; constraint audit FAIL; 18 checkpoints and all artifact hashes verified')

if __name__=='__main__':main()
