"""Finalize verified portable artifacts, preserving original failed execution records."""
import sys,json,csv,gzip,hashlib,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from research.course.common import read,save,sha
from scripts.course.run_p3_rdr import OUT,WORK,check,gzread
from scripts.course import run_p3_af as af

def main():
 check();af.check()
 # Aggregation-only replay of repaired diagnostics; all 18 expensive parts already exist.
 assert len(list((OUT/'diagnostic_parts').glob('*.json')))==18
 subprocess.run([sys.executable,'scripts/course/diagnose_p3_rdr.py'],cwd=ROOT,check=True)
 subprocess.run([sys.executable,'scripts/course/report_p3_rdr.py'],cwd=ROOT,check=True)
 statuses={}
 for f,s in [('normal_check.json','PASS'),('independent_verification.json','PASS'),('image_replay_verification.json','PASS'),('identity_score_audit.json','PASS'),('mechanism_diagnostics.json','COMPLETE'),('evaluation_receipt.json','COMPLETE'),('benchmark.json','COMPLETE'),('report_receipt.json','COMPLETE'),('visual_review_receipt.json','AGENT_VISUAL_REVIEW_PASS')]:
  assert read(OUT/f)['status']==s,(f,s);statuses[f]=s
 r=read(OUT/'score_receipt.json')
 for n,k in [('scores.json.gz','scores_sha256'),('normal_fits.json','fits_sha256'),('thresholds.json','thresholds_sha256')]:assert sha(OUT/n)==r[k]
 ep=read(OUT/'evaluation_protocol.json');assert ep['source_sha256']==sha(ROOT/'scripts/course/evaluate_p3_rdr.py')
 for n,h in ep['dependency_sha256'].items():assert sha(ROOT/n)==h,n
 for filename,source in [('mechanism_diagnostics.json','diagnose_p3_rdr.py'),('benchmark.json','benchmark_p3_rdr.py'),('independent_verification.json','verify_p3_rdr.py'),('report_receipt.json','report_p3_rdr.py'),('gallery_receipt.json','render_p3_rdr.py'),('batch_preflight.json','run_p3_rdr_batched.py')]:assert read(OUT/filename)['source_sha256']==sha(ROOT/'scripts/course'/source)
 rows=list(csv.DictReader((OUT/'per_class.csv').open()));diag=list(csv.DictReader((OUT/'detail_only_clean.csv').open()));assert len(rows)==576 and len(diag)==90
 p=check();expected={(c,str(s),t,a) for c in p['classes'] for s in p['seeds'] for t in p['conditions'] for a in p['arms']};assert {(v['class_name'],v['seed'],v['condition'],v['arm']) for v in rows}==expected
 assert sha(OUT/'per_class.csv')==read(OUT/'image_replay_verification.json')['official_sha256']
 test=(OUT/'unit_tests.log').read_text();assert 'Ran 7 tests' in test and test.strip().endswith('OK')
 visual=read(OUT/'visual_review_receipt.json')
 for n,h in visual['files'].items():assert sha(OUT/'figures'/n)==h,n
 gallery=read(OUT/'gallery_receipt.json');gallery.update(status='AGENT_VISUALLY_REVIEWED',visual_review_sha256=sha(OUT/'visual_review_receipt.json'));save(OUT/'gallery_receipt.json',gallery)
 gate=read(OUT/'gate_receipt.json');assert gate['status']=='NO_GO' and gate['S2']==gate['S3']=='NOT_RUN_PRESET_GATE_FAILED'
 assert read(WORK/'pipeline_exit.json')['exit_code']==0
 assert read(OUT/'execution_history/post_exit_initial.json')['diagnostics']==1
 save(OUT/'postprocess_final_receipt.json',dict(status='COMPLETE',original_exit_record='execution_history/post_exit_initial.json',repair=read(OUT/'diagnostic_repair_receipt.json'),diagnostic_aggregation_exit=0,report_exit=0,other_initial_stages_exit=0,score_and_threshold_seals_unchanged=True,finished_unix=time.time()))
 save(OUT/'pixel_precision_receipt.json',dict(main_rows=576,main_exact_repairs=sum('exact_full' in v['pixel_method'] for v in rows),main_max_histogram_sensitivity=max(float(v['histogram_sensitivity_max_abs']) for v in rows),main_max_subset_error=max(float(v['exact_subset_max_abs']) for v in rows),detail_rows=90,detail_exact_repairs=sum(v['method']=='full_exact' for v in diag),detail_max_histogram_error=max(float(v['histogram_error']) for v in diag),detail_max_subset_error=max(float(v['exact_subset_error']) for v in diag),threshold=.001))
 names=[ROOT/'research/course/p3_rdr_v1.py',ROOT/'tests/test_p3_rdr.py']+list((ROOT/'scripts/course').glob('*p3_rdr*.py'))+list((ROOT/'scripts/course').glob('*p3_rdr*.sh'))+list((ROOT/'docs').glob('P3_RDR*.md'))+[ROOT/'docs/P3_REFERENCE_DETAIL_RESPONSE_PLAN.md']
 save(OUT/'source_manifest.json',{str(n.relative_to(ROOT)):sha(n) for n in sorted(names)})
 for n in ['pipeline_exit.json','post_exit.json']:
  save(OUT/'execution_history'/n,read(WORK/n))
 inventory={str(f.relative_to(OUT)):sha(f) for f in sorted(OUT.rglob('*')) if f.is_file() and f.name not in ['artifact_inventory.json','completion_receipt.json']}
 save(OUT/'artifact_inventory.json',inventory)
 save(OUT/'completion_receipt.json',dict(status='COMPLETE_VERIFIED',scientific_outcome='NO_GO',S2=gate['S2'],S3=gate['S3'],metric_rows=576,detail_rows=90,prediction_records=13320,classes=6,seeds=[17,29,43],arms=8,conditions=4,unique_test_images=960,core_tests=7,paired_bootstrap_replicates=2000,visual_cases=24,visual_unique_images=21,training_updates=0,new_encoder_forwards=6148,checks=statuses,files=len(inventory),inventory_sha256=sha(OUT/'artifact_inventory.json'),source_manifest_sha256=sha(OUT/'source_manifest.json'),finished_unix=time.time(),limitations=['exposed development, not independent confirmation','batch switch and diagnostic reporting repair preserved in execution history','normal audit not run because S1 failed','report integration/submission not performed']))
 print(json.dumps(read(OUT/'completion_receipt.json'),indent=2))
if __name__=='__main__':main()
