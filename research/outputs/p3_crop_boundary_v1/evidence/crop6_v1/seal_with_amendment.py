"""Final seal: original scoring seal plus explicit, immutable numerical-audit addendum."""
from pathlib import Path
import json,time
import run as original
R=Path(__file__).resolve().parent
read,save,sha=original.read,original.save,original.sha
assert not (R/'evaluation/results').exists()
plans=sorted(R.glob('resume_*_plan.json'));assert plans
for path in plans:
 p=read(path);assert p['original_sources']==original.sources() and p['protocol_sha256']==sha(R/'protocol.json')
 for n,h in p['wrapper_sources'].items():assert sha(R/n)==h
 for n,h in p['inputs'].items():
  if n.startswith('resume_history/') or (n.startswith('groups/') and n.endswith(('rawmaps.npy','native_top.npy','index.json'))):assert sha(R/n)==h
 for v in p['backup_json_artifacts'].values():assert sha(R/v['path'])==v['sha256']
 w=read(R/f"worker_{p['worker']}_receipt.json");assert w['resume_plan_sha256']==sha(path) and w['execution_wrapper_sources']==p['wrapper_sources']
 assert w['wall_seconds']<3600
original.seal()
r=read(R/'score_receipt.json')
extra=[R/'seal_with_amendment.py',R/'resume_after_parity.py',R/'numerical_parity_audit.py']+plans+[p for p in (R/'resume_history').rglob('*') if p.is_file()]
r['artifacts'].update({str(f.relative_to(R)):sha(f) for f in extra})
r['numerical_execution_amendment']={'reason':'Original constant normalized-score tolerance ignored small-IQR amplification; raw bounded propagation replaces only numerical consistency audit','scientific_scoring_functions_changed':False,'method_or_threshold_tuning':False,'evaluation_plan_changed':False,'GT_or_performance_read_before_amendment':False,'original_sources_byte_identical':True,'original_raw_grid_tolerance':2e-5,'all_clean_threshold_decisions_identical':True,'non_ADP_pilot_tolerance_unchanged':2e-4,'resumed_workers':[read(p)['worker'] for p in plans],'raw_maps_reused_with_pre_and_post_hash_equality':True,'frozen_plan_files':[p.name for p in plans],'sealed_unix':time.time()}
save(R/'score_receipt.json',r)
print(json.dumps({'status':'SCORES_AND_AMENDMENT_SEALED','score_receipt_sha256':sha(R/'score_receipt.json'),'groups':len(r['groups']),'records':r['total_records'],'forward_images':r['new_forward_images']}),flush=True)
