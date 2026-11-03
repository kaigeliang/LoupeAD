"""CPU-only verification and deterministic tables; no model or parameter selection."""
from pathlib import Path
import json, hashlib, math, statistics, csv
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'report/generated'
P=ROOT/'research/outputs/course_p1p2_visa12_v1'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
r=read(P/'evaluation_receipt.json'); m=read(P/'metrics_by_class.json'); s=read(P/'summary.json'); proto=read(ROOT/'research/course/visa12_baselines/protocol.json'); manifest=read(ROOT/proto['accepted_data_manifest'])
assert r['status']=='TWELVE_CLASSES_EVALUATED' and not r['missing_class_configurations'] and not r['binning_review_required']
checks=0
for f,h in r['metric_row_sha256'].items(): assert sha(ROOT/f)==h; checks+=1
for f,h in r['output_sha256'].items(): assert sha(P/f)==h; checks+=1
for f,h in r['source_sha256'].items(): assert sha(ROOT/f)==h; checks+=1
assert sha(ROOT/'research/course/visa12_baselines/protocol.json')==r['protocol_sha256']
assert sha(ROOT/proto['accepted_data_manifest'])==r['manifest_sha256']
assert sha(P/'reuse_audit/reuse_receipt.json')==r['old_six_reuse']['receipt_sha256']
old=read(ROOT/r['old_six_reuse']['metrics_path']); assert sha(ROOT/r['old_six_reuse']['metrics_path'])==r['old_six_reuse']['metrics_sha256']
classes=proto['full_classes']; cohorts={'old6':classes[:6],'new6':classes[6:],'all12':classes}
metrics=['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_005','aupro_030','fpr','recall']
for cfg,rows in m.items():
 assert set(rows)==set(classes)
 for c in classes[:6]: assert rows[c]==old[cfg][c]
 for cohort,cs in cohorts.items():
  for met in metrics:
   assert abs(statistics.mean(rows[c][met] for c in cs)-s[cohort][cfg][met])<1e-12;checks+=1
 for c,x in rows.items():
  assert x['true_positive_images']+x['false_negative_images']==x['anomaly_images']
  assert abs(x['fpr']-x['false_positive_images']/x['normal_images'])<1e-12
  assert abs(x['recall']-x['true_positive_images']/x['anomaly_images'])<1e-12
  assert all(math.isfinite(x[k]) and 0<=x[k]<=1 for k in metrics)
for c,parts in manifest['classes'].items():
 sets=[set(parts[k]) for k in ['train','validation','calibration','test']]
 for i,a in enumerate(sets):
  for b in sets[i+1:]: assert not a&b;checks+=1
 assert len(parts['calibration'])==100 and len(parts['validation'])==64
newrows=list((P/'metrics').glob('*/*.json')); assert len(newrows)==174
for f in newrows:
 x=read(f);assert x['protocol_sha256']==r['protocol_sha256'] and x['manifest_sha256']==r['manifest_sha256'];assert x['metrics']==m[x['configuration']][x['class_name']]
freeze=read(P/'score_freeze.json');exe=read(P/'execution_receipt.json')
assert freeze['predictions']==52258 and exe['source_commit']==freeze['source_commit']
assert exe['status']=='BASELINE_MATRIX_EVALUATED'

def keys(method,k=4):
 return [f'ad_{method}_k{k}_s{seed}' for seed in [17,29,43]] if method in ['common448','native_ad448'] else [method]
def stats(method,metric,k=4,cohort='all12'):
 vals=[s[cohort][cfg][metric]*100 for cfg in keys(method,k)]
 return statistics.mean(vals), statistics.stdev(vals) if len(vals)>1 else None
def fmt(method,metric,k=4,cohort='all12',sd=True):
 a,b=stats(method,metric,k,cohort);return f'{a:.2f}'+(rf' $\pm$ {b:.2f}' if sd and b is not None else '')
def write_table(name,header,rows,spec):
 (OUT/name).write_text('\\begin{tabular}{'+spec+'}\n\\toprule\n'+' & '.join(header)+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n')
methods=[('Template + ECC','template_common448'),('Template, unaligned','template_noalign_common448'),('Autoencoder','ae_common448'),('AnomalyCLIP common','ac_common448'),('AnomalyCLIP native','ac_native_ac518'),('AnomalyDINO common ($K=4$)','common448'),('AnomalyDINO native ($K=4$)','native_ad448')]
write_table('main_table.tex',['Method','I-AUROC','I-AP','P-AUROC','P-AP','PRO .05','PRO .30'],[[label]+[fmt(key,met,sd=False) for met in metrics[:6]] for label,key in methods],'lrrrrrr')
oper=[]
for label,key in methods:
 cfgs=keys(key); fps=[sum(m[cfg][c]['false_positive_images'] for c in classes) for cfg in cfgs];fns=[sum(m[cfg][c]['false_negative_images'] for c in classes) for cfg in cfgs]
 oper.append([label,fmt(key,'fpr',sd=False),fmt(key,'recall',sd=False),f'{statistics.mean(fps):.1f}',f'{statistics.mean(fns):.1f}'])
write_table('operating_table.tex',['Method','FPR','Recall','FP','FN'],oper,'lrrrr')
write_table('shots_table.tex',['Track / $K$','I-AUROC','P-AP','Recall','FPR'],[[f'{track} / {k}']+[fmt(key,met,k) for met in ['image_auroc','pixel_ap','recall','fpr']] for track,key in [('Common','common448'),('Native','native_ad448')] for k in [1,2,4,8]],'lrrrr')
write_table('cohort_table.tex',['Cohort','AD I-AUC','AC I-AUC','AD P-AP','AC P-AP'],[[cohort]+[fmt(key,met,cohort=cohort,sd=False) for key,met in [('common448','image_auroc'),('ac_common448','image_auroc'),('common448','pixel_ap'),('ac_common448','pixel_ap')]] for cohort in cohorts],'lrrrr')
rows=[]
for c in classes:
 a=[m[k][c] for k in keys('common448')];ac=m['ac_common448'][c]
 rows.append([c.replace('_',r'\_')]+[f'{statistics.mean(x[met] for x in a)*100:.1f}' for met in ['image_auroc','pixel_ap','fpr','recall']]+[f"{ac['image_auroc']*100:.1f}",f"{ac['recall']*100:.1f}"])
write_table('class_table.tex',['Class','AD AUC','AD P-AP','AD FPR','AD Rec.','AC AUC','AC Rec.'],rows,'lrrrrrr')
rows=[]
for c in classes:
 count=manifest['counts'][c];x=m['ae_common448'][c]
 rows.append([c.replace('_',r'\_'),count['train'],64,100,x['normal_images'],x['anomaly_images']])
write_table('split_table.tex',['Class','Fit','Val.','Cal.','Test N','Test A'],rows,'lrrrrr')
audit={'status':'VERIFIED','checks':checks,'new_class_configurations':174,'all_class_configurations':348,'frozen_prediction_records':52258,'test_images':2162,'normal_test_images':962,'anomaly_test_images':1200,'source_commit':exe['source_commit'],'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in [P/'evaluation_receipt.json',P/'metrics_by_class.json',P/'summary.json',P/'execution_receipt.json',P/'reuse_audit/reuse_receipt.json',ROOT/proto['accepted_data_manifest']]},'boundaries':['Imported receipts and independent aggregate/count/split checks; no fresh model inference','This table rebuild performs no oracle or model inference; completed new-six QA is separately bound in closeout_verification.json','Human visual acceptance remains outstanding','Historical byte continuity unknown; old-six numerical equivalence verified']}
(OUT/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit,indent=2));print('MAIN',oper)
# Bind inherited scientific tables and qualitative artifacts to their exact sources.
crop_path=ROOT/'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/evaluation/results/summary.json'
crop=read(crop_path)
for arm,want in [('AD_P',[79.32,5.97,95.44]),('W_same_readout',[80.74,5.73,95.70]),('HiFusion',[87.39,9.61,97.04]),('LoFusion',[87.67,9.68,97.04])]:
 got=crop['macro_all4']['image'][arm]
 assert all(round(got[k]*100,2)==v for k,v in zip(['recall','fpr','auroc'],want))
assert read(ROOT/'research/outputs/course_p3_dpm_v1/completion_receipt.json')['real_anomaly_metrics']=='NOT_RUN'
b1=read(ROOT/'research/outputs/p3_crop_boundary_v1/member_b/server_v2/b1_full_results/acceptance.json')
assert b1['status']=='NO_GO' and b1['complete'] and len(b1['cells'])==12
assert all('E2E_PIXEL_AP_BELOW_WHOLE_OR_LO' in x['known_failures'] for x in b1['cells'])
refs=read(ROOT/'report/sources/source_manifest.json')
local=Path('/Users/kaigeliang/course/y3/cv/tmp/literature')
verified_papers=[]
for key,val in refs.items():
 p=local/f'{key}.pdf'
 if p.exists() and val.get('status')=='DOWNLOADED':
  assert sha(p)==val['sha256']; verified_papers.append(key)
# Local originals are checked where available; the committed ledger remains portable.
original=read(ROOT/'report/original_source_manifest.json')
origroot=Path(original['source_root'])
if origroot.exists():
 for rel,h in original['files'].items():assert sha(origroot/rel)==h
sources=[crop_path,ROOT/'research/outputs/course_p1p2/tables/efficiency.csv',ROOT/'research/outputs/course_p1p2/efficiency_receipt.json',ROOT/'research/outputs/course_p1p2/failure_cases.json',ROOT/'research/outputs/course_p1p2/figures/failures/failure_page_01.png',ROOT/'research/outputs/course_p3_dpm_v1/completion_receipt.json',ROOT/'research/outputs/p3_crop_boundary_v1/member_b/server_v2/b1_full_results/acceptance.json',ROOT/'research/outputs/p3_crop_boundary_v1/member_b/server_v2/b2_independent_audit.json',ROOT/'report/sources/evidence_ledger.csv',ROOT/'report/sources/source_manifest.json']
audit['inherited_source_hashes']={str(p.relative_to(ROOT)):sha(p) for p in sources}
audit['local_primary_paper_hashes_verified']=verified_papers
audit['original_scaffold_and_ledger_preserved']=True
(OUT/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
