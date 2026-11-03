"""Rebuild diagnostic table and bind existing receipts; no inference or fitting."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'report/generated'
def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
P=ROOT/'research/outputs/course_p1p2_visa12_v1/closeout'
r=read(P/'receipt.json');assert r['status']=='BASELINE_CLOSEOUT_VERIFIED'
checks=0
for f,key in [('verification.json','verification_sha256'),('pixel_oracle_validation.json','oracle_sha256'),('gallery/receipt.json','gallery_sha256'),('efficiency_summary.csv','efficiency_summary_sha256')]:
 assert sha(P/f)==r[key]; checks+=1
for f,h in r['efficiency_source_hashes'].items():assert sha(P.parent/f)==h;checks+=1
D=ROOT/'research/outputs/crossworktree_direction_audit_v1'
a=read(D/'same_family_fullnormal_audit.json');c=read(D/'same_family_closeout.json')
for obj in [a,c]:
 for f,h in obj['input_sha256'].items():assert sha(D/f)==h;checks+=1
assert a['max_original_prediction_error']==0 and not c['method_go']
rows=[]
for key,label in [('hard47','Hard 47'),('common68','Common 68'),('all600','All 600')]:
 for arm,arm_label in [('same_family','Same'),('cross_family','Cross')]:
  x=a['summaries'][key][arm]
  rows.append(f"{label} & {arm_label} & {x['image_le10']} & {x['gt_le10']} & {x['image_and_gt_le10']} \\\\")
(OUT/'transfer_table.tex').write_text('\\begin{tabular}{llrrr}\n\\toprule\nGroup & Source & Image & GT peak & Both \\\\\n\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\n\\end{tabular}\n')
source=read(ROOT/'report/draft_source_manifest.json')
source_available=Path(source['source_root']).exists()
if source_available:
 for f,h in source['files'].items():assert sha(Path(source['source_root'])/f)==h;checks+=1
files=[P/'receipt.json',P/'verification.json',P/'pixel_oracle_validation.json',P/'gallery/receipt.json',P/'efficiency_summary.csv',ROOT/'research/outputs/course_p1p2_mvtec_ad_v1/closeout/receipt_shared.json']
files += [ROOT/'research/outputs/course_p3_ea_closeout_v1/README.md',ROOT/'research/outputs/course_p3_ea_closeout_v1/receipt.json',ROOT/'research/outputs/reference_spatial_cover_v1/decision.json',ROOT/'research/outputs/reference_persistent_miss_v1/decision.json']
files += [D/f for f in ['same_family_fullnormal_audit.json','same_family_closeout.json','common_miss_operating_point_audit.json','mask_coupling_result.json','normal_counterexample_result.json','nonlinear_readout_result.json','signed_residual_transfer_result.json','local_spectrum_result.json','FACTORIAL_ADMISSION.md','RESEARCH_RESET.md']]
result={'status':'EXISTING_ARTIFACTS_VERIFIED','checks':checks,'new_experiments':False,'original_dirty_draft_unchanged':True if source_available else 'NOT_CHECKED_SOURCE_UNAVAILABLE','evidence_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files},'scope':'Artifact integrity and table regeneration only; no fresh scientific replication or independent human review.'}
(OUT/'closeout_verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='evidence_sha256'}))
