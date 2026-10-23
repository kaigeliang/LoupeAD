"""Post-seal independent result audit; no frozen evaluator imports, no GPU."""
from pathlib import Path
import csv,gzip,hashlib,json,time
import numpy as np
ROOT=Path(__file__).resolve().parent
REF=ROOT/'audit_reference'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return list(csv.DictReader(p.open()))
def key(r):return (r['class_name'],int(r['seed']),r['condition'],r['arm'])
def num(r,k):return None if r[k]=='' else float(r[k])
receipt=read(REF/'evaluation_receipt.json');summary=read(REF/'summary.json')
assert receipt['status']=='COMPLETE_VERIFIED'
assert receipt['source_sha256']=='0864df34b31c259c19958e30e4916efe695914838078b796a19a2cc356f01234'
assert receipt['plan_sha256']=='f2a1e3653a70cfca6c232a8647209ba264a96370b40d722954aff1593a9454d9'
assert receipt['score_receipt_sha256']=='ca6eceb8e73732195e75773d5579cfcb0cf26a1c790f2d324331a10be29cb235'
for n,h in receipt['outputs'].items():assert sha(REF/n)==h,n
independent={key(r):r for r in rows(ROOT/'independent_image_metrics.csv')}
images=rows(REF/'image_metrics.csv');pixels=rows(REF/'pixel_metrics.csv')
assert len(independent)==len(images)==432 and len(pixels)==360
errors={k:0.0 for k in ('recall','fpr','auroc','ap','threshold','TP','FN','FP','TN')}
for row in images:
 other=independent[key(row)]
 for metric in errors:
  error=abs(float(row[metric])-float(other[metric]));errors[metric]=max(errors[metric],error)
  assert error<1e-12,(key(row),metric,error)
  if metric in ('TP','FN','FP','TN'):assert error==0
hists=read(REF/'histogram_sensitivity.json');verification=read(REF/'independent_score_verification.json')
assert len(hists)==360 and all(h['pass'] for h in hists)
assert max(v for h in hists for v in h['absolute_differences'].values())<.001
assert len(verification)==108 and all(v['all_decisions_identical'] for v in verification)
# Independently recompute every decision transition, rather than trust CSV bookkeeping.
with gzip.open(ROOT/'independent_image_audit_inputs.json.gz','rt') as f:data=json.load(f)
transitions={}
for group in data['groups']:
 y=np.asarray(group['labels'],dtype=bool)
 pred={a:np.asarray(s)>group['thresholds'][a] for a,s in group['scores'].items()}
 for a in ('W_same_readout','HiCrop','LoCrop','HiFusion','LoFusion'):
  for b in ('AD_P','W_same_readout'):
   if a==b:continue
   transitions[(group['class_name'],group['seed'],group['condition'],a,b)]={
    'rescued_FN':int(np.sum(y&pred[a]&~pred[b])), 'lost_TP':int(np.sum(y&~pred[a]&pred[b])),
    'removed_FP':int(np.sum(~y&~pred[a]&pred[b])), 'new_FP':int(np.sum(~y&pred[a]&~pred[b]))}
for row in rows(REF/'decision_transitions.csv'):
 ident=key(row)+(row['control'],)
 assert all(int(row[k])==v for k,v in transitions[ident].items()),ident
assert len(transitions)==648
# Macro statistics use class/seed/condition cells, not micro pooled samples.
imkeys=('recall','fpr','auroc','ap')
pxkeys=('pixel_ap','pixel_auroc','aupro_005','aupro_030','component_any_hit','component_mean_coverage','small_any_hit','small_mean_coverage','normal_pixel_fpr','anomalous_background_fpr')
def macros(selected,keys):
 return {a:{k:float(np.mean([num(r,k) for r in selected if r['arm']==a and num(r,k) is not None])) for k in keys} for a in {r['arm'] for r in selected}}
def check_macro(irs,prs,expected):
 for kind,value in (('image',macros(irs,imkeys)),('pixel',macros(prs,pxkeys))):
  for arm,metrics in value.items():
   for metric,v in metrics.items():assert abs(v-expected[kind][arm][metric])<1e-12,(kind,arm,metric)
check_macro(images,pixels,summary['macro_all4'])
for c in ('clean','dim_070','bright_130','shift_12_m8'):
 check_macro([r for r in images if r['condition']==c],[r for r in pixels if r['condition']==c],summary['macro_by_condition'][c])
for s in (17,29,43):
 check_macro([r for r in images if int(r['seed'])==s],[r for r in pixels if int(r['seed'])==s],summary['macro_by_seed'][str(s)])
for c in {r['class_name'] for r in images}:
 check_macro([r for r in images if r['class_name']==c],[r for r in pixels if r['class_name']==c],summary['macro_by_class'][c])
def gate(irs,prs):
 im=macros(irs,imkeys);px=macros(prs,pxkeys);a=im['HiFusion'];ok=True
 for ref in ('AD_P','W_same_readout'):
  b=im[ref];d=(a['recall']-b['recall'],b['fpr']-a['fpr'],a['auroc']-b['auroc'])
  ok &= min(d)>=-1e-12 and max(d)>1e-12
 d=(px['HF']['pixel_ap']-px['W']['pixel_ap'],px['HF']['aupro_005']-px['W']['aupro_005'])
 return bool(ok and min(d)>=-1e-12 and max(d)>1e-12)
assert not gate(images,pixels)
for c,g in summary['stability']['by_condition'].items():assert gate([r for r in images if r['condition']==c],[r for r in pixels if r['condition']==c])==g['pass']
for s,g in summary['stability']['by_seed_all4'].items():assert gate([r for r in images if r['seed']==s],[r for r in pixels if r['seed']==s])==g['pass']
for c,g in summary['stability']['by_class_all4'].items():assert gate([r for r in images if r['class_name']==c],[r for r in pixels if r['class_name']==c])==g['pass']
passed=0;pixel_ap_wins=0;aupro_wins=0
for cell in summary['stability']['cells']:
 def match(r):return r['class_name']==cell['class_name'] and int(r['seed'])==cell['seed'] and r['condition']==cell['condition']
 ir=[r for r in images if match(r)];pr=[r for r in pixels if match(r)]
 actual=gate(ir,pr);assert actual==cell['pass'];passed+=actual
 maps={r['arm']:r for r in pr}
 pixel_ap_wins+=float(maps['HF']['pixel_ap'])>float(maps['W']['pixel_ap'])
 aupro_wins+=float(maps['HF']['aupro_005'])>float(maps['W']['aupro_005'])
 # Mask-derived counts must be equal across all five map arms.
 gtkeys=('regions','small_n','normal_pixels','abnormal_bg_pixels')
 counts=[json.loads(r['counts']) for r in pr]
 assert all(all(c[k]==counts[0][k] for k in gtkeys) for c in counts)
assert passed==summary['stability']['cells_passing']==25
assert pixel_ap_wins==72 and aupro_wins==69
assert all(summary['GT_visibility_eligible'].values())
assert summary['status']=='NO_GO_CURRENT_VERSION'
# The paired image intervals support both the gain and its false-positive cost.
ci=summary['bootstrap']['intervals']['all4']
assert ci['HiFusion_minus_AD_P']['recall']['low95']>0
assert ci['HiFusion_minus_AD_P']['fpr']['low95']>0
assert ci['HiFusion_minus_AD_P']['auroc']['low95']>0
assert ci['HiFusion_minus_LoFusion']['auroc']['low95']<0<ci['HiFusion_minus_LoFusion']['auroc']['high95']
record=dict(status='PASS_INDEPENDENT_RESULT_AUDIT',created_unix=time.time(),source_sha256=sha(Path(__file__)),
 root_score_receipt_sha256=receipt['score_receipt_sha256'],evaluation_receipt_sha256=sha(REF/'evaluation_receipt.json'),
 sealed_evaluation_outputs_verified=receipt['outputs'],independent_image_metrics_sha256=sha(ROOT/'independent_image_metrics.csv'),
 sklearn_independent_image_rows=432,image_max_abs_errors=errors,exact_confusion_counts=True,exact_decision_transition_rows=648,
 summary_macros_and_gates_independently_recomputed=True,joint_pass_cells=passed,all_cells=72,pixel_ap_gain_cells=pixel_ap_wins,aupro005_gain_cells=aupro_wins,
 pixel_metric_recomputation='Not independently rerun from rawmaps in this second audit; verified sealed evaluator artifacts, histogram checks, mask count invariants and summaries.',
 histogram_checks=360,histogram_max_absolute_difference=max(v for h in hists for v in h['absolute_differences'].values()),
 P_score_checks=108,max_P_score_error=max(v['max_abs_error'] for v in verification),
 input_provenance={'root_artifacts_bytehash_verified':data['root_artifacts_verified'],'group_receipts':18,'score_index_parameter_files':54,'resume_plans':data['resume_plans'],'masks_bytehash_verified':True,'masks_decoded_in_second_audit':False},
 conclusion='Stable localization ranking gain, but fixed clean image threshold fails stress false-positive protection; no stable joint detection/localization upgrade under frozen gates.',
 bootstrap_interpretation='All4 HiFusion vs AD_P Recall and AUROC improve while FPR worsens with conditional paired95% intervals excluding0; Hi-vs-Lo image-AUROC interval spans0 and does not establish a source-detail advantage or equivalence.',
 all4_HiFusion_minus_ADP_CI_pp={k:{q:100*v for q,v in ci['HiFusion_minus_AD_P'][k].items()} for k in ('recall','fpr','auroc')},
 new_GPU=False,push=False)
p=ROOT/'independent_final_audit.json';assert not p.exists();p.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:record[k] for k in ('status','sklearn_independent_image_rows','image_max_abs_errors','joint_pass_cells','pixel_ap_gain_cells','aupro005_gain_cells','histogram_max_absolute_difference','max_P_score_error')},indent=2))
