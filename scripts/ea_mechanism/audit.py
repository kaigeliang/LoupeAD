"""Independent algebraic and aggregation replay of descriptive normal evidence."""
import csv,sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *
B=ROOT/'research/outputs/course_p3_ea_mechanism_v1'
params=read(CM/'parameters/primary.json');paired=list(csv.DictReader((B/'diagnosis01/paired_decomposition.csv').open()));count=0
for r in paired:
 p=params['ad_common448_k4_s'+r['seed']][r['class_name']]['experts'][r['expert']];scale=2*p['alignment']['scale'];g0=float(r['clean_zg']);l0=float(r['clean_zl']);g=g0+float(r['delta_zg']);l=l0+float(r['delta_zl'])
 exact=((g+l+abs(g-l))-(g0+l0+abs(g0-l0)))/(2*scale)
 assert math.isclose(exact,float(r['delta_fusion']),abs_tol=1e-10)
 assert math.isclose(float(r['mean_channel_delta'])+float(r['gap_delta']),exact,abs_tol=1e-10)
 assert math.isclose(float(r['global_shapley'])+float(r['local_shapley']),exact,abs_tol=1e-10)
 switched=(g0>=l0)!=(g>=l);assert switched==(r['branch_switched']=='True')
 if not switched:assert abs(float(r['switch_bonus']))<1e-10
 assert float(r['switch_bonus'])>=-1e-10;count+=5
for name in ('response_summary','asymmetry_summary'):
 rr=list(csv.DictReader((B/'diagnosis01'/f'{name}.csv').open()))
 for r in rr:
  source=[v for v in paired if v['class_name']==r['class_name'] and v['expert']==r['expert'] and ('condition' not in r or v['condition']==r['condition'])]
  for k in ('delta_fusion','global_shapley','local_shapley','switch_bonus','mean_channel_delta','gap_delta'):
   v=math.fsum(float(x[k]) for x in source)/(len(source) if name=='response_summary' else len(source)/2)
   assert math.isclose(v,float(r[k]),abs_tol=1e-10);count+=1
for folder in ('diagnosis01','extent01'):
 rr=read(B/folder/'receipt.json')
 for name,h in rr['artifacts'].items():assert sha(B/folder/name)==h;count+=1
old_checks=0
for folder,file,key in [(OUT,'delivery_receipt.json','sha256'),(OUT/'regression_diagnosis01','verification.json','artifact_sha256'),(ROOT/'research/outputs/course_p3_brightness_probe_v1','delivery_receipt.json','artifacts')]:
 for name,h in read(folder/file)[key].items():assert sha(folder/name)==h;old_checks+=1
save(B/'audit.json',dict(status='PASS',independent_algebra_and_aggregation_checks=count,historical_artifact_hash_checks=old_checks,new_GPU_forwards=0,no_candidate_fitted=True,source_sha256=sha(Path(__file__))))
print(count,old_checks,'PASS')
