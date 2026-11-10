"""Read-only check of A.2 reuse and frozen 587-view future extraction plan."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from .inspect_assets import sha,read
from .taps import compare_l12
ROOT=Path(__file__).resolve().parents[2]
MANIFEST=ROOT/'research/outputs/cross_layer_evidence_audit_v1/stagea_attempt02/layer_asset_manifest.json'
A2=ROOT/'research/outputs/cross_layer_evidence_audit_v1/a2_attempt01/qualification.json'
CONTRACT=ROOT/'research/outputs/cross_layer_evidence_audit_v1/a2_execution_contract.json'
SMOKE=Path('/data/disk1/home/kgliang033/runs/cross_layer_evidence_audit_a2_20261110/attempt01')

def build_plan():
 m=read(MANIFEST);q=read(A2);c=read(CONTRACT)
 if q['status']!='A2_SMOKE_PASS' or q['contract_sha256']!=sha(CONTRACT) or q['forward_calls']!=4:raise ValueError('A.2 qualification binding')
 entries=m['entries'];index={e['key']:e for e in entries}
 if len(entries)!=587 or len(index)!=587:raise ValueError('Manifest uniqueness')
 if q['layers_one_based']!=[3,6,9,12] or q['norm']!='final LayerNorm, raw float32; no row L2':raise ValueError('Tap semantics')
 if q['rows']!=read(SMOKE/'qualification.json')['rows']:raise ValueError('Smoke receipt changed')
 if sha(SMOKE/'qualification.json')!=sha(A2):raise ValueError('Smoke qualification bytes changed')
 if len(c['views'])!=4 or len(q['rows'])!=4:raise ValueError('Smoke coverage')
 smoke=[]
 for row,view in zip(q['rows'],c['views']):
  if row['view']!=view:raise ValueError('Smoke contract/view mismatch')
  e=index.get(view['key'])
  if not e or any(e[k]!=value for k,value in view.items()):raise ValueError('Smoke target identity mismatch')
  f=SMOKE/row['file'];orig=Path(e['path'])
  if f.parent!=SMOKE or sha(f)!=row['sha256'] or sha(orig)!=e['sha256']:raise ValueError('Smoke/original hash mismatch')
  with np.load(f,allow_pickle=False) as z,np.load(orig,allow_pickle=False) as original:
   if set(z.files)!={'L3','L6','L9','L12','grid','input_sha256'}:raise ValueError('Smoke feature schema')
   if list(z['grid'])!=e['grid'] or str(z['input_sha256'])!=e['input_sha256'] or str(original['input_sha256'])!=e['input_sha256']:raise ValueError('Input identity')
   for layer in (3,6,9,12):
    x=z[f'L{layer}']
    if x.dtype!=np.float32 or x.shape!=(e['grid'][0]*e['grid'][1],384) or not np.isfinite(x).all():raise ValueError('Smoke tensor invalid')
   parity=compare_l12(z['L12'],original['features'],atol=0)
  smoke.append({'key':view['key'],'path':str(f),'sha256':row['sha256'],'l12_max_abs_error':parity['max_abs_error']})
 keys={x['key'] for x in smoke}
 if len(keys)!=4:raise ValueError('Duplicate smoke keys')
 remaining=[e for e in entries if e['key'] not in keys]
 if len(remaining)!=583:raise ValueError('Remaining cohort count')
 payload3=sum(e['per_layer_raw_bytes']*3 for e in remaining);payload4=sum(e['per_layer_raw_bytes']*4 for e in remaining)
 proposal={'status':'STAGE_A_REUSE_PREFLIGHT_PASS_FULL_EXECUTION_NOT_AUTHORIZED','input_manifest_sha256':sha(MANIFEST),'a2_qualification_sha256':sha(A2),'a2_contract_sha256':sha(CONTRACT),'smoke_reused':smoke,'smoke_count':4,'remaining_count':583,'remaining':remaining,'remaining_3layer_uncompressed_bytes':payload3,'remaining_4layer_uncompressed_bytes':payload4,'new_forward_calls_if_no_retries':583,'total_including_smoke':587,'historically_exposed_test':379,'new_forward_calls_executed':0,'rgb_decodes':0,'gt_decodes':0,'gpu_calls':0,'training_updates':0,'timing_caveat':'A2 four calibration single-view forwards include cold and warmed timing; do not treat as validated end-to-end throughput or peak for full cohort.'}
 return proposal

def prepare(output):
 proposal=build_plan();remaining=proposal['remaining']
 out=Path(output);out.mkdir(parents=True,exist_ok=False);(out/'reuse_plan.json').write_text(json.dumps(proposal,indent=2,allow_nan=False)+'\n')
 with (out/'remaining_views.csv').open('w',newline='') as f:
  fields=['dataset','class_name','image','role','angle','key','image_sha256','input_sha256','grid','sha256'];w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n',extrasaction='ignore');w.writeheader();w.writerows(remaining)
 print(json.dumps({k:v for k,v in proposal.items() if k not in ('remaining','smoke_reused')},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();prepare(a.output)
