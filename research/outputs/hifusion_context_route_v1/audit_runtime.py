"""Post-run file and lossless-shift integrity audit; no model forwards."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent;SOURCE=Path.home()/'runs/hifusion_context_halo_20261115/source';SUB=Path.home()/'runs/hifusion_dualscale_memory_20261116'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
p=read(ROOT/'protocol.json');seal=read(ROOT/'score_seal.json');assert seal['protocol_sha256']==sha(ROOT/'protocol.json');count=0
for files,base in [(p['code_hashes'],ROOT),(p['input_hashes'],ROOT),(seal['files'],ROOT),(read(ROOT/'dependencies.json')['files'],SOURCE)]:
 for f,h in files.items():assert sha(base/f)==h,(base,f);count+=1
assert seal['forward_views']==14472 and seal['training_updates']==0
receipt=read(SUB/'subspace/controller_receipt.json');pre=read(SUB/'subspace/preflight.json');mp=read(SUB/'subspace_memory_plan.json');expected=p['subspace_memory_plan_sha256']
assert receipt['status']=='COMPLETE' and receipt['memory_execution_plan_sha256']==expected==sha(SUB/'subspace_memory_plan.json')==pre['memory_execution_plan_sha256']
assert sha(Path(pre['patched_extractor_path']))==mp['patched_extractor_sha256']==pre['patched_extractor_sha256']
assert sha(SUB/'subspace_image_only.py')==pre['generated_runner_sha256']
for f,h in pre['input_hashes'].items():assert sha(Path(f))==h,f;count+=1
for f,h in pre['source_code_hashes'].items():assert sha(Path(f))==h,f;count+=1
assert len(receipt['cells'])==9 and sum(x['forward_views'] for x in receipt['cells'])==4248
queries={};max_parity=0
for cell in receipt['cells']:
 f=SUB/'subspace'/(cell['cell']+'.json');assert sha(f)==cell['sha256'];e=read(f);assert e['preflight_sha256']==sha(SUB/'subspace/preflight.json')
 assert e['parity_pass'];max_parity=max(max_parity,e['parity_max_abs_error'])
 for r in e['rows']:
  key=(r['image'],r['condition']);value=(r['path'],r['group'])
  if key in queries:assert queries[key]==value
  queries[key]=value
sys.path.insert(0,str(SOURCE));import geometry
nshift=0
for (im,co),(path,group) in queries.items():
 if co!='shift_12_m8':continue
 with Image.open(SOURCE/'assets/rgb'/im) as f:original=np.asarray(f.convert('RGB'))
 with Image.open(path) as f:actual=np.asarray(f.convert('RGB'))
 expected_rgb=geometry.stress_rgb(original,co);assert np.array_equal(actual,expected_rgb),(im,co);nshift+=1
assert nshift==510
par=read(ROOT/'parity.json');assert len(par['rows'])==3960
out={'status':'PASS','files_hashed':count,'candidate_seal_files':len(seal['files']),'candidate_forward_views':seal['forward_views'],'subspace_forward_views':sum(x['forward_views'] for x in receipt['cells']),'shift_rgb_pixel_exact':nshift,'subspace_clean_parity_count':18,'subspace_clean_parity_max_error':max_parity,'candidate_old_score_parity_rows':len(par['rows']),'max_original_hf_score_error':max(r['HiFusion_score_abs_error'] for r in par['rows']),'max_original_native_error':max(r['native_abs_error'] for r in par['rows']),'subset_distance_max_violation':par['subset_max_violation'],'new_model_forwards':0,'scope':'A file/raster audit, not independent encoder/PCA replay; limited18 clean parity only. Does not establish general Subspace robustness.','script_sha256':sha(Path(__file__)),'score_seal_sha256':sha(ROOT/'score_seal.json'),'subspace_receipt_sha256':sha(SUB/'subspace/controller_receipt.json')}
(ROOT/'runtime_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
