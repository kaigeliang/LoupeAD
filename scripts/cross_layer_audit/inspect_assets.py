"""Read-only Stage A inventory; no model construction, image/mask decoding, or inference."""
import argparse,csv,hashlib,json,zipfile
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
INV=ROOT/'research/outputs/deep_position_control_v1/cache_inventory.json'
CONTRACT=ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'
PRIOR=ROOT/'research/outputs/retrieval_evidence_implementation_v1/b_review/static_pre_review.json'
PROTOCOL=ROOT/'research/course/crop_fusion_v2/protocol.json'
SEAL=ROOT/'research/outputs/reference_influence_audit_v1/seal.json'
PROTOCOL_SHA='dce5fe00aacea73f8f843782d7954ac719aa849e9a548d3890e092e2ed158e39'
SOURCE=Path('/data/disk1/home/kgliang033/projects/aiaa3201')
EXPECTED={'weight':'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9','wrapper':'2eabacad58f9fa2295afac29120d27a3143c25fb95e0293fcc3542e4905f6540','dinov2':'7799a260f2d7d0fe197331d08502fb8c542f9b7424723650f6a39b64fa2639ea'}
SOURCES={'weight':SOURCE/'weights/dinov2_vits14_pretrain.pth','wrapper':SOURCE/'third_party/AnomalyDINO/src/backbones.py','dinov2':SOURCE/'third_party/dinov2/dinov2/models/vision_transformer.py'}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def expected_grid(wh):
 w,h=map(int,wh)
 if min(w,h)<=0:raise ValueError('Invalid image geometry')
 if w<=h:rw,rh=448,int(448*h/w)
 else:rh,rw=448,int(448*w/h)
 return [rh//14,rw//14]

def verify_binding():
 seal=read(SEAL)
 if seal['status']!='PREDICTIONS_SEALED' or sha(INV)!=seal['bindings']['inventory'] or sha(CONTRACT)!=seal['bindings']['contract'] or sha(PROTOCOL)!=PROTOCOL_SHA:raise ValueError('Frozen input binding mismatch')

def inspect(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=False)
 verify_binding()
 inventory=read(INV); entries=inventory['entries'];contract=read(CONTRACT);scope=contract['scope']
 if len(entries)!=587 or len({e['key'] for e in entries})!=587:raise ValueError('Inventory count/identity')
 expected={(s['dataset'],s['class_name'],im,a,'reference') for s in scope for im in s['reference'] for a in range(0,360,45)}|{(s['dataset'],s['class_name'],im,0,role) for s in scope for role in ('calibration','test') for im in s[role]}
 actual={(e['dataset'],e['class_name'],e['image'],e['angle'],e['role']) for e in entries}
 if len(expected)!=587 or actual!=expected:raise ValueError('Cohort differs')
 refs=defaultdict(set)
 for e in entries:
  if e['role']=='reference':refs[(e['dataset'],e['class_name'],e['image'])].add(e['angle'])
 if len(refs)!=16 or any(v!=set(range(0,360,45)) for v in refs.values()):raise ValueError('Reference rotation grouping')
 src={k:{'path':str(p),'sha256':sha(p)} for k,p in SOURCES.items()}
 for k,e in src.items():
  if e['sha256']!=EXPECTED[k]:raise ValueError('Source/weights SHA mismatch: '+k)
 old=Path(entries[0]['path']).parent.parent
 for n,h in contract['baseline_receipts'].items():
  if sha(old/n)!=h:raise ValueError('Baseline receipt '+n)
 for n,h in read(old/'score_seal.json')['files'].items():
  if sha(old/n)!=h:raise ValueError('Baseline seal '+n)
 specs={(s['dataset'],s['class_name']):s for s in scope}; result=[];unknown=[];members=Counter();bytes_total=0
 for e in entries:
  path=Path(e['path'])
  if sha(path)!=e['sha256']:raise ValueError('Cache SHA '+str(path))
  with zipfile.ZipFile(path) as z: names=tuple(sorted(z.namelist()));members[names]+=1
  if names!=('features.npy','grid.npy','input_sha256.npy'):raise ValueError('Unexpected NPZ schema')
  with np.load(path,allow_pickle=False) as z:
   f=z['features'];grid=tuple(int(v) for v in z['grid'])
   if list(grid)!=e['grid'] or f.shape!=(grid[0]*grid[1],384) or f.dtype!=np.float32 or not np.isfinite(f).all() or str(z['input_sha256'])!=e['input_sha256']:raise ValueError('Cache content '+str(path))
  asset=specs[e['dataset'],e['class_name']]['expected_assets'][e['image']]
  if list(grid)!=expected_grid(asset['size_wh']):raise ValueError('Official grid/geometry mismatch')
  nbytes=grid[0]*grid[1]*384*4; bytes_total+=nbytes
  row={k:e[k] for k in ('dataset','class_name','image','angle','role','key','path','sha256','grid','input_sha256')};row.update(image_sha256=asset['image_sha256'],image_sha256_status='HISTORICAL_EXPECTED_RGB_NOT_READ',input_sha256_status='CACHE_AND_INVENTORY_MATCH_NO_FRESH_PREPROCESS',size_wh=asset['size_wh'],source_file=e['image'] if e['role']=='reference' else None,l12_status='PRESENT_HASH_AND_GEOMETRY_VERIFIED',l12_dtype='float32',per_layer_raw_bytes=nbytes)
  result.append(row)
  for layer in (3,6,9):unknown.append(dict(dataset=e['dataset'],class_name=e['class_name'],image=e['image'],role=e['role'],angle=e['angle'],key=e['key'],layer=layer,grid_h=grid[0],grid_w=grid[1],status='NO_QUALIFIED_CACHE_IN_INVENTORY',required_raw_bytes=nbytes))
 receipt=read(ROOT/'research/outputs/retrieval_evidence_implementation_v1/cpu_validation/official_identity/qualification.json')
 if receipt['status']!='CACHED_OFFICIAL_IDENTITY_PASS' or len(receipt['rows'])!=459:raise ValueError('Historic parity receipt')
 counts=Counter((e['dataset']+'/'+e['class_name'],e['role']) for e in entries)
 manifest={'status':'L12_CACHE_IDENTITY_VERIFIED_MID_NOT_QUALIFIED','entries':result,'sources':src,'input_hashes':{str(p.relative_to(ROOT)):sha(p) for p in (INV,CONTRACT,PROTOCOL,PRIOR)},'counts':[{'class':c,'role':r,'views':n} for (c,r),n in sorted(counts.items())], 'taps_one_based':[3,6,9,12],'api_zero_based':[2,5,8,11],'norm':'get_intermediate_layers norm=True applies model final LayerNorm to each tap; excludes CLS/register tokens; row L2 is applied only for distance retrieval', 'old_l12_identity_receipt':{'status':receipt['status'],'rows':len(receipt['rows']),'max_native_error':receipt['max_native_error'],'max_rendered_error':receipt['max_rendered_error'],'sha256':sha(ROOT/'research/outputs/retrieval_evidence_implementation_v1/cpu_validation/official_identity/qualification.json'),'qualification':'historical cached score parity, not fresh encoder tensor parity'},'candidate_prior_mid':'old crosslayer [5,11] has 31 pcb1 image ID overlaps only; l2-normalized, no qualified whole target cache; not exhaustive absence proof','unqualified_intermediate_rows':len(unknown),'additional_forward_views_upper_bound':len(entries),'extra_layer_payload_bytes_uncompressed_upper_bound':3*bytes_total,'forward_condition':'all four taps may be captured in one forward per view; actual count could fall only after independent cache qualification; L12 emitted in same forward is parity evidence and excluded from 3-layer storage estimate','actual_new_forwards':0,'rgb_decodes':0,'gt_decodes':0,'gpu_calls':0}
 dump(out/'layer_asset_manifest.json',manifest)
 with (out/'missing_layer_assets.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(unknown[0]),lineterminator='\n');writer.writeheader();writer.writerows(unknown)
 dump(out/'extractor_qualification.json',{'status':'NOT_QUALIFIED_NO_NEW_FORWARD','reason':'historical L12 cached score parity is not fresh per-element extractor parity; smoke test and full L12 parity require authorized encoder input','historical_l12_receipt':manifest['old_l12_identity_receipt'],'taps_one_based':[3,6,9,12],'api_zero_based':[2,5,8,11],'tensor_tolerance':'UNFROZEN_PENDING_PRE_RUN_EXECUTION_CONTRACT','forward_count':0})
 print(json.dumps({'views':len(result),'unqualified_layer_views':len(unknown),'upper_forward_views':len(entries),'three_layer_payload_bytes':3*bytes_total,'counts':manifest['counts'],'source_sha':src},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();inspect(a.output)
