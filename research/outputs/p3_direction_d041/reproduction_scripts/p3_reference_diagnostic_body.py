import ast,hashlib,json,os,time,collections
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from sklearn.decomposition import PCA
ROOT=Path('/data/disk1/home/kgliang033/projects/aiaa3201');RUN=ROOT/'runs/course_p1p2_v1';DATA=ROOT/'data/visa_course/raw'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()
def key(x):return hashlib.sha256(x.encode()).hexdigest()[:20]
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
for p,h in SELECTION['source_sha256'].items():assert sha(ROOT/p)==h,(p,'source changed')
source=ROOT/'third_party/AnomalyDINO/src/backbones.py';tree=ast.parse(source.read_text());klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DINOv2Wrapper');fun=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='compute_background_mask');exec(compile(ast.Module(body=[fun],type_ignores=[]),str(source),'exec'))
result=dict(status='BOUNDED_ORIGINAL_METHOD_DIAGNOSTIC_COMPLETE',scope=SELECTION['scope'],selection=SELECTION,selection_file_sha256=SELECTION_SHA,CUDA_VISIBLE_DEVICES='',forward_count=0,gpu_used=False,torch_imported=False,source_sha256={str(source.relative_to(ROOT)):sha(source)},input_sha256={},cases=[])
angles=[0,45,90,135,180,225,270,315];banks={};start=time.monotonic()
def feat(image,a=0):
 p=RUN/'features/common448'/(key(image+'|'+str(a))+'.npz');result['input_sha256'][str(p.relative_to(ROOT))]=sha(p)
 meta=p.with_suffix('.json');result['input_sha256'][str(meta.relative_to(ROOT))]=sha(meta);inf=json.loads(meta.read_text());assert inf['image']==image and inf['angle']==a
 with np.load(p,allow_pickle=False) as z:f=z['features'];grid=z['grid'].tolist()
 assert f.shape==(1024,384) and grid==[32,32] and f.dtype==np.float32 and np.isfinite(f).all()
 return f
for item in SELECTION['cases']:
 t=time.monotonic();cls=item['class_name'];image=item['image'];rgbpath=DATA/image
 result['input_sha256'][str(rgbpath.relative_to(ROOT))]=sha(rgbpath)
 with Image.open(rgbpath) as im:rgb_shape=[im.height,im.width];im.convert('RGB').load()
 if cls not in banks:
  fs=[];sourceids=[]
  for ref in item['references']:
   rp=DATA/ref;result['input_sha256'][str(rp.relative_to(ROOT))]=sha(rp)
   with Image.open(rp) as im:im.convert('RGB').load()
   for angle in angles:fs.append(feat(ref,angle));sourceids.append((ref,angle))
  flat=np.concatenate(fs);banks[cls]=(flat/np.linalg.norm(flat,axis=1,keepdims=True),sourceids)
 bank,sourceids=banks[cls];features=feat(image);q=features/np.linalg.norm(features,axis=1,keepdims=True)
 np.random.seed(0);keep=compute_background_mask(None,features,(32,32),threshold=10,masking_type=True).reshape(32,32)
 pred=RUN/'predictions'/item['configuration']/cls/(key(image)+'.npz');assert sha(pred)==item['original_prediction_npz_sha256'];result['input_sha256'][str(pred.relative_to(ROOT))]=sha(pred)
 pm=pred.with_suffix('.json');result['input_sha256'][str(pm.relative_to(ROOT))]=sha(pm);meta=json.loads(pm.read_text())
 with np.load(pred,allow_pickle=False) as z:native=z['native'];native_keys=list(z.files)
 assert native.shape==(32,32)
 assert abs(float(keep.mean())-meta['extra']['mask_kept_fraction'])<1e-12
 assert meta['extra']['reference_ids']==item['references']
 gt_info=None;occupancy=None
 if item['label']:
  gp=DATA/item['mask'];result['input_sha256'][str(gp.relative_to(ROOT))]=sha(gp)
  with Image.open(gp) as im:original=np.asarray(im);gt=np.asarray(im.resize((448,448),Image.Resampling.NEAREST))
  if gt.ndim==3:gt=gt.any(axis=2)
  gt=gt>0;occupancy=gt.reshape(32,14,32,14).mean(axis=(1,3));gtpatch=occupancy>0
  gt_info=dict(original_shape=list(original.shape),resized_positive_pixels=int(gt.sum()),positive_patches=int(gtpatch.sum()),positive_patches_kept=int((gtpatch&keep).sum()),GT_pixel_mass_kept_fraction=float(occupancy[keep].sum()/occupancy.sum()),GT_positive_patches_masked_fraction=float((gtpatch&~keep).sum()/gtpatch.sum()))
  secondary=int(np.argmax(occupancy));secondary_reason='max_GT_occupancy'
 else:secondary=16*32+16;secondary_reason='fixed_center_16_16'
 primary=int(np.argmax(native));patchids=[(primary,'original_native_argmax')]
 if secondary!=primary:patchids.append((secondary,secondary_reason))
 traces=[]
 for index,reason in patchids:
  sims=bank@q[index];j=int(np.argmax(sims));d=float(max(0,1-sims[j]));ref,angle=sourceids[j//1024];rj=j%1024;qr,qc=divmod(index,32);rr,rc=divmod(rj,32);retained=bool(keep[qr,qc]);expected=d if retained else 0;err=abs(expected-float(native[qr,qc]));assert err<2e-5,(image,index,err)
  neighbors=[]
  for dr,dc in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
   if 0<=qr+dr<32 and 0<=qc+dc<32 and 0<=rr+dr<32 and 0<=rc+dc<32:
    qq=(qr+dr)*32+qc+dc;bb=(j//1024)*1024+(rr+dr)*32+rc+dc;neighbors.append(float(max(0,1-np.dot(q[qq],bank[bb]))))
  traces.append(dict(query_patch=[qr,qc],reason=reason,mask_keep=retained,GT_occupancy=float(occupancy[qr,qc]) if occupancy is not None else None,original_native=float(native[qr,qc]),recomputed_original_center_1NN_distance=d,masked_native_abs_error=err,nearest_reference=ref,angle=angle,reference_patch=[rr,rc],reference_flat_index=j,reference_border_patch=bool(rr in (0,31) or rc in (0,31)),neighbor_count=len(neighbors),neighbor_cosine_distances=neighbors,neighbor_mean_cosine_distance=float(np.mean(neighbors)) if neighbors else None,context_minus_center_description=float(np.mean(neighbors)-d) if neighbors else None,interpretation='Original NN provenance only. Neighborhood discrepancy is descriptive, not a candidate score or proof of semantic mismatch.'))
 result['cases'].append(dict(**item,rgb_original_shape=rgb_shape,prediction_arrays=native_keys,mask_kept_fraction=float(keep.mean()),mask_matches_original_fraction=True,GT_mask_diagnostic=gt_info,patches=traces,cpu_seconds=time.monotonic()-t))
result['cpu_wall_seconds']=time.monotonic()-start;result['total_selected_patches']=sum(len(c['patches']) for c in result['cases']);result['largest_native_abs_error']=max(p['masked_native_abs_error'] for c in result['cases'] for p in c['patches']);print(json.dumps(result,ensure_ascii=False,allow_nan=False))
