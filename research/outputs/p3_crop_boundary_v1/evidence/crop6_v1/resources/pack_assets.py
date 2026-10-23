"""CPU-only asset delta; no scores, GPU, or existing experiment modifications."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,gzip,hashlib,json,shutil,tarfile,time
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from scipy.ndimage import label

CLASSES=['candle','capsules','cashew','chewinggum','fryum','pipe_fryum']
SEEDS=[17,29,43]
CONDITIONS=['clean','dim_070','bright_130','shift_12_m8']
WEIGHT='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
def read(p):
 with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def inv(folder):return {str(p.relative_to(folder)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(folder.rglob('*')) if p.is_file()}
def main(root,out,prior):
 start=time.time();cv2.setNumThreads(1);out.mkdir(parents=True,exist_ok=False);assets=out/'assets';assets.mkdir();source=[]
 prior=read(prior);m=read(root/'research/outputs/course_p1p2/manifest.json');af=root/'research/outputs/course_p3_af_v1';ap=read(af/'execution_protocol.json');am=read(af/'artifact_manifest.json')['sha256']
 for f in ['scores.json.gz','execution_protocol.json']:assert sha(af/f)==am[f],f
 scores=read(af/'scores.json.gz');idx={(r['class_name'],r['seed'],r['image']):r for r in scores if r['condition']=='clean'}
 material={x['path']:x['sha256'] for x in read(root/'data/visa_course/materialization.json')['files']}
 manifest={'version':'crop6-v1-assets','K':4,'seeds':SEEDS,'conditions':CONDITIONS,'class_order':CLASSES,'classes':{},'records':[],'rgb_root':'assets/rgb','parity_images':[],'clean_baseline_index':{}}
 rgb=[]
 for cls in CLASSES:
  spec=m['classes'][cls];g=ap['normal_groups'][cls];refs={str(s):spec['references'][str(s)]['4'] for s in SEEDS};groups={a:g[a] for a in ['normal_fit','normal_threshold']};groups['test']=spec['test'];images=sum(groups.values(),[])
  assert len(groups['normal_fit'])==len(groups['normal_threshold'])==50 and len(images)==len(set(images))
  for rr in refs.values():assert len(rr)==4 and not set(rr)&set(images)
  manifest['classes'][cls]={'references':refs,**groups};manifest['clean_baseline_index'][cls]=images;rgb+=images+sum(refs.values(),[])
  for group,imlist in groups.items():
   for condition in (CONDITIONS if group=='test' else ['clean']):
    for image in imlist:manifest['records'].append(dict(class_name=cls,image=image,group=group,condition=condition))
  ad=np.empty((3,len(images),32,32),np.float32);keep=np.empty((len(images),32,32),np.uint8);hp=np.empty((3,len(images)));ha=hp.copy();hm=hp.copy()
  for i,image in enumerate(images):
   fp=root/'runs/course_p3_af_v1/features'/(key('|'.join(map(str,[image,'clean',448,0,None])))+'.npz');fm=read(fp.with_suffix('.json'));fh=sha(fp);assert fh==fm['sha256'] and fm['image']==image
   with np.load(fp) as z:keep[i]=z['keep'];assert keep[i].shape==(32,32)
   source.append({'path':str(fp.relative_to(root)),'sha256':fh})
   for si,seed in enumerate(SEEDS):
    rp=root/'runs/course_p3_af_v1/raw'/str(seed)/cls/(key(image+'|clean')+'.npz');rm=read(rp.with_suffix('.json'));rh=sha(rp);assert rh==rm['sha256']
    with np.load(rp) as z:ad[si,i]=z['AD']
    assert np.isfinite(ad[si,i]).all() and not ad[si,i][~keep[i].astype(bool)].any()
    row=idx[(cls,seed,image)];assert row['role']==('test' if image in groups['test'] else 'calibration')
    hp[si,i]=row['scores']['AD_P'];ha[si,i]=row['scores']['AD'];hm[si,i]=row['ad_map_max'];source.append({'path':str(rp.relative_to(root)),'sha256':rh})
  (assets/'clean_baseline').mkdir(exist_ok=True);np.savez_compressed(assets/'clean_baseline'/f'{cls}.npz',nativeAD=ad,keep=keep,historical_ad_p=hp,historical_ad=ha,historical_map_max=hm,images=np.asarray(images),seeds=np.asarray(SEEDS))
  manifest['parity_images']+=g['normal_fit'][:2]
  print(json.dumps({'stage':'BASELINE_PACKED','class_name':cls,'records':len(images)}),flush=True)
 assert len(manifest['records'])==4440 and len(set(rgb))==1631
 parity=[]
 for image in manifest['parity_images']:
  p=root/'runs/course_p1p2_v1/features/common448'/(key(image+'|0')+'.npz')
  with np.load(p) as z:parity.append(z['features'].astype(np.float32));assert parity[-1].shape==(1024,384)
  source.append({'path':str(p.relative_to(root)),'sha256':sha(p)})
 np.savez_compressed(assets/'parity.npz',features=np.asarray(parity),images=np.asarray(manifest['parity_images']))
 dims={};reuse={};needed={};rgbbytes=0;delta_rgb=0
 for image in sorted(set(rgb)):
  p=root/'data/visa_course/raw'/image;h=sha(p);assert h==material[image];rel='rgb/'+image
  with Image.open(p) as im:w,hh=im.size
  dims[image]={'width':w,'height':hh,'dx':round(12*w/448),'dy':round(-8*hh/448),'bytes':p.stat().st_size,'sha256':h};needed[rel]={'bytes':p.stat().st_size,'sha256':h};rgbbytes+=p.stat().st_size
  if rel in prior and prior[rel]['sha256']==h:reuse[rel]=needed[rel]
  else:
   dest=assets/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest);assert sha(dest)==h;delta_rgb+=p.stat().st_size
 pins=read(root/'research/course/source_snapshots.json')
 for name,h in pins['dinov2']['files'].items():
  p=root/'third_party/dinov2'/name;rel='third_party/dinov2/'+name;assert sha(p)==h and prior[rel]['sha256']==h;needed[rel]={'bytes':p.stat().st_size,'sha256':h};reuse[rel]=needed[rel]
 p=root/'weights/dinov2_vits14_pretrain.pth';rel='weights/'+p.name;assert sha(p)==WEIGHT and prior[rel]['sha256']==WEIGHT;needed[rel]={'bytes':p.stat().st_size,'sha256':WEIGHT};reuse[rel]=needed[rel]
 p=root/'third_party/AnomalyDINO/src/backbones.py';h=pins['AnomalyDINO']['files']['src/backbones.py'];assert sha(p)==h;dest=assets/'third_party/AnomalyDINO/src/backbones.py';dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
 save(assets/'manifest.json',manifest);save(assets/'rgb_inventory.json',dims)
 needed.update(inv(assets));save(out/'assets_inventory.json',needed);save(out/'reuse_inventory.json',reuse)
 inputs={str(p.relative_to(root)):sha(p) for p in [root/'research/outputs/course_p1p2/manifest.json',af/'execution_protocol.json',af/'scores.json.gz',af/'artifact_manifest.json',root/'research/course/source_snapshots.json',root/'data/visa_course/materialization.json']}
 save(out/'source_inventory.json',{'input_sha256':inputs,'raw_and_feature_inputs':source,'dinov2_source_sha256':pins['dinov2']['files'],'AnomalyDINO_backbones_sha256':h,'weight_sha256':WEIGHT})
 freeze={'status':'INPUTS_FROZEN_BEFORE_EVALUATION_PACKAGE','unix':time.time(),'rgb_images':len(dims),'unique_query_images':1560,'query_condition_records':4440,'seed_query_condition_records':13320,'test_condition_records':3840,'unique_test_images':960,'references_unique':71,'reference_occurrences':72,'rawparity_images':manifest['parity_images'],'rgb_bytes':rgbbytes,'delta_rgb_bytes':delta_rgb,'reuse_files':len(reuse),'reuse_rgb_count':sum(k.startswith('rgb/') for k in reuse),'final_assets_bytes':sum(v['bytes'] for v in needed.values()),'delta_assets_bytes':sum(v['bytes'] for v in inv(assets).values()),'assets_manifest_sha256':sha(assets/'manifest.json'),'assets_inventory_sha256':sha(out/'assets_inventory.json'),'script_sha256':sha(__file__),'producer_explicit_labels':False,'producer_mask_paths':False,'score_computation':False,'gpu':False,'seconds':time.time()-start}
 save(out/'assets_input_freeze.json',freeze);print(json.dumps(freeze),flush=True)
 # Only after input identities are frozen: separate sealed evaluator inputs.
 ev=out/'evaluation';ev.mkdir();samples={s['image']:s for s in m['samples']};masks=[];ei=[];masksrc=[]
 for cls in CLASSES:
  for image in manifest['classes'][cls]['test']:
   s=samples[image];labelval=int(s['label']);mp=s['mask'];d=dims[image];w,hh=d['width'],d['height']
   if mp:
    p=root/'data/visa_course/raw'/mp;mh=sha(p);assert mh==material[mp]
    with Image.open(p) as im:native=np.asarray(im.convert('L'))>0
    masksrc.append({'path':str(p.relative_to(root)),'sha256':mh})
   else:native=np.zeros((hh,w),bool)
   assert native.shape==(hh,w) and bool(native.any())==bool(labelval)
   cc,ncomp=label(native,np.ones((3,3)));rawpixels=int(native.sum())
   for condition in CONDITIONS:
    if condition=='shift_12_m8':
     mat=np.float32([[1,0,d['dx']],[0,1,d['dy']]])
     transformed=cv2.warpAffine(native.astype(np.uint8),mat,(w,hh),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101)>0
     comptrans=cv2.warpAffine(cc.astype(np.float32),mat,(w,hh),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REFLECT_101).astype(np.int32)
     represented=int(np.count_nonzero(np.unique(comptrans)))
    else:transformed=native;represented=ncomp
    small=np.asarray(Image.fromarray(transformed.astype(np.uint8)*255).resize((448,448),Image.Resampling.NEAREST))>0
    masks.append(small.astype(np.uint8));ei.append({'image':image,'class_name':cls,'condition':condition,'label':labelval,'mask':mp,'width':w,'height':hh,'dx':d['dx'] if condition=='shift_12_m8' else 0,'dy':d['dy'] if condition=='shift_12_m8' else 0,'native_mask_pixels':rawpixels,'transformed_native_mask_pixels':int(transformed.sum()),'mask448_pixels':int(small.sum()),'native_components':int(ncomp),'transformed_native_represented_components':int(represented),'transformed_native_disappeared_components':int(ncomp-represented)})
  print(json.dumps({'stage':'EVALUATOR_PACKED','class_name':cls}),flush=True)
 assert len(ei)==3840
 np.savez_compressed(ev/'masks.npz',masks=np.asarray(masks,dtype=np.uint8));save(ev/'index.json',ei)
 save(out/'evaluation_package_receipt.json',{'status':'SEALED_EVALUATOR_ONLY_DO_NOT_READ_BEFORE_SCORE_FREEZE','unix':time.time(),'input_freeze_sha256':sha(out/'assets_input_freeze.json'),'test_condition_records':3840,'mask_shape':[3840,448,448],'geometry':'Source native uint8 binary GT shifted by dx=round(12*w/448),dy=round(-8*h/448),cv2 INTER_NEAREST BORDER_REFLECT_101; then PIL NEAREST448. clean/dim/bright GT unchanged.','inventory':inv(ev),'source_mask_hashes':masksrc,'GT_used_for_metrics_only':True})
 tar=out.parent/(out.name+'.tar')
 with tarfile.open(tar,'w') as t:
  for p in sorted(out.rglob('*')):
   if p.is_file():t.add(p,arcname=str(p.relative_to(out)),recursive=False)
 receipt={'status':'DELTA_PACKAGE_READY','created_unix':time.time(),'package_path':str(tar),'package_bytes':tar.stat().st_size,'package_sha256':sha(tar),'seconds':time.time()-start,'gpu':False,'inference':False,'final_asset_files':len(needed),'reused_asset_files':len(reuse),'new_asset_files':len(inv(assets))}
 save(out.parent/'package_receipt.json',receipt);print(json.dumps(receipt),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);a=p.parse_args();main(a.root,a.out,a.prior)
