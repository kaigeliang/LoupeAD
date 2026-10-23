"""Prepare bounded crop inputs; CPU only, no inference and no Git writes."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, gzip, hashlib, json, shutil, time, tarfile
from pathlib import Path
import numpy as np
from PIL import Image

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def read(p):
 with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def inventory(folder):return {str(p.relative_to(folder)):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(folder.rglob('*')) if p.is_file()}
def main(root,out):
 start=time.time();out.mkdir(parents=True,exist_ok=False);assets=out/'assets';assets.mkdir()
 classes=['capsules','cashew'];mf=root/'research/outputs/course_p1p2/manifest.json';af=root/'research/outputs/course_p3_af_v1';run=root/'runs/course_p3_af_v1';p1=root/'runs/course_p1p2_v1'
 m=read(mf);proto=read(af/'execution_protocol.json');scores=read(af/'scores.json.gz');am=read(af/'artifact_manifest.json')['sha256']
 for f in ['scores.json.gz','execution_protocol.json']:assert sha(af/f)==am[f],f
 idx={(r['class_name'],r['image']):r for r in scores if r['seed']==17 and r['condition']=='clean' and r['class_name'] in classes}
 manifest={'version':'crop-v1-assets','seed':17,'K':4,'condition':'clean','class_order':classes,'classes':{},'records':[],'rgb_root':'assets/rgb','parity_images':[]}
 inputhash={str(p.relative_to(root)):sha(p) for p in [mf,af/'execution_protocol.json',af/'artifact_manifest.json',af/'scores.json.gz',root/'research/course/source_snapshots.json']}
 raw=[];keep=[];sp=[];sg=[];lm=[];source=[];rgbids=[]
 for cls in classes:
  spec=m['classes'][cls];g=proto['normal_groups'][cls];refs=spec['references']['17']['4'];assert len(refs)==4
  groups={x:g[x] for x in ['normal_fit','normal_threshold']};groups['test']=spec['test']
  assert len(groups['normal_fit'])==len(groups['normal_threshold'])==50
  assert not set(refs)&set(sum(groups.values(),[]))
  assert len(set(sum(groups.values(),[])))==sum(map(len,groups.values()))
  manifest['classes'][cls]={'references':refs,**groups};rgbids.extend(refs)
  for group,images in groups.items():
   for image in images:
    row=idx[(cls,image)];assert row['role']==('test' if group=='test' else 'calibration')
    rp=run/'raw/17'/cls/(key(image+'|clean')+'.npz');meta=read(rp.with_suffix('.json'));assert sha(rp)==meta['sha256']
    fp=run/'features'/(key('|'.join(map(str,[image,'clean',448,0,None])))+'.npz');fm=read(fp.with_suffix('.json'));assert sha(fp)==fm['sha256']
    with np.load(rp) as z:a=z['AD'].copy()
    with np.load(fp) as z:k=z['keep'].astype(bool).reshape(32,32)
    assert a.shape==(32,32) and np.isfinite(a).all() and not a[~k].any()
    manifest['records'].append({'image':image,'class_name':cls,'group':group})
    raw.append(a);keep.append(k);sp.append(row['scores']['AD_P']);sg.append(row['scores']['AD']);lm.append(row['ad_map_max']);rgbids.append(image)
    source.extend([{'path':str(rp.relative_to(root)),'sha256':sha(rp)},{'path':str(fp.relative_to(root)),'sha256':sha(fp)}])
  manifest['parity_images'].extend(g['normal_fit'][:2])
 assert len(manifest['records'])==510 and len(set(rgbids))==518
 pf=[]
 for image in manifest['parity_images']:
  p=p1/'features/common448'/(key(image+'|0')+'.npz')
  with np.load(p) as z:pf.append(z['features'].astype(np.float32));assert pf[-1].shape==(1024,384)
  source.append({'path':str(p.relative_to(root)),'sha256':sha(p)})
 np.savez_compressed(assets/'baseline.npz',nativeAD=np.asarray(raw,dtype=np.float32),keep=np.asarray(keep,dtype=np.uint8),historical_ad_p=np.asarray(sp),historical_ad=np.asarray(sg),historical_map_max=np.asarray(lm),parity_features=np.asarray(pf,dtype=np.float32))
 dims={};bytes_rgb=0
 for image in rgbids:
  p=root/'data/visa_course/raw'/image;dest=assets/'rgb'/image;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
  with Image.open(p) as im:wh=list(im.size)
  h=sha(p);assert sha(dest)==h
  dims[image]={'width':wh[0],'height':wh[1],'bytes':p.stat().st_size,'sha256':h};bytes_rgb+=p.stat().st_size
 save(assets/'manifest.json',manifest);save(assets/'rgb_inventory.json',dims)
 w=root/'weights/dinov2_vits14_pretrain.pth';assert sha(w)=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
 (assets/'weights').mkdir();shutil.copyfile(w,assets/'weights'/w.name)
 sourcepins=read(root/'research/course/source_snapshots.json')['dinov2']['files']
 # Only pinned files are packaged, never a mutable full checkout.
 for name,digest in sourcepins.items():
  p=root/'third_party/dinov2'/name;assert sha(p)==digest
  dest=assets/'third_party/dinov2'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
 save(out/'source_inventory.json',{'input_sha256':inputhash,'raw_and_feature_inputs':source,'dinov2_source_sha256':sourcepins,'weight_sha256':sha(w),'parity_features':'raw float32 cached encoder features, not normalized'})
 ainv=inventory(assets);save(out/'assets_inventory.json',ainv)
 freeze={'status':'INPUTS_FROZEN_BEFORE_EVALUATION_PACKAGE','unix':time.time(),'rgb_images':518,'query_records':510,'test_records':310,'calibration_records':200,'references':8,'parity_images':manifest['parity_images'],'rgb_bytes':bytes_rgb,'assets_bytes':sum(x['bytes'] for x in ainv.values()),'assets_manifest_sha256':sha(assets/'manifest.json'),'assets_inventory_sha256':sha(out/'assets_inventory.json'),'producer_explicit_test_labels':False,'producer_mask_paths':False,'score_computation':False,'gpu':False,'script_sha256':sha(__file__),'seconds':time.time()-start}
 save(out/'assets_input_freeze.json',freeze);print(json.dumps(freeze),flush=True)
 # Separate evaluator-only package built only AFTER the input freeze exists.
 ev=out/'evaluation';ev.mkdir();samples={s['image']:s for s in m['samples']};labels=[];masks=[];mi=[];masksource=[]
 for r in manifest['records']:
  if r['group']!='test':continue
  s=samples[r['image']];label=int(s['label']);mp=s['mask'];assert label in [0,1]
  if mp:
   p=root/'data/visa_course/raw'/mp
   with Image.open(p) as im:a=np.asarray(im.convert('L').resize((448,448),Image.Resampling.NEAREST))>0
   masksource.append({'path':str(p.relative_to(root)),'sha256':sha(p)})
  else:a=np.zeros((448,448),bool)
  assert bool(a.any())==bool(label)
  labels.append({'image':r['image'],'label':label,'mask':mp});masks.append(a.astype(np.uint8));mi.append({'image':r['image']})
 np.savez_compressed(ev/'masks.npz',masks=np.asarray(masks,dtype=np.uint8));save(ev/'mask_index.json',mi);save(ev/'labels.json',labels)
 save(out/'evaluation_package_receipt.json',{'status':'SEALED_EVALUATOR_ONLY_DO_NOT_READ_BEFORE_SCORE_FREEZE','unix':time.time(),'input_freeze_sha256':sha(out/'assets_input_freeze.json'),'test_records':len(labels),'mask_shape':[310,448,448],'geometry':'PIL NEAREST resize original binary GT to448','inventory':inventory(ev),'source_mask_hashes':masksource,'no_visual_inspection':True})
 # Include inventories beside assets; evaluator directory is explicitly separate.
 tar=out.parent/(out.name+'.tar')
 with tarfile.open(tar,'w') as t:
  for p in sorted(out.rglob('*')):
   if p.is_file():t.add(p,arcname=str(p.relative_to(out)),recursive=False)
 receipt={'status':'PACKAGE_READY','created_unix':time.time(),'package_path':str(tar),'package_bytes':tar.stat().st_size,'package_sha256':sha(tar),'unpacked_files':len(inventory(out)),'seconds':time.time()-start,'gpu':False,'inference':False,'dataset_count':518,'query_count':510,'scorer_evaluation_access':'forbidden until score freeze'}
 save(out.parent/'package_receipt.json',receipt);print(json.dumps(receipt),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out)
