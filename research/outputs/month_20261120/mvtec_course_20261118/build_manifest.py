"""Freeze disjoint normal calibration/reference and test identities on MVTec AD."""
import hashlib,json,random
from pathlib import Path
home=Path.home();source=home/'projects/aiaa3201-mvtec-ad-baselines/data/mvtec_ad/raw';out=home/'projects/related_baselines_setup_20261117/mvtec_course_20261118'
if out.exists():raise RuntimeError(f'refusing overwrite {out}')
classes=['bottle','cable','capsule','carpet','grid','hazelnut','leather','metal_nut','pill','screw','tile','toothbrush','transistor','wood','zipper']; seeds=[0,1,2];shots=[1,2,4,8]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(4194304),b''):h.update(x)
 return h.hexdigest()
classes_data={};hashes={};gt={}
for c in classes:
 train=sorted((source/c/'train/good').glob('*.png'));test=sorted((source/c/'test').glob('*/*.png'));assert len(train)>=28 and test
 cal=train[:20];pool=train[20:];cls={'seeds':{},'test':[str(p.relative_to(source)) for p in test]}
 for seed in seeds:
  # Each class/seed has a fixed deterministic permutation, K values are nested.
  rng=random.Random(int.from_bytes(hashlib.sha256(f'mvtec-course-v1:{c}:{seed}'.encode()).digest()[:8],'big'))
  refs=rng.sample(pool,8);cls['seeds'][str(seed)]={}
  for k in shots:
   cls['seeds'][str(seed)][str(k)]={'references':[str(p.relative_to(source)) for p in refs[:k]],'calibration':[str(p.relative_to(source)) for p in cal]}
 for p in set(train+test):hashes[str(p.relative_to(source))]=sha(p)
 for p in test:
  im=str(p.relative_to(source));good=p.parent.name=='good';mask=None if good else source/c/'ground_truth'/p.parent.name/(p.stem+'_mask.png')
  if mask is not None:assert mask.is_file(),mask
  gt[im]={'label':0 if good else 1,'mask':None if good else str(mask.relative_to(source)),'mask_sha256':None if good else sha(mask)}
 assert any(x['label']==0 for k,x in gt.items() if k.startswith(c+'/test/')) and any(x['label']==1 for k,x in gt.items() if k.startswith(c+'/test/'))
 classes_data[c]=cls
out.mkdir(parents=True)
manifest={'dataset':'MVTec AD','classes':classes_data,'seeds':seeds,'shots':shots,'calibration':'first 20 sorted train/good; disjoint from references','reference_sampling':'per class and seed random.Random seeded by first 8 bytes SHA256(mvtec-course-v1:class:seed); nested K','test':'official test, all classes and defects','note':'existing dataset may have been used for previous development; not a fresh holdout'}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(out/'image_hashes.json').write_text(json.dumps(hashes,sort_keys=True)+'\n');(out/'ground_truth.json').write_text(json.dumps(gt,sort_keys=True,indent=2)+'\n')
print(json.dumps({'status':'PASS','classes':len(classes),'train_and_test_images':len(hashes),'test_images':len(gt),'manifest_sha256':sha(out/'manifest.json'),'hashes_sha256':sha(out/'image_hashes.json'),'ground_truth_sha256':sha(out/'ground_truth.json')},indent=2))
