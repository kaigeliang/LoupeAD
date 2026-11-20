"""Create frozen target-only normal reference views for FoundAD and GATE-AD."""
import csv,hashlib,json,os
from pathlib import Path
home=Path.home();root=home/'projects/related_baselines_setup_20261117';base=root/'strong_baselines_20261118';mf=root/'course_runtime/course_manifest.json';origin=home/'runs/visa12_shot_comparison_20261116';full=origin/'inputs/full_manifest.json';rgb=origin/'source/assets/rgb';out=base/'normal_reference_views';expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
assert sha(mf)==expected and sha(full)=='044eccf099784b82fe9cdf29f4a8ca13dd59896eddffbdf0c81f9bfa58e2228c';assert not out.exists();m=json.loads(mf.read_text());hashes={r['image']:r['image_audit']['sha256'] for r in json.loads(full.read_text())['samples']};verified=set();out.mkdir();records=[]
for k in [4,1,2,8]:
 for seed in m['seeds']:
  dest=out/f'visa_k{k}_s{seed}';dest.mkdir();csvfile=dest/'gate_train_and_unlabelled_queries.csv';count=0
  with csvfile.open('w',newline='') as f:
   wr=csv.DictWriter(f,fieldnames=['object','split','label','image','mask']);wr.writeheader()
   for cls,v in m['classes'].items():
    cell=v['seeds'][str(seed)][str(k)];refs=cell['references'];cal=cell['calibration'];test=v['test'];assert len(refs)==k and len(cal)==20 and not set(refs)&set(cal+test)
    train=dest/'train'/cls;train.mkdir(parents=True)
    for i,im in enumerate(refs):
     if im not in verified:assert sha(rgb/im)==hashes[im];verified.add(im)
     (train/f'{i:02}.jpg').symlink_to(rgb/im);wr.writerow({'object':cls,'split':'train','label':'normal','image':str(rgb/im),'mask':''});count+=1
    # These are intentionally dummy labels solely for producing raw scores; no metrics on this CSV.
    for im in cal+test:wr.writerow({'object':cls,'split':'test','label':'normal','image':str(rgb/im),'mask':''})
  assert count==12*k;meta={'seed':seed,'k':k,'n_classes':12,'n_target_normals_joint':count,'manifest_sha256':expected,'gate_csv_sha256':sha(csvfile),'references':{c:m['classes'][c]['seeds'][str(seed)][str(k)]['references'] for c in m['classes']},'gate_test_labels':'DUMMY_ALL_NORMAL: raw scoring only; use separate official GT after prediction seal'};(dest/'identity.json').write_text(json.dumps(meta,indent=2)+'\n');records.append({'seed':seed,'k':k,'target_normals':count,'identity_sha256':sha(dest/'identity.json')})
(out/'complete.json').write_text(json.dumps({'status':'NORMAL_REFERENCE_VIEWS_COMPLETE','manifest_sha256':expected,'views':records},indent=2)+'\n');print('COMPLETE',len(records),flush=True)
