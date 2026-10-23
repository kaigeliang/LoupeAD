import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,csv,tarfile,time
from pathlib import Path
import numpy as np
R=Path('/mnt/data/kaigeliang/p3_native_crop6_v1_20261023');O=Path('/mnt/data/kaigeliang/p3_shift_cpu_preflight_20261023');O.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
m=read(R/'assets/manifest.json');gt={(r['image'],r['condition']):r['label'] for r in read(R/'evaluation/index.json')};rec=read(R/'score_receipt.json');src={};maps={};idx=[];hot=[];selected=[];assets=[]
yy,xx=np.mgrid[:448,:448];regions={'outer14':(xx<14)|(xx>=434)|(yy<14)|(yy>=434),'reflected_strip':(xx<12)|(yy>=440),'seam14':(abs(xx-192)<=14)|(abs(xx-256)<=14)|(abs(yy-192)<=14)|(abs(yy-256)<=14)}
for cls in ['capsules','chewinggum']:
 records={s:read(R/f'groups/{cls}_s{s}/scores.json') for s in [17,29,43]};par={s:read(R/f'groups/{cls}_s{s}/parameters.json') for s in [17,29,43]}
 normal=sorted({r['image'] for r in records[17] if r['group']=='test' and gt[(r['image'],r['condition'])]==0});look={s:{(r['image'],r['condition']):r for r in records[s]} for s in records}
 persistent=[];controls=[]
 for im in normal:
  new=[look[s][im,'clean']['scores']['HiFusion']<=par[s]['arms']['HiFusion']['threshold']<look[s][im,'shift_12_m8']['scores']['HiFusion'] for s in records]
  quiet=all(look[s][im,c]['scores']['HiFusion']<=par[s]['arms']['HiFusion']['threshold'] for s in records for c in ['clean','shift_12_m8'])
  if all(new):persistent.append(im)
  if quiet:controls.append(im)
 cases=persistent+controls[:2];selected+=cases
 for seed in records:
  d=R/f'groups/{cls}_s{seed}';receipt=read(d/'score_receipt.json')
  assert sha(d/'score_receipt.json')==rec['groups'][f'{cls}_s{seed}']['sha256']
  h=sha(d/'rawmaps.npy');assert h==receipt['artifacts']['rawmaps.npy'];src[str(d/'rawmaps.npy')]=h
  a=np.load(d/'rawmaps.npy',mmap_mode='r');p=par[seed]
  for im in normal:
   for co in ['clean','shift_12_m8']:
    row=look[seed][im,co];raw=a[row['index']];hf=(.5*raw[0]/p['scales']['W']['iqr']+.5*raw[1]/p['scales']['H']['iqr']).astype('float32')
    tp=p['arms']['HiFusion']['top'];mp=p['arms']['HiFusion']['max'];v=hf.ravel().astype(float);top=np.partition(v,len(v)-len(v)//100)[-len(v)//100:] if False else np.sort(v)[-(len(v)//100):]
    score=max((top.mean()-tp['median'])/tp['iqr'],(v.max()-mp['median'])/mp['iqr']);assert abs(score-row['scores']['HiFusion'])<1e-5
    for arm,z in zip(['W','H','L','HF'],[*raw,hf]):
     peak=np.unravel_index(np.argmax(z),z.shape);mass=z.sum()
     for reg,mask in regions.items():hot.append(dict(class_name=cls,seed=seed,image=im,condition=co,arm=arm,region=reg,area_fraction=mask.mean(),mass_fraction=float(z[mask].sum()/mass) if mass>0 else 0,peak_in_region=bool(mask[peak]),peak_x=int(peak[1]),peak_y=int(peak[0]),hf_positive=row['scores']['HiFusion']>p['arms']['HiFusion']['threshold'],persistent_new_fp=im in persistent))
    if seed==17 and im in cases:
     key=f'a{len(idx)}';maps[key]=np.array(raw);idx.append(dict(key=key,image=im,condition=co,role='persistent_new_fp' if im in persistent else 'normal_control',class_name=cls,score=row['scores']['HiFusion'],threshold=p['arms']['HiFusion']['threshold']))
 assets += [R/'assets/rgb'/im for im in sorted(set(m['classes'][cls]['normal_fit']+m['classes'][cls]['normal_threshold']+m['classes'][cls]['test']+sum(m['classes'][cls]['references'].values(),[])))]
 base=np.load(R/f'assets/clean_baseline/{cls}.npz');np.savez_compressed(O/f'{cls}_clean_keep.npz',keep=base['keep'])
np.savez_compressed(O/'selected_rawmaps.npz',**maps);(O/'selected_index.json').write_text(json.dumps(idx,indent=2));(O/'manifest.json').write_text(json.dumps(m,indent=2))
with (O/'hotspot_metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(hot[0]));w.writeheader();w.writerows(hot)
inv={str(p.relative_to(R/'assets')):sha(p) for p in assets};original_inv=read(R/'assets_inventory.json') if (R/'assets_inventory.json').exists() else None
if original_inv:
 for k,h in inv.items():assert original_inv[k]['sha256']==h
receipt=dict(status='CPU_EXPORT_VERIFIED',raw_sources=src,rgb_sha256=inv,selected_images=selected,map_records=len(idx),normal_test_images=110,all_seed_hotspot_rows=len(hot),GPU_used=False,shift_keep='NOT_PERSISTED: cannot retrieve exact shift PCA keep without new encoder features; clean keep only',export_sha256={p.name:sha(p) for p in O.iterdir() if p.is_file() and p.suffix in ['.npz','.csv','.json']})
(O/'export_receipt.json').write_text(json.dumps(receipt,indent=2))
with tarfile.open(O/'bundle.tar.gz','w:gz',compresslevel=1) as t:
 for p in assets:t.add(p,arcname=str(p.relative_to(R/'assets')),recursive=False)
 for p in O.iterdir():
  if p.suffix in ['.npz','.csv','.json']:t.add(p,arcname=p.name,recursive=False)
print(json.dumps({'bundle_bytes':(O/'bundle.tar.gz').stat().st_size,'sha256':sha(O/'bundle.tar.gz'),'rgb_count':len(assets),'maps':len(idx)}))
