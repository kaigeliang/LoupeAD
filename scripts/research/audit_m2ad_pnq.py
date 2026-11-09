#!/usr/bin/env python3
"""Full official archive qualification; normal train fixed-view pixels only.

ZIP member CRC/encoded SHA are verified for every file, including mask bytes;
mask pixel arrays and test image pixel arrays are never decoded.
"""
import argparse,csv,hashlib,io,json,time,zipfile
from collections import Counter,defaultdict
from pathlib import Path,PurePosixPath
import numpy as np
from PIL import Image
import cv2

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def geometry(a,b):
 def gradients(x):
  gray=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype(np.float32);scale=512/max(gray.shape)
  gray=cv2.resize(gray,(round(gray.shape[1]*scale),round(gray.shape[0]*scale)),interpolation=cv2.INTER_AREA)
  gx=cv2.Sobel(gray,cv2.CV_32F,1,0);gy=cv2.Sobel(gray,cv2.CV_32F,0,1);g=cv2.magnitude(gx,gy)
  return (g-g.mean())/max(float(g.std()),1e-6)
 x,y=gradients(a),gradients(b);assert x.shape==y.shape
 window=cv2.createHanningWindow((x.shape[1],x.shape[0]),cv2.CV_32F)
 shift,response=cv2.phaseCorrelate(x,y,window)
 return {'shift_xy_at_longedge512':[float(v) for v in shift],'shift_norm':float(np.linalg.norm(shift)),'response':float(response),'screen_pass':bool(np.linalg.norm(shift)<=5 and response>=.1)}
def audit(protocol,archive,metadata,out):
 p=json.loads(Path(protocol).read_text());out=Path(out)
 if out.exists():raise FileExistsError(out)
 assert Path(archive).stat().st_size==p['archive_bytes'] and sha(archive)==p['archive_sha256']
 assert sha(metadata)==p['metadata_sha256']
 with zipfile.ZipFile(metadata) as z:meta=json.loads(z.read('meta_unsupervised.json'))
 cls=p['category'];rows=[];lookup={};stack=defaultdict(set)
 group_splits=defaultdict(set);split_stacks=defaultdict(set)
 for split in ('train','test'):
  for r in meta[split][cls]:
   key=(r['cls_name'],'NG' if r['object_anomaly'] else 'Good',r['object_name']);path=r['img_path']
   assert path not in lookup and r['view'] in [f'{x:03d}' for x in range(0,360,30)] and r['illumination'] in p['lights']
   assert path==f'{key[0]}/{key[1]}/{key[2]}/A{r["view"]}_I{r["illumination"]}.png'
   assert split!='train' or r['object_anomaly']==r['image_anomaly']==0
   item={**r,'official_split':split,'logical_group':'/'.join(key),'physical_id_status':'UNVERIFIED','pixel_role':'metadata_only'}
   lookup[path]=item;rows.append(item);stack[key].add((r['view'],r['illumination']));group_splits[key].add(split);split_stacks[(split,key)].add((r['view'],r['illumination']))
   assert not r['image_anomaly'] or r['mask_path'],('Anomaly missing mask path',path)
 assert all(len(v)==120 for v in stack.values())
 assert all(len(v)==1 for v in group_splits.values()),'Logical group crosses official splits'
 assert all(len(v)==120 for v in split_stacks.values()),'Incomplete per-split logical stack'
 train_ids=sorted({r['object_name'] for r in rows if r['official_split']=='train'})
 logical_roles={v:('reference_candidate' if i<4 else 'fit_candidate' if i<17 else 'cal_candidate') for i,v in enumerate(train_ids)}
 old_exposed={'Motor/Good/'+x for x in ('000','003','004','009','010')}|{'Motor/NG/bending_1_036'}
 out.mkdir(parents=True);started=time.monotonic();members={};normal_stacks=defaultdict(dict);errors=[];textfiles={};crc_count=0;duplicate_bytes=defaultdict(list);duplicate_rgb=defaultdict(list)
 with zipfile.ZipFile(archive) as z:
  normalized={}
  for info in z.infolist():
   name=info.filename.replace('\\','/');parts=PurePosixPath(name).parts
   if '..' in parts or name.startswith('/') or info.flag_bits&1:raise ValueError('Unsafe/encrypted ZIP member')
   if cls in parts:
    normal='/'.join(parts[parts.index(cls):])
    assert normal not in normalized or info.is_dir();normalized[normal]=info
  rgbpaths={n for n in normalized if len(n.split('/'))==4 and n.split('/')[1] in ('Good','NG') and n.endswith('.png')}
  assert rgbpaths==set(lookup),('archive/metadata mismatch',sorted(rgbpaths-set(lookup)),sorted(set(lookup)-rgbpaths))
  for info in z.infolist():
   if info.is_dir():continue
   h=hashlib.sha256()
   with z.open(info) as f:
    for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
   crc_count+=1;members[info.filename]={'bytes':info.file_size,'encoded_sha256':h.hexdigest(),'crc32':info.CRC}
   if info.filename.lower().endswith('.png'):
    with z.open(info) as f:
     with Image.open(f) as header:members[info.filename]['image_header']={'width':header.width,'height':header.height,'mode':header.mode,'format':header.format}
   if info.filename.lower().endswith(('.md','.txt','.csv','.json','.license')) and info.file_size<1000000:
    textfiles[info.filename]=z.read(info).decode('utf-8',errors='replace')
   if crc_count%1000==0:print(json.dumps({'crc_members':crc_count,'seconds':time.monotonic()-started}),flush=True)
  for r in rows:
   info=normalized[r['img_path']];r['encoded_sha256']=members[info.filename]['encoded_sha256'];r['zip_member']=info.filename
   duplicate_bytes[r['encoded_sha256']].append(r['logical_group'])
   for f in ('mask_path','seg_path'):
    if r[f] and r[f] not in normalized:errors.append('missing '+f+':'+r[f])
    elif r[f]:
     a=members[normalized[r[f]].filename]['image_header'];b=members[info.filename]['image_header']
     if (a['width'],a['height'])!=(b['width'],b['height']):errors.append('mask/seg header geometry mismatch: '+r[f])
   r['historical_exposure']='PREVIOUS_DEVELOPMENT' if r['logical_group'] in old_exposed else 'NOT_FOUND_IN_CHECKED_HISTORY_NOT_PHYSICAL_CONFIRMATION'
   r['logical_role_candidate']=logical_roles[r['object_name']] if r['official_split']=='train' else 'official_evaluation_candidate'
   if r['official_split']=='train' and r['view']==p['view']:
    assert not r['object_anomaly'] and not r['image_anomaly']
    with Image.open(io.BytesIO(z.read(info))) as im:a=np.asarray(im.convert('RGB'))
    r['shape']=list(a.shape);r['decoded_rgb_sha256']=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest();r['pixel_role']='NORMAL_GEOMETRY_QUALIFICATION_DEVELOPMENT'
    duplicate_rgb[r['decoded_rgb_sha256']].append(r['logical_group'])
    scale=512/max(a.shape[:2]);normal_stacks[r['logical_group']][r['illumination']]=cv2.resize(a,(round(a.shape[1]*scale),round(a.shape[0]*scale)),interpolation=cv2.INTER_AREA)
    # Retain only normal fixed-view subset outside Git for later reproducible checks.
    dest=out.parent/'normal_view000'/r['img_path'];dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():dest.write_bytes(z.read(info))
    assert sha(dest)==r['encoded_sha256'],('Normal subset byte mismatch',str(dest))
 geometries=[]
 for group,lights in sorted(normal_stacks.items()):
  assert set(lights)==set(p['lights']);base=lights['01']
  for light in p['lights'][1:]:
   result=geometry(base,lights[light]);geometries.append({'logical_group':group,'view':p['view'],'anchor_light':'01','other_light':light,**result})
 exact_cross=lambda d:[{'sha256':k,'logical_groups':sorted(set(v))} for k,v in d.items() if len(set(v))>1]
 duplicates={'encoded_cross_group':exact_cross(duplicate_bytes),'decoded_train_fixedview_cross_group':exact_cross(duplicate_rgb)}
 if duplicates['encoded_cross_group'] or duplicates['decoded_train_fixedview_cross_group']:errors.append('Exact cross-logical-group duplicates found')
 # Geometry is a nuisance-sensitive screening statistic, not proof of physical ID.
 fields=['img_path','official_split','logical_group','physical_id_status','view','illumination','object_anomaly','image_anomaly','mask_path','seg_path','encoded_sha256','decoded_rgb_sha256','pixel_role','logical_role_candidate','historical_exposure']
 with (out/'manifest.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
 save(out/'member_hashes.json',members);save(out/'geometry.json',geometries);save(out/'duplicates.json',duplicates);save(out/'archive_text_files.json',textfiles)
 report={'status':'FILES_VERIFIED_PHYSICAL_IDENTITY_PENDING' if not errors else 'FILES_VERIFIED_INTEGRITY_ISSUES','archive_sha256':p['archive_sha256'],'metadata_sha256':p['metadata_sha256'],'revision':p['revision'],'category':cls,'crc_members_checked':crc_count,'rgb_images':len(rows),'logical_groups':len(stack),'train_normal_logical_groups':len(train_ids),'configuration_counts':dict(Counter(len(v) for v in stack.values())),'normal_fixedview_images_decoded':sum(len(v) for v in normal_stacks.values()),'normal_geometry_pairs':len(geometries),'geometry_screen_pass':sum(r['screen_pass'] for r in geometries),'geometry_screen_rule':'longedge512 Sobel magnitude phase correlation: shift<=5 pixels and response>=0.1; screening only, not registration truth','errors':errors,'physical_train_fit_cal_eval_independence':'UNVERIFIED','official_within_directory_condition_mapping':'CODE_AND_METADATA_SUPPORTED','mask_pixels_decoded':0,'test_image_pixels_decoded':0,'model_forwards':0,'gate_for_independent_physical_mechanism':'NOT_PASSED','logical_role_candidates_only':logical_roles,'normal_geometry_read_is_development_exposure':True,'seconds':time.monotonic()-started,'auditor_sha256':sha(__file__),'protocol_sha256':sha(protocol),'output_sha256':{f.name:sha(f) for f in out.iterdir() if f.is_file()}}
 save(out/'data_audit.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--protocol',required=True);ap.add_argument('--archive',required=True);ap.add_argument('--metadata',required=True);ap.add_argument('--out',required=True);a=ap.parse_args();audit(a.protocol,a.archive,a.metadata,a.out)
