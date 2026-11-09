#!/usr/bin/env python3
"""Independent Motor archive structure and normal-only qualification audit.

Does not repeat full15GB SHA/CRC, decode masks, or decode test RGB. Independently
checks receipt/source identities, central directory, metadata, all300 retained
normal byte/RGB identities and all270 normal geometry screens.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import argparse,csv,hashlib,io,json,time,zipfile,zlib
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
PINNED='eeffdb29450b5ffc5cb9bbc85afa5010ee633eefb87c4515c0f20b74f93e3e0f'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def require(b,m):
 if not b:raise ValueError(m)
def independent_geometry(a,b):
 def signal(rgb):
  gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
  # Input already downsampled by the producer's explicit normal512 definition.
  dx=cv2.Sobel(gray,cv2.CV_32F,1,0);dy=cv2.Sobel(gray,cv2.CV_32F,0,1);v=cv2.magnitude(dx,dy);return (v-np.mean(v))/max(float(np.std(v)),1e-6)
 x,y=signal(a),signal(b);window=cv2.createHanningWindow((512,512),cv2.CV_32F);shift,response=cv2.phaseCorrelate(x,y,window);length=float(np.hypot(*shift));return np.array([*shift,length,response]),bool(length<=5 and response>=.1)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',required=True,type=Path);ap.add_argument('--protocol',required=True,type=Path);ap.add_argument('--roster',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--producer',type=Path);args=ap.parse_args();start=time.monotonic();require(not args.out.exists(),'Receipt exists');root=args.root;qualification=root/'qualification';a=read(qualification/'data_audit.json');p=read(args.protocol);roster=read(args.roster)
 require(sha(args.protocol)==a['protocol_sha256'],'Qualification protocol identity')
 if args.producer:require(sha(args.producer)==a['auditor_sha256'],'Producer source identity')
 require(a['archive_sha256']==p['archive_sha256']==PINNED,'Pinned archive identity');require((root/'Motor.zip').stat().st_size==p['archive_bytes']==14955220087,'Archive actual bytes');require(sha(root/'jsons.zip')==p['metadata_sha256']==a['metadata_sha256']==roster['metadata_sha256'],'Metadata hash')
 download=read(root/'download_receipt.json');require(download['status']=='OFFICIAL_LFS_SHA256_VERIFIED' and download['sha256']==PINNED and download['bytes']==14955220087,'Download receipt contract');require(sha(root/'download_protocol.json')==download['protocol_sha256'],'Download protocol hash');require(sha(root/'download_source.py')==download['downloader_sha256'],'Actual downloader source hash')
 for f,h in a['output_sha256'].items():require(sha(qualification/f)==h,'Qualification output hash '+f)
 require(a['gate_for_independent_physical_mechanism']=='NOT_PASSED' and a['physical_train_fit_cal_eval_independence']=='UNVERIFIED','Physical identity not upgraded')
 with zipfile.ZipFile(root/'jsons.zip') as z:metadata=json.loads(z.read('meta_unsupervised.json'))
 original={};stack=defaultdict(set);splits=defaultdict(set)
 for split in ('train','test'):
  for row in metadata[split]['Motor']:
   path=row['img_path'];require(path not in original,'Duplicate metadata path');original[path]=(split,row);group='/'.join(path.split('/')[:3]);stack[group].add((row['view'],row['illumination']));splits[group].add(split)
 require(len(original)==12000 and len(stack)==100 and all(len(s)==120 for s in stack.values()) and all(len(s)==1 for s in splits.values()),'Metadata group/stack counts')
 with zipfile.ZipFile(root/'Motor.zip') as z:
  infos=z.infolist();files={i.filename:i for i in infos if not i.is_dir()};rgb={name for name in files if len(name.split('/'))==4 and name.split('/')[1] in ('Good','NG') and name.endswith('.png')};require(rgb==set(original),'Archive RGB set vs metadata');central=[(i.filename,i.file_size,i.compress_size,i.CRC,i.header_offset) for i in infos];central_sha=hashlib.sha256(json.dumps(central,separators=(',',':')).encode()).hexdigest()
 hashes=read(qualification/'member_hashes.json');require(set(hashes)==set(files),'All file ledger coverage');require(a['crc_members_checked']==len(files)==13200,'CRC member count')
 for name,info in files.items():
  item=hashes[name];require(item['bytes']==info.file_size and item['crc32']==info.CRC and len(item['encoded_sha256'])==64,'Central/member ledger '+name)
 rows=list(csv.DictReader((qualification/'manifest.csv').open()));require(len(rows)==12000 and len({r['img_path'] for r in rows})==12000,'Manifest unique12000');normal=[];groups=defaultdict(dict);encoded_cross=defaultdict(set);decoded_cross=defaultdict(set);normal_pixels=0
 for row in rows:
  split,source=original[row['img_path']];require(row['official_split']==split and row['logical_group']=='/'.join(row['img_path'].split('/')[:3]),'Manifest source/split');require(row['encoded_sha256']==hashes[row['img_path']]['encoded_sha256'],'Manifest encoded hash');encoded_cross[row['encoded_sha256']].add(row['logical_group'])
  for key in ('view','illumination','mask_path','seg_path'):require(row[key]==source[key],'Manifest source field '+key)
  if split=='train' and row['view']=='000':
   require(source['object_anomaly']==source['image_anomaly']==0,'Normal eligibility');path=root/'normal_view000'/row['img_path'];raw=path.read_bytes();require(len(raw)==files[row['img_path']].file_size and zlib.crc32(raw)&0xffffffff==files[row['img_path']].CRC,'Normal cache ZIP CRC');require(hashlib.sha256(raw).hexdigest()==row['encoded_sha256'],'Normal encoded SHA')
   with Image.open(io.BytesIO(raw)) as im:rgb=np.asarray(im.convert('RGB'))
   require(rgb.shape==(1024,1024,3),'Normal native shape');digest=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest();require(digest==row['decoded_rgb_sha256'],'Normal decoded RGB hash');decoded_cross[digest].add(row['logical_group']);groups[row['logical_group']][row['illumination']]=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_AREA);normal.append(row['img_path']);normal_pixels+=rgb.shape[0]*rgb.shape[1]
 require(len(normal)==300 and len(groups)==30 and all(len(v)==10 for v in groups.values()),'300 normal frames/30 groups')
 require(a['normal_fixedview_images_decoded']==300 and a['normal_geometry_pairs']==270 and a['logical_groups']==100 and a['rgb_images']==12000,'Summary counts')
 geometry=read(qualification/'geometry.json');stored={(r['logical_group'],r['other_light']):r for r in geometry};require(len(geometry)==len(stored)==270,'Unique geometry records');maximum=0.;passing=0;selected=set(sum((roster['roles'][k] for k in ('reference','fit','cal')),[]));selected_results=[];require(len(selected)==22,'22 selected normal groups')
 for group,lights in sorted(groups.items()):
  for l in sorted(lights):
   if l=='01':continue
   numeric,result=independent_geometry(lights['01'],lights[l]);r=stored[group,l];require(r['anchor_light']=='01' and r['view']=='000','Geometry anchor');expected=np.array([*r['shift_xy_at_longedge512'],r['shift_norm'],r['response']]);err=float(np.max(abs(numeric-expected)));maximum=max(maximum,err);require(err<1e-6 and result==r['screen_pass'],'Independent geometry');passing+=result
   if group in selected:selected_results.append((group,l,result))
 require(passing==a['geometry_screen_pass'],'Summary passing count');require(len(selected_results)==198,'198 selected pairs');selected_pass=all(v for _,_,v in selected_results)
 duplicate=read(qualification/'duplicates.json');expected_encoded=[{'sha256':k,'logical_groups':sorted(v)} for k,v in encoded_cross.items() if len(v)>1];expected_rgb=[{'sha256':k,'logical_groups':sorted(v)} for k,v in decoded_cross.items() if len(v)>1];require(expected_encoded==duplicate['encoded_cross_group'] and expected_rgb==duplicate['decoded_train_fixedview_cross_group'],'Duplicate reports')
 receipt={'schema_version':1,'status':'INDEPENDENT_ARCHIVE_NORMAL_QUALIFICATION_AUDIT_PASS','checker_sha256':sha(__file__),'qualification_receipt_sha256':sha(qualification/'data_audit.json'),'download_receipt_sha256':sha(root/'download_receipt.json'),'protocol_sha256':sha(args.protocol),'roster_sha256':sha(args.roster),'central_directory_identity_sha256':central_sha,'zip_entries':len(infos),'zip_files':len(files),'archive_metadata_rgb_paths':len(original),'normal_images_independently_decoded':len(normal),'normal_pixels_read':normal_pixels,'normal_geometry_pairs_recomputed':len(geometry),'geometry_screen_pass':passing,'selected_geometry_pairs':len(selected_results),'selected_geometry_all_pass':selected_pass,'selected_geometry_failed_pairs':[{'group':g,'light':l} for g,l,v in selected_results if not v],'geometry_max_abs_error':maximum,'data_audit_errors':a['errors'],'logical_pilot_technical_gate':'PASS' if not a['errors'] and selected_pass else 'STOP_NO_REPLACEMENT','physical_independence':'UNVERIFIED_NOT_PASSED','test_rgb_pixels_decoded':0,'mask_pixels_decoded':0,'model_forwards':0,'seconds':time.monotonic()-start,'limitations':['Did not independently reread full15GB archive SHA or decompress all members for CRC; those are producer/download verified, and identities/counts are checked here','Independently recomputed normal300 cache SHA, stored central CRC and RGB hashes; no test RGB or masks decoded','Geometry uses same standard cv2 primitives, independent orchestration and formulas; screening is not registration/physical identity proof']}
 with args.out.open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
 print(json.dumps({'status':receipt['status'],'out':str(args.out),'logical_pilot_technical_gate':receipt['logical_pilot_technical_gate'],'normal_geometry_pairs':len(geometry),'selected_geometry_all_pass':selected_pass,'checker_sha256':receipt['checker_sha256'],'receipt_sha256':sha(args.out)}))
if __name__=='__main__':main()
