"""Fixed conservative image-similarity flags; not physical-item certification."""
import argparse,collections,datetime,hashlib,json,re
from pathlib import Path
from common import ROOT,save_json,sha256
P=ROOT/'research/outputs/coindefect_nearduplicate_screen_v1_1/protocol.json'

def camera_time(path):
 m=re.search(r'(CAM[0-9]+)-(\d{8})[ _](\d{9})(?:\D|$)',Path(path).name,re.IGNORECASE)
 if not m:return None
 try:
  v=datetime.datetime.strptime(m.group(2)+m.group(3)[:6],'%Y%m%d%H%M%S');return (m.group(1).upper(),(v-datetime.datetime(1970,1,1)).total_seconds()+int(m.group(3)[6:])/1000)
 except ValueError:return None

def fingerprint(image):
 import numpy as np
 from PIL import Image
 grey=image.convert('L');tiny=np.asarray(grey.resize((9,8),Image.Resampling.LANCZOS),dtype=np.uint8);bits=(tiny[:,1:]>tiny[:,:-1]).ravel();h=sum(int(v)<<i for i,v in enumerate(bits));small=np.asarray(grey.resize((64,64),Image.Resampling.LANCZOS),dtype=np.uint8);return h,small

def relation(a,b):
 if a==b:return None
 def domain(x):return 'query' if x.startswith('query_') else 'train'
 if domain(a)!=domain(b):return 'train_vs_query'
 if domain(a)=='query':return 'query_good_vs_bad'
 return 'train_role_vs_train_role'

def main():
 p=argparse.ArgumentParser();p.add_argument('--materialized',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();plan=json.loads(P.read_text());base=a.materialized.resolve();manifest=json.loads((base/'manifest.json').read_text());audit=json.loads(a.audit.read_text());out=a.output.resolve()
 if sha256(__file__)!=plan['screen_sha256']:raise ValueError('SCREEN_HASH')
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 if manifest['status']!='MATERIALIZED_NO_EXACT_DUPLICATES' or audit['status']!='PASS_INDEPENDENT_PAYLOAD_ROLE_AUDIT' or audit['checked_images']!=540 or audit['manifest_sha256']!=sha256(base/'manifest.json') or audit['archive_sha256']!=manifest['archive_sha256']:raise ValueError('AUDIT_REQUIRED')
 records=manifest['records']
 if len(records)!=540 or len({r['archive_path'] for r in records})!=540:raise ValueError('RECORD_COUNT')
 from PIL import Image
 import numpy as np
 images=[]
 for r in records:
  loc=(base/r['materialized_path']).resolve()
  if base/'images' not in loc.parents or sha256(loc)!=r['sha256']:raise ValueError('FILE_HASH')
  with Image.open(loc) as image:
   image.load()
   if list(image.size)!=[512,512]:raise ValueError('IMAGE_SIZE')
   h,small=fingerprint(image)
  images.append((r,h,small,camera_time(r['archive_path'])))
 flagged=[];counts=collections.Counter();eligible=collections.Counter();near_time=collections.Counter();parseable=sum(x[3] is not None for x in images)
 for i in range(len(images)):
  a1,ha,ia,ta=images[i]
  for j in range(i+1,len(images)):
   b1,hb,ib,tb=images[j];rel=relation(a1['role'],b1['role'])
   if rel is None:continue
   eligible[rel]+=1
   if ta and tb and ta[0]==tb[0] and abs(ta[1]-tb[1])<=1:near_time[rel]+=1
   hd=(ha^hb).bit_count()
   if hd>plan['max_dhash_hamming']:continue
   total=int(np.abs(ia.astype(np.int16)-ib.astype(np.int16)).sum())
   if total>plan['max_grayscale_abs_sum']:continue
   counts[rel]+=1;flagged.append({'a':a1['archive_path'],'a_role':a1['role'],'b':b1['archive_path'],'b_role':b1['role'],'relation':rel,'dhash_hamming':hd,'grayscale_mae':total/4096,'same_camera_seconds_apart':abs(ta[1]-tb[1]) if ta and tb and ta[0]==tb[0] else None})
 out.mkdir(parents=True);save_json(out/'screen.json',{'status':'REVIEW_REQUIRED_FLAGS_PRESENT' if flagged else 'NO_FLAGS_NOT_INDEPENDENCE_CERTIFICATION','manifest_sha256':sha256(base/'manifest.json'),'audit_sha256':sha256(a.audit),'protocol_sha256':sha256(P),'images':len(images),'eligible_pairs':dict(eligible),'flag_counts':dict(counts),'timestamp_parseable_images':parseable,'same_camera_within_one_second_pairs':dict(near_time),'flagged_pairs':flagged,'limitations':'Fixed global dHash and aligned grayscale thresholds are heuristic; visually similar distinct objects may flag and near-duplicates with rotation/illumination changes may be missed. Timestamp proximity does not prove identical physical objects. No outcome labels or model scores used, no confirmation eligibility certified.'})
 print('NEARDUP_SCREEN',len(images),'images',len(flagged),'flags',parseable,'timestamp parseable')
if __name__=='__main__':main()
