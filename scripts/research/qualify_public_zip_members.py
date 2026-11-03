"""Bounded public ZIP64 range inspection for a protocol-selected class.

Derived from the frozen M2AD qualifier; preserves range/CRC/budget guards.

Usage: python qualify_public_zip_members.py PROTOCOL METADATA_ZIP CACHE OUTPUT
"""
import hashlib,io,json,struct,sys,urllib.request,zipfile,zlib
from pathlib import Path
pp,metadata,cache,out=map(Path,sys.argv[1:]);cache.mkdir(parents=True,exist_ok=True)
sha=lambda b:hashlib.sha256(b).hexdigest()
p=json.loads(pp.read_text());assert sha(metadata.read_bytes())==p['metadata_sha256']
meta=json.loads(zipfile.ZipFile(metadata).read('meta_unsupervised.json'))
receipt={'status':'RUNNING','protocol_sha256':sha(pp.read_bytes()),'script_sha256':sha(Path(__file__).read_bytes()),'download_bytes':0,'directories':{},'members':[]}
def fetch(url,start,end,total):
 size=end-start+1;assert receipt['download_bytes']+size<=p['budget']['download_bytes_max']
 with urllib.request.urlopen(urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'}),timeout=40) as r:
  assert r.status==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{total}',(r.status,r.headers.get('Content-Range'))
  b=r.read(size+1);assert len(b)==size
 receipt['download_bytes']+=len(b);return b
try:
 for archive,total in p['archives'].items():
  url=f'https://huggingface.co/datasets/ChengYuQi99/M2AD/resolve/{p["revision"]}/{archive}'
  tail=fetch(url,total-65536,total-1,total);i=tail.rfind(b'PK\x05\x06');assert i>=0
  e=struct.unpack_from('<4s4H2LH',tail,i);count,size,offset=e[4:7]
  if size==0xffffffff or offset==0xffffffff or count==65535:
   j=tail.rfind(b'PK\x06\x06');assert j>=0
   v=struct.unpack_from('<4sQ2H2L4Q',tail,j);count,size,offset=v[7:10]
  assert size<=p['budget']['directory_bytes_each_max'] and count<65535
  directory=fetch(url,offset,offset+size-1,total)
  (cache/(archive+'.directory')).write_bytes(directory)
  fake=directory+struct.pack('<4s4H2LH',b'PK\x05\x06',0,0,count,count,size,0,0)
  infos=zipfile.ZipFile(io.BytesIO(fake)).infolist();assert len(infos)==count
  cls=archive[:-4];normalized={}
  for info in infos:
   parts=info.filename.replace('\\','/').split('/')
   if cls in parts:
    name='/'.join(parts[parts.index(cls):]);assert name not in normalized
    normalized[name]=info
  expected={r['img_path'] for split in meta.values() for r in split[cls]}
  actual={n for n in normalized if n.endswith('.png') and n.split('/')[1] in ['Good','NG']}
  record={'entries':count,'directory_sha256':sha(directory),'directory_range':[offset,offset+size-1],
   'rgb_files':len(actual),'metadata_rgb_files':len(expected),'metadata_missing_in_archive':sorted(expected-actual),
   'archive_extra_rgb':sorted(actual-expected),'specimen_keys':sorted({'/'.join(n.split('/')[:3]) for n in actual})}
  receipt['directories'][archive]=record
  print(archive,'directory',count,'rgb',len(actual),'extra',len(actual-expected),'missing',len(expected-actual),flush=True)
  if cls!=p.get('content_class','Motor'):continue
  names=sorted({r[k] for r in p['selected_rows'] for k in ['img_path','mask_path'] if r[k]})
  assert len(names)<=p['budget']['image_members_max']
  for n in names:
   info=normalized[n];start=info.header_offset
   end=min(total-1,start+30+len(info.filename.encode())+4096+info.compress_size-1)
   data=fetch(url,start,end,total);head=struct.unpack_from('<4s5H3L2H',data)
   assert head[0]==b'PK\x03\x04' and not(head[2]&1)
   skip=30+head[-2]+head[-1];compressed=data[skip:skip+info.compress_size];assert len(compressed)==info.compress_size
   assert info.compress_type in [0,8]
   b=zlib.decompress(compressed,-15) if info.compress_type==8 else compressed
   assert len(b)==info.file_size and zlib.crc32(b)==info.CRC
   f=cache/n;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b)
   receipt['members'].append({'path':n,'bytes':len(b),'sha256':sha(b),'crc32':info.CRC,'range':[start,end]})
   if len(receipt['members'])%5==0:print('members',len(receipt['members']),flush=True)
 receipt['status']='RANGE_CRC_VERIFIED_PIXELS_PENDING'
except Exception as error:
 receipt['status']='FAILED';receipt['error']=repr(error);raise
finally:
 out.write_text(json.dumps(receipt,indent=2)+'\n')
