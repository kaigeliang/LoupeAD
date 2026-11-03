"""Bounded retrieval and content qualification for the frozen I-BADAS probe."""
import concurrent.futures,hashlib,json,time,urllib.request
from pathlib import Path
from PIL import Image
root=Path('cache/ibadas_qualification/4ad35331f61152df1c5676bf91d8fe583cc3db61');out=Path('research/outputs/ibadas_reference_probe_v1');m=json.loads((out/'manifest.json').read_text());p=json.loads((out/'protocol.json').read_text());start=time.monotonic()
assert hashlib.sha256((out/'manifest.json').read_bytes()).hexdigest()==p['manifest_sha256']
maskpaths=sorted({q[k] for q in m['queries'] for k in ['residual_mask','nuisance_mask'] if q[k]});folders=sorted({str(Path(k).parent) for k in maskpaths})
def fetchmeta(folder):
 with urllib.request.urlopen(f'https://huggingface.co/api/datasets/moiaraya/i-badas/tree/{m["revision"]}/{folder}?recursive=false&limit=1000',timeout=45) as f:
  assert 'rel="next"' not in f.headers.get('Link','');return json.load(f)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:allmeta=[a for entries in pool.map(fetchmeta,folders) for a in entries]
by_path={a['path']:a for a in allmeta};sources=m['rgb_files']+[dict(path=k,bytes=by_path[k]['size'],sha256=by_path[k]['lfs']['oid'],role='mask') for k in maskpaths]
assert sum(a['bytes'] for a in sources)<p['budget']['input_download_bytes']
def get(a):
 assert time.monotonic()-start<1200
 dest=root/a['path'];dest.parent.mkdir(parents=True,exist_ok=True)
 if not dest.exists():
  for attempt in range(3):
   try:
    with urllib.request.urlopen(f'https://huggingface.co/datasets/moiaraya/i-badas/resolve/{m["revision"]}/'+a['path'],timeout=60) as f:data=f.read(a['bytes']+1)
    assert len(data)==a['bytes'] and hashlib.sha256(data).hexdigest()==a['sha256'];dest.write_bytes(data);break
   except Exception:
    if attempt==2:raise
 data=dest.read_bytes();assert len(data)==a['bytes'] and hashlib.sha256(data).hexdigest()==a['sha256']
 im=Image.open(dest).convert('RGB' if a['role']!='mask' else 'L');return dict(**a,size=list(im.size),decoded_sha256=hashlib.sha256(im.tobytes()).hexdigest())
records=[]
try:
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  for i,a in enumerate(pool.map(get,sources)):
   records.append(a)
   if (i+1)%40==0:print('qualified',i+1,'/',len(sources),flush=True)
 assert len(records)==len(sources)
 rgbhash={}
 for a in records:
  if a['role']=='mask':continue
  assert a['decoded_sha256'] not in rgbhash,('decoded duplicate',a['path'],rgbhash.get(a['decoded_sha256']));rgbhash[a['decoded_sha256']]=a['path']
 indexed={a['path']:a for a in records}
 for q in m['queries']:
  for key in ['residual_mask','nuisance_mask']:
   if q[key]:assert indexed[q[key]]['size']==indexed[q['image']]['size'],('GT geometry',q)
 result=dict(status='QUALIFIED',records=records,seconds=time.monotonic()-start,manifest_sha256=p['manifest_sha256'],unique_rgb=len(rgbhash),mask_files=len(maskpaths),total_bytes=sum(a['bytes'] for a in sources))
 with (out/'input_qualification.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print({k:v for k,v in result.items() if k!='records'},flush=True)
except Exception as e:
 with (out/'input_failure.json').open('x') as f:json.dump(dict(error=repr(e),qualified=len(records),seconds=time.monotonic()-start),f,indent=2)
 raise
