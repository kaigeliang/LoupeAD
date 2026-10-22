import collections,hashlib,json,os,time,zipfile
from pathlib import Path
import numpy as np
ROOT=Path('/data/disk1/home/kgliang033/projects/aiaa3201');RUN=ROOT/'runs/course_p1p2_v1'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  while b:=f.read(4*1024*1024):h.update(b)
 return h.hexdigest()
def key(x):return hashlib.sha256(x.encode()).hexdigest()[:20]
m=json.loads((ROOT/'research/outputs/course_p1p2/manifest.json').read_text());p=json.loads((ROOT/'research/course/protocol.json').read_text())
query=[s for s in m['samples'] if s['role'] in ('calibration','test')]
refs={c:sorted({r for sd in sp['references'].values() for r in sd['8']}) for c,sp in m['classes'].items()}
expected={(s['image'],0) for s in query}|{(r,a) for rr in refs.values() for r in rr for a in p['ad']['angles']}
result=dict(status='READ_ONLY_CACHE_INVENTORY',host=os.uname().nodename,root=str(ROOT),CUDA_VISIBLE_DEVICES=os.getenv('CUDA_VISIBLE_DEVICES'),query_count=len(query),query_role_counts=dict(collections.Counter(s['role'] for s in query)),reference_union_counts={c:len(rr) for c,rr in refs.items()},expected_entries_per_track=len(expected),tracks={},sources={})
for rel in ['research/outputs/course_p1p2/manifest.json','research/course/protocol.json','scripts/course/run_baselines.py','research/course/models.py','third_party/AnomalyDINO/src/backbones.py','third_party/AnomalyDINO/src/utils.py','scripts/p1/run_diagnostic.py','research/course/source_snapshots.json']:
 result['sources'][rel]=sha(ROOT/rel)
for track in ['common448','native_ad448']:
 d=RUN/'features'/track;files=sorted(d.glob('*.npz')); entries=[];seen=set();errors=[];shapes=collections.Counter();metakeys=collections.Counter();start=time.monotonic();totalbytes=0
 for path in files:
  mp=path.with_suffix('.json')
  if not mp.exists():errors.append('missing metadata '+path.name);continue
  meta=json.loads(mp.read_text());identity=(meta['image'],meta['angle']);seen.add(identity);metakeys[','.join(sorted(meta))]+=1
  if path.stem!=key(meta['image']+'|'+str(meta['angle'])):errors.append('key mismatch '+path.name)
  with np.load(path,allow_pickle=False) as z:
   features=z['features'];grid=z['grid'];finite=bool(np.isfinite(features).all()); shape=list(features.shape);dtype=str(features.dtype);g=grid.tolist()
   if features.shape!=(int(np.prod(grid)),384):errors.append('shape/grid mismatch '+path.name)
   if not finite:errors.append('nonfinite '+path.name)
   norm=np.linalg.norm(features,axis=1)
   if not np.all(norm>0):errors.append('zero norm '+path.name)
  shapes[str((tuple(shape),tuple(g),dtype))]+=1;size=path.stat().st_size;totalbytes+=size
  entries.append(dict(path=str(path.relative_to(ROOT)),image=identity[0],angle=identity[1],shape=shape,grid=g,dtype=dtype,finite=finite,bytes=size,sha256=sha(path),metadata_sha256=sha(mp),norm_min=float(norm.min()),norm_max=float(norm.max())))
 result['tracks'][track]=dict(files=len(files),metadata_files=len(list(d.glob('*.json'))),bytes=totalbytes,shape_counts=dict(shapes),metadata_key_counts=dict(metakeys),missing=sorted(expected-seen),unexpected=sorted(seen-expected),errors=errors,elapsed_seconds=time.monotonic()-start,entries=entries)
result['bank_metadata']={track:{c:dict(sha256=sha(RUN/'banks'/track/(c+'.json')),reference_count=len(json.loads((RUN/'banks'/track/(c+'.json')).read_text()))) for c in m['classes']} for track in result['tracks']}
print(json.dumps(result,ensure_ascii=False,allow_nan=False))
