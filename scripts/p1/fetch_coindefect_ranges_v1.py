"""Manually frozen ranged acquisition; no extraction and no automatic retries."""
import argparse,concurrent.futures,hashlib,json,os,shutil,time,urllib.request
from pathlib import Path
from common import ROOT,save_json,sha256
planpath=ROOT/'research/outputs/coindefect_ranges_v1/protocol.json';plan=json.loads(planpath.read_text())
if sha256(__file__)!=plan['fetcher_sha256']:raise ValueError('FETCHER_HASH_MISMATCH')
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--probe',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
if a.probe.stat().st_size!=1048576 or sha256(a.probe)!=plan['probe_sha256']:raise ValueError('PROBE_MISMATCH')
out.mkdir(parents=True);chunks=out/'chunks';chunks.mkdir();shutil.copyfile(a.probe,chunks/'000000.bin')
start=time.monotonic();total=plan['expected_bytes'];step=plan['chunk_bytes'];count=(total+step-1)//step

def transfer(index):
 if time.monotonic()-start>=plan['wall_seconds_cap']:raise ValueError('WALL_CAP')
 lo=index*step;hi=min(total,lo+step)-1;path=chunks/f'{index:06d}.partial';digest=hashlib.sha256();size=0;beg=time.monotonic()
 req=urllib.request.Request(plan['file_url'],headers={'Range':f'bytes={lo}-{hi}','User-Agent':'research-provenance-check/1.0','Accept-Encoding':'identity'})
 with urllib.request.urlopen(req,timeout=60) as resp,path.open('xb') as f:
  if resp.status!=206 or resp.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{total}' or resp.headers.get('Content-Length')!=str(hi-lo+1):raise ValueError(f'BAD_RANGE_RESPONSE:{index}')
  while True:
   if time.monotonic()-beg>plan['per_chunk_seconds_cap'] or time.monotonic()-start>plan['wall_seconds_cap']:raise ValueError(f'TIME_CAP:{index}')
   b=resp.read(65536)
   if not b:break
   size+=len(b)
   if size>hi-lo+1:raise ValueError(f'OVERSIZE:{index}')
   f.write(b);digest.update(b)
  f.flush();os.fsync(f.fileno())
 if size!=hi-lo+1:raise ValueError(f'TRUNCATED:{index}:{size}')
 path.rename(chunks/f'{index:06d}.bin')
 return {'index':index,'first_byte':lo,'last_byte':hi,'bytes':size,'sha256':digest.hexdigest(),'seconds':time.monotonic()-beg}

records=[{'index':0,'first_byte':0,'last_byte':step-1,'bytes':step,'sha256':plan['probe_sha256'],'source':'prior pre-registered successful range probe'}];futures={};nextidx=1;error=None
try:
 with concurrent.futures.ThreadPoolExecutor(max_workers=plan['workers']) as pool:
  while nextidx<count or futures:
   while error is None and nextidx<count and len(futures)<plan['workers']:
    fut=pool.submit(transfer,nextidx);futures[fut]=nextidx;nextidx+=1
   if not futures:break
   done,_=concurrent.futures.wait(futures,return_when=concurrent.futures.FIRST_COMPLETED)
   for fut in done:
    idx=futures.pop(fut)
    try:records.append(fut.result())
    except Exception as e:
     if error is None:error=f'chunk {idx}: {type(e).__name__}: {e}'
   if len(records)%16==0:print('verified_ranges',len(records),'of',count,'elapsed',round(time.monotonic()-start,1),flush=True)
 if error:raise RuntimeError(error)
 if len(records)!=count:raise ValueError('CHUNK_COUNT')
 records.sort(key=lambda x:x['index']);md5=hashlib.md5();digest=hashlib.sha256();size=0;archive=out/'manufacturing.zip.partial'
 with archive.open('xb') as f:
  for r in records:
   path=chunks/f"{r['index']:06d}.bin"
   if sha256(path)!=r['sha256']:raise ValueError('CHUNK_CHANGED')
   with path.open('rb') as inp:
    while b:=inp.read(1048576):f.write(b);md5.update(b);digest.update(b);size+=len(b)
  f.flush();os.fsync(f.fileno())
 if size!=total or md5.hexdigest()!=plan['publisher_md5']:raise ValueError('PUBLISHER_INTEGRITY_MISMATCH')
 archive.rename(out/'manufacturing.zip')
 save_json(out/'receipt.json',{'status':'DOWNLOADED_VERIFIED','bytes':size,'publisher_md5':md5.hexdigest(),'local_sha256':digest.hexdigest(),'chunk_count':count,'chunks':records,'elapsed_seconds':time.monotonic()-start,'protocol_sha256':sha256(planpath),'scope':'development only; archive content bytes read but not listed, decoded, extracted, or evaluated; source group independence and history unverified'})
 print('DOWNLOAD_VERIFIED',size,md5.hexdigest(),digest.hexdigest(),flush=True)
except Exception as e:
 save_json(out/'failure.json',{'status':'FAILED_PRESERVED','error':f'{type(e).__name__}: {e}','chunks_completed':len(records),'total_chunks':count,'elapsed_seconds':time.monotonic()-start,'records':sorted(records,key=lambda x:x['index'])});raise
