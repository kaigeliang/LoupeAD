"""Bounded, checkpoint-preserving range continuation for development ZIP."""
import argparse,concurrent.futures,hashlib,json,os,shutil,time,urllib.request
from pathlib import Path
from common import ROOT,save_json,sha256
P=ROOT/'research/outputs/coindefect_resume_v1/protocol.json';plan=json.loads(P.read_text())
if sha256(__file__)!=plan['fetcher_sha256']:raise ValueError('FETCHER_HASH')
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--previous',type=Path,required=True);p.add_argument('--tail',type=Path,required=True);a=p.parse_args();out=a.output.resolve();prev=a.previous.resolve()
if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
if sha256(prev/'failure.json')!=plan['previous_failure_sha256'] or sha256(a.tail)!=plan['tail_sha256'] or a.tail.stat().st_size!=21904:raise ValueError('PRIOR_RECEIPT_OR_TAIL')
old=json.loads((prev/'failure.json').read_text());byidx={r['index']:r for r in old['records']};partial_pins={int(k):v for k,v in plan['partial_sha256'].items()}
for i,r in byidx.items():
 if sha256(prev/'chunks'/f'{i:06d}.bin')!=r['sha256'] or (prev/'chunks'/f'{i:06d}.bin').stat().st_size!=r['bytes']:raise ValueError('OLD_COMPLETE_MISMATCH')
for i,h in partial_pins.items():
 if sha256(prev/'chunks'/f'{i:06d}.partial')!=h:raise ValueError('OLD_PARTIAL_MISMATCH')
out.mkdir(parents=True);chunks=out/'chunks';chunks.mkdir();total=plan['expected_bytes'];step=plan['chunk_bytes'];count=(total+step-1)//step;start=time.monotonic()
for i in byidx:shutil.copyfile(prev/'chunks'/f'{i:06d}.bin',chunks/f'{i:06d}.bin')
for i in partial_pins:shutil.copyfile(prev/'chunks'/f'{i:06d}.partial',chunks/f'{i:06d}.partial')
with (chunks/'000002.partial').open('ab') as f:
 with a.tail.open('rb') as t:shutil.copyfileobj(t,f)
if (chunks/'000002.partial').stat().st_size!=step:raise ValueError('RECONSTRUCTED_LENGTH')
(chunks/'000002.partial').rename(chunks/'000002.bin')

def getchunk(index):
 begin=index*step;end=min(total,begin+step);partial=chunks/f'{index:06d}.partial';final=chunks/f'{index:06d}.bin';size=partial.stat().st_size if partial.exists() else 0;attempts=0;segments=0
 if size>end-begin:raise ValueError('PARTIAL_OVERSIZED')
 with partial.open('ab') as f:
  while size<end-begin:
   if time.monotonic()-start>plan['wall_seconds_cap']:raise ValueError('WALL_CAP')
   lo=begin+size;hi=min(end-1,lo+plan['segment_bytes']-1);segment_start=time.monotonic();req=urllib.request.Request(plan['file_url'],headers={'Range':f'bytes={lo}-{hi}','User-Agent':'research-provenance-check/1.0','Accept-Encoding':'identity'});got=0
   with urllib.request.urlopen(req,timeout=60) as resp:
    if resp.status!=206 or resp.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{total}' or resp.headers.get('Content-Length')!=str(hi-lo+1):raise ValueError('BAD_RANGE_RESPONSE')
    while True:
     if time.monotonic()-segment_start>plan['segment_seconds_cap'] or time.monotonic()-start>plan['wall_seconds_cap']:raise ValueError('TIME_CAP')
     b=resp.read(32768)
     if not b:break
     got+=len(b)
     if got>hi-lo+1:raise ValueError('RANGE_OVERSIZE')
     f.write(b);size+=len(b)
    f.flush();os.fsync(f.fileno())
   segments+=1
   if got!=hi-lo+1:
    attempts+=1
    if got==0 or attempts>plan['max_short_resumptions_per_chunk']:raise ValueError(f'TRUNCATED:{index}:{size}')
  f.flush();os.fsync(f.fileno())
 partial.rename(final);return {'index':index,'bytes':size,'sha256':sha256(final),'range_requests':segments,'short_resumptions':attempts}

records=[{'index':i,'bytes':(chunks/f'{i:06d}.bin').stat().st_size,'sha256':sha256(chunks/f'{i:06d}.bin'),'source':'preserved range attempt or verified tail response; publisher full-file check still pending'} for i in sorted(set(byidx)|{2})];todo=[i for i in range(count) if i not in set(byidx)|{2}];futures={};nextpos=0;error=None
try:
 with concurrent.futures.ThreadPoolExecutor(max_workers=plan['workers']) as pool:
  while nextpos<len(todo) or futures:
   while error is None and nextpos<len(todo) and len(futures)<plan['workers']:
    i=todo[nextpos];nextpos+=1;futures[pool.submit(getchunk,i)]=i
   if not futures:break
   done,_=concurrent.futures.wait(futures,return_when=concurrent.futures.FIRST_COMPLETED)
   for fut in done:
    idx=futures.pop(fut)
    try:
     records.append(fut.result())
     if len(records)%16==0:print('completed_chunks',len(records),'of',count,'elapsed_seconds',round(time.monotonic()-start,1),flush=True)
    except Exception as e:
     if error is None:error=f'chunk {idx}: {type(e).__name__}: {e}'
 if error:raise RuntimeError(error)
 if len(records)!=count:raise ValueError('CHUNK_COUNT')
 records.sort(key=lambda x:x['index']);m=hashlib.md5();h=hashlib.sha256();size=0;archive=out/'manufacturing.zip.partial'
 with archive.open('xb') as f:
  for r in records:
   path=chunks/f"{r['index']:06d}.bin"
   if sha256(path)!=r['sha256']:raise ValueError('CHUNK_CHANGED')
   with path.open('rb') as inp:
    while b:=inp.read(1048576):f.write(b);m.update(b);h.update(b);size+=len(b)
  f.flush();os.fsync(f.fileno())
 if size!=total or m.hexdigest()!=plan['publisher_md5']:raise ValueError('PUBLISHER_INTEGRITY_MISMATCH')
 archive.rename(out/'manufacturing.zip');save_json(out/'receipt.json',{'status':'DOWNLOADED_VERIFIED','bytes':size,'publisher_md5':m.hexdigest(),'local_sha256':h.hexdigest(),'chunk_count':count,'chunks':records,'elapsed_seconds':time.monotonic()-start,'protocol_sha256':sha256(P),'scope':'Development only; archive bytes read but no contents listed, decoded, extracted or evaluated; independence and historical exposure unverified.'});print('DOWNLOAD_VERIFIED',size,m.hexdigest(),h.hexdigest(),flush=True)
except Exception as e:
 save_json(out/'failure.json',{'status':'FAILED_PRESERVED','error':f'{type(e).__name__}: {e}','chunks_completed':len(records),'total_chunks':count,'elapsed_seconds':time.monotonic()-start,'records':sorted(records,key=lambda x:x['index'])});raise
