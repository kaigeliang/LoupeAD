#!/usr/bin/env python3
"""Download a pinned official M2AD archive with bounded concurrent HTTP ranges.

Raw data stays outside Git. Resume validates completed pieces; final archive
must match the pinned HF LFS SHA256 before pieces may be removed.
"""
import argparse,concurrent.futures,hashlib,json,os,time,urllib.request,subprocess,shlex
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def download(protocol,out,via_ssh=None):
 p=json.loads(Path(protocol).read_text());out=Path(out);out.mkdir(parents=True,exist_ok=True)
 target=out/p['archive'];pieces=out/(p['archive']+'.parts');pieces.mkdir(exist_ok=True)
 if target.exists():
  assert target.stat().st_size==p['archive_bytes'] and sha(target)==p['archive_sha256'];return
 block=p['range_bytes'];started=time.monotonic()
 def fetch(i):
  start=i*block;end=min(p['archive_bytes']-1,start+block-1);expected=end-start+1
  path=pieces/f'{i:04d}.bin';note=pieces/f'{i:04d}.json'
  if path.exists() and note.exists():
   d=json.loads(note.read_text())
   if path.stat().st_size==expected and sha(path)==d['sha256']:return expected
  partial=path.with_suffix('.partial')
  for attempt in range(3):
   try:
    url=p['archive_url']+f'?download=true&pnq_range={i}&attempt={attempt}'
    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','User-Agent':'PNQ-public-data-qualification/1'})
    h=hashlib.sha256();size=0
    if via_ssh:
     command=shlex.join(['curl','--fail','--location','--silent','--show-error','--connect-timeout','15','--max-time','300','--range',f'{start}-{end}',url])
     proc=subprocess.Popen(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',via_ssh,command],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
     r=proc.stdout
    else:
     r=urllib.request.urlopen(req,timeout=120)
     assert r.status==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{p["archive_bytes"]}'
    with r:
     with partial.open('wb') as f:
      while True:
       b=r.read(min(1024*1024,expected-size+1))
       if not b:break
       size+=len(b);assert size<=expected;h.update(b);f.write(b)
    if via_ssh:
     stderr=proc.stderr.read();assert proc.wait()==0,stderr.decode(errors='replace')[:200]
    assert size==expected
    partial.replace(path);note.write_text(json.dumps({'start':start,'end':end,'bytes':size,'sha256':h.hexdigest()})+'\n');return size
   except Exception:
    if attempt==2:raise
 count=(p['archive_bytes']+block-1)//block;done=0
 with concurrent.futures.ThreadPoolExecutor(max_workers=p['download_workers']) as pool:
  jobs=[pool.submit(fetch,i) for i in range(count)]
  for job in concurrent.futures.as_completed(jobs):
   done+=job.result();print(json.dumps({'verified_piece_bytes':done,'total_bytes':p['archive_bytes'],'seconds':time.monotonic()-started}),flush=True)
 partial=target.with_suffix('.assembling');h=hashlib.sha256()
 with partial.open('wb') as f:
  for i in range(count):
   with (pieces/f'{i:04d}.bin').open('rb') as src:
    for b in iter(lambda:src.read(4*1024*1024),b''):h.update(b);f.write(b)
 assert partial.stat().st_size==p['archive_bytes'] and h.hexdigest()==p['archive_sha256']
 partial.replace(target)
 receipt={'status':'OFFICIAL_LFS_SHA256_VERIFIED','protocol_sha256':sha(protocol),'archive':p['archive'],'bytes':target.stat().st_size,'sha256':h.hexdigest(),'seconds':time.monotonic()-started,'revision':p['revision'],'piece_count':count,'downloader_sha256':sha(__file__),'transport':('ssh '+via_ssh+' streaming official URL, no remote files') if via_ssh else 'direct HTTPS ranges'}
 (out/'download_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
 # Only redundant task-owned verified download pieces are removed; final archive retained.
 for path in pieces.iterdir():
  if path.suffix in {'.bin','.json','.partial'}:path.unlink()
 pieces.rmdir();print(json.dumps(receipt),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--protocol',required=True);a.add_argument('--out',required=True);a.add_argument('--via-ssh');v=a.parse_args();download(v.protocol,v.out,v.via_ssh)
