"""Acquire the single CC BY 4.0 manufacturing ZIP, with pinned size/MD5 and SHA-256."""
import argparse,hashlib,json,os,time,urllib.request
from pathlib import Path
from common import ROOT,sha256,save_json
planpath=ROOT/'research/outputs/coindefect_development_prep_v1/protocol.json';plan=json.loads(planpath.read_text())
if sha256(__file__)!=plan['fetcher_sha256']:raise ValueError('FETCHER_HASH_MISMATCH')
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output.resolve()
if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
out.mkdir(parents=True);partial=out/'manufacturing.zip.partial';final=out/'manufacturing.zip';start=time.monotonic();size=0;md5=hashlib.md5();sha=hashlib.sha256();nextreport=64*1024*1024
try:
 req=urllib.request.Request(plan['file_url'],headers={'User-Agent':'research-provenance-check/1.0'})
 with urllib.request.urlopen(req,timeout=60) as resp,partial.open('xb') as f:
  while True:
   if time.monotonic()-start>plan['wall_seconds_cap']:raise ValueError('DOWNLOAD_WALL_CAP')
   block=resp.read(1024*1024)
   if not block:break
   size+=len(block)
   if size>plan['expected_bytes']:raise ValueError('SIZE_EXCEEDED')
   f.write(block);md5.update(block);sha.update(block)
   if size>=nextreport:print('bytes',size,flush=True);nextreport+=64*1024*1024
  f.flush();os.fsync(f.fileno())
 if size!=plan['expected_bytes'] or md5.hexdigest()!=plan['expected_md5']:raise ValueError('PUBLISHER_SIZE_OR_MD5_MISMATCH')
 partial.rename(final);receipt={'status':'DOWNLOADED_VERIFIED','protocol_sha256':sha256(planpath),'source_url':plan['file_url'],'bytes':size,'publisher_md5':md5.hexdigest(),'local_sha256':sha.hexdigest(),'elapsed_seconds':time.monotonic()-start,'scope':'Development-only manufacturing archive. Entire ZIP bytes were read including test images, but contents have not been listed, extracted, decoded or evaluated. Circulation archive not accessed; acquisition-group and historical exposure remain unverified.'};save_json(out/'receipt.json',receipt);print(json.dumps(receipt,indent=2))
except Exception as e:
 save_json(out/'failure.json',{'status':'DOWNLOAD_FAILED','error':str(e),'bytes_received':size,'elapsed_seconds':time.monotonic()-start});raise
