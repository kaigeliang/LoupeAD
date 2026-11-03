"""Recover finished archive after correcting a malformed copied publisher checksum."""
import argparse,hashlib,json,re,shutil
from pathlib import Path
from common import ROOT,sha256,save_json
P=ROOT/'research/outputs/coindefect_archive_recovery_v1/protocol.json';plan=json.loads(P.read_text())
if sha256(__file__)!=plan['runner_sha256'] or not re.fullmatch('[0-9a-f]{32}',plan['publisher_md5']):raise ValueError('RUNNER_OR_PUBLISHER_MD5_FORMAT')
p=argparse.ArgumentParser();p.add_argument('--failed-output',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();prev=a.failed_output.resolve();out=a.output.resolve()
if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
if sha256(prev/'failure.json')!=plan['failed_receipt_sha256']:raise ValueError('FAILURE_RECEIPT_MISMATCH')
fail=json.loads((prev/'failure.json').read_text())
if fail['status']!='FAILED_PRESERVED' or fail['chunks_completed']!=565 or fail['error']!='ValueError: PUBLISHER_INTEGRITY_MISMATCH':raise ValueError('PREVIOUS_STATE_MISMATCH')
source=prev/'manufacturing.zip.partial';md5=hashlib.md5();sha=hashlib.sha256();size=0
with source.open('rb') as f:
 while b:=f.read(4194304):size+=len(b);md5.update(b);sha.update(b)
if size!=plan['publisher_bytes'] or md5.hexdigest()!=plan['publisher_md5'] or sha.hexdigest()!=plan['observed_source_sha256']:raise ValueError('SOURCE_INTEGRITY_MISMATCH')
out.mkdir(parents=True);target=out/'manufacturing.zip';shutil.copyfile(source,target)
if target.stat().st_size!=size or sha256(target)!=sha.hexdigest():raise ValueError('COPY_HASH_MISMATCH')
save_json(out/'receipt.json',{'status':'DOWNLOADED_VERIFIED','bytes':size,'publisher_md5':md5.hexdigest(),'local_sha256':sha.hexdigest(),'source_failure_sha256':sha256(prev/'failure.json'),'recovery_protocol_sha256':sha256(P),'reason':'Prior 31-character copied checksum was malformed; original failure is preserved. Publisher metadata and independent file hashing matched this corrected 32-character MD5.','scope':'Development-only; full compressed ZIP bytes read, no member listing/extraction/decoding/model inference, no independent confirmation claim.'});print('RECOVERY_VERIFIED',size,md5.hexdigest(),sha.hexdigest())
