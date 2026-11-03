"""Independent payload, roster, and role audit before development baseline."""
import argparse,collections,hashlib,io,json,zipfile
from pathlib import Path
from common import ROOT,sha256,save_json
from select_coindefect_development_v1_1 import build
P=ROOT/'research/outputs/coindefect_materialization_audit_v1_1/protocol.json'
SP=ROOT/'research/outputs/coindefect_development_selection_v1_1/protocol.json'

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--materialized',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();plan=json.loads(P.read_text());sp=json.loads(SP.read_text());inv=json.loads(a.inventory.read_text());sel=json.loads(a.selection.read_text());receipt=json.loads(a.receipt.read_text());base=a.materialized.resolve();manifest=json.loads((base/'manifest.json').read_text());out=a.output.resolve()
 if sha256(__file__)!=plan['auditor_sha256'] or sha256(ROOT/'scripts/p1/select_coindefect_development_v1_1.py')!=sp['selector_sha256']:raise ValueError('INSTRUMENT_HASH')
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 if receipt['status']!='DOWNLOADED_VERIFIED' or a.archive.stat().st_size!=plan['publisher_bytes'] or receipt['bytes']!=plan['publisher_bytes']:raise ValueError('ARCHIVE_SIZE')
 h=hashlib.sha256();m=hashlib.md5()
 with a.archive.open('rb') as f:
  while b:=f.read(4194304):h.update(b);m.update(b)
 if m.hexdigest()!=plan['publisher_md5'] or receipt['publisher_md5']!=plan['publisher_md5'] or h.hexdigest()!=receipt['local_sha256'] or h.hexdigest()!=inv['archive_sha256'] or h.hexdigest()!=sel['archive_sha256'] or h.hexdigest()!=manifest['archive_sha256']:raise ValueError('ARCHIVE_PROVENANCE')
 if sha256(a.inventory)!=sel['inventory_sha256'] or sha256(SP)!=sel['selection_protocol_sha256'] or sha256(a.selection)!=manifest['selection_sha256']:raise ValueError('CHAIN_HASH')
 canonical=build(inv,sp)
 for k in ('references','normal_fit','normal_calibration','development_queries'):
  if sel[k]!=canonical[k]:raise ValueError('ROSTER_MISMATCH')
 expected={}
 def put(path,role,defect=None):
  if path in expected:raise ValueError('ROSTER_DUPLICATE')
  expected[path]=(role,defect)
 for seed,paths in sel['references'].items():
  for path in paths:put(path,'reference_'+seed)
 for path in sel['normal_fit']:put(path,'normal_fit')
 for path in sel['normal_calibration']:put(path,'normal_calibration')
 for x in sel['development_queries']:put(x['archive_path'],'query_'+x['role'].split('/')[1],x.get('defect_type'))
 if len(expected)!=540 or manifest['status']!='MATERIALIZED_NO_EXACT_DUPLICATES' or manifest['byte_duplicates'] or manifest['decoded_rgb_duplicates']:raise ValueError('MATERIALIZATION_GATE')
 records=manifest['records'];items={r['archive_path']:r for r in records}
 if len(records)!=540 or len(items)!=540 or set(items)!=set(expected):raise ValueError('RECORD_SET')
 from PIL import Image
 Image.MAX_IMAGE_PIXELS=plan['max_pixels'];byte_hashes={};pixel_hashes={};roles=collections.Counter()
 with zipfile.ZipFile(a.archive) as z:
  for path,(role,defect) in expected.items():
   r=items[path]
   if (r['role'],r['defect_type'])!=(role,defect):raise ValueError('ROLE_OR_DEFECT:'+path)
   loc=(base/r['materialized_path']).resolve()
   if base/'images' not in loc.parents:raise ValueError('IMAGE_PATH_ESCAPE')
   info=z.getinfo(path)
   if info.is_dir() or info.file_size>plan['max_member_bytes']:raise ValueError('MEMBER_LIMIT')
   with z.open(info) as f:raw=f.read(plan['max_member_bytes']+1)
   if len(raw)!=info.file_size or sha256(loc)!=hashlib.sha256(raw).hexdigest() or sha256(loc)!=r['sha256'] or len(raw)!=r['bytes']:raise ValueError('MEMBER_FILE_MISMATCH:'+path)
   with Image.open(io.BytesIO(raw)) as image:
    image.load();rgb=image.convert('RGB')
    if list(rgb.size)!=plan['image_wh']:raise ValueError('IMAGE_SIZE')
    px=hashlib.sha256(rgb.tobytes()).hexdigest()
   if px!=r['decoded_rgb_sha256']:raise ValueError('PIXEL_HASH_MISMATCH:'+path)
   if r['sha256'] in byte_hashes or px in pixel_hashes:raise ValueError('EXACT_DUPLICATE:'+path)
   byte_hashes[r['sha256']]=path;pixel_hashes[px]=path;roles[role]+=1
 if dict(roles)!=plan['role_counts']:raise ValueError('ROLE_COUNTS')
 out.mkdir(parents=True);save_json(out/'audit.json',{'status':'PASS_INDEPENDENT_PAYLOAD_ROLE_AUDIT','archive_sha256':h.hexdigest(),'publisher_md5':m.hexdigest(),'receipt_sha256':sha256(a.receipt),'inventory_sha256':sha256(a.inventory),'selection_sha256':sha256(a.selection),'manifest_sha256':sha256(base/'manifest.json'),'audit_protocol_sha256':sha256(P),'checked_images':len(records),'role_counts':dict(roles),'limitations':'Independently reread ZIP payloads and recomputed file and RGB hashes; shared selector build routine, no feature inference. No near-duplicate, physical-item, historical exposure or independent-confirmation guarantee.'});print('AUDIT_PASS',len(records),'zip payloads and roster roles')
if __name__=='__main__':main()
