"""Materialize a precommitted development roster and reject exact duplicates."""
import argparse,collections,hashlib,io,json,os,zipfile
from pathlib import Path
from common import ROOT,save_json,sha256
from select_coindefect_development_v1_1 import build
P=ROOT/'research/outputs/coindefect_development_materialization_v1_1/protocol.json'
SP=ROOT/'research/outputs/coindefect_development_selection_v1_1/protocol.json'

def duplicate_groups(records,key):
 groups=collections.defaultdict(list)
 for r in records:groups[r[key]].append({'archive_path':r['archive_path'],'role':r['role']})
 return [{'sha256':h,'members':v} for h,v in groups.items() if len(v)>1]

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--inventory',type=Path,required=True);p.add_argument('--selection',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();protocol=json.loads(P.read_text());sp=json.loads(SP.read_text());inv=json.loads(a.inventory.read_text());sel=json.loads(a.selection.read_text());receipt=json.loads(a.receipt.read_text());out=a.output.resolve()
 if sha256(__file__)!=protocol['materializer_sha256'] or sha256(ROOT/'scripts/p1/select_coindefect_development_v1_1.py')!=sp['selector_sha256']:raise ValueError('INSTRUMENT_HASH')
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 if receipt['status']!='DOWNLOADED_VERIFIED' or a.archive.stat().st_size!=protocol['publisher_bytes'] or receipt['bytes']!=protocol['publisher_bytes']:raise ValueError('ARCHIVE_RECEIPT')
 md5=hashlib.md5();sha=hashlib.sha256()
 with a.archive.open('rb') as f:
  while b:=f.read(4194304):md5.update(b);sha.update(b)
 if md5.hexdigest()!=protocol['publisher_md5'] or receipt['publisher_md5']!=protocol['publisher_md5'] or sha.hexdigest()!=receipt['local_sha256'] or inv['archive_sha256']!=sha.hexdigest() or sel['archive_sha256']!=sha.hexdigest():raise ValueError('ARCHIVE_HASH_MISMATCH')
 if sha256(a.inventory)!=sel['inventory_sha256'] or sha256(SP)!=sel['selection_protocol_sha256']:raise ValueError('SELECTION_OR_INVENTORY_PIN')
 canonical=build(inv,sp)
 for k in ('references','normal_fit','normal_calibration','development_queries'):
  if sel[k]!=canonical[k]:raise ValueError('SELECTION_RECOMPUTE:'+k)
 selected=[]
 for seed,paths in sel['references'].items():selected.extend((path,'reference_'+seed,None) for path in paths)
 selected.extend((path,'normal_fit',None) for path in sel['normal_fit']);selected.extend((path,'normal_calibration',None) for path in sel['normal_calibration'])
 selected.extend((x['archive_path'],'query_'+x['role'].split('/')[1],x.get('defect_type')) for x in sel['development_queries'])
 if len(selected)!=540 or len({x[0] for x in selected})!=540:raise ValueError('ROSTER_CARDINALITY')
 lookup={x['name']:x for x in inv['entries']};out.mkdir(parents=True);(out/'images').mkdir();records=[]
 try:
  from PIL import Image
  Image.MAX_IMAGE_PIXELS=protocol['max_pixels']
  with zipfile.ZipFile(a.archive) as z:
   for path,role,defect in selected:
    item=lookup[path];info=z.getinfo(path)
    if info.is_dir() or info.file_size!=item['bytes'] or format(info.CRC,'08x')!=item['crc32_zip_metadata'] or info.file_size>protocol['max_member_bytes']:raise ValueError('MEMBER_METADATA:'+path)
    with z.open(info) as f:raw=f.read(protocol['max_member_bytes']+1)
    if len(raw)!=info.file_size:raise ValueError('MEMBER_LENGTH:'+path)
    with Image.open(io.BytesIO(raw)) as image:
     image.load();rgb=image.convert('RGB')
     if list(rgb.size)!=protocol['image_wh']:raise ValueError('IMAGE_SIZE:'+path)
     pixelhash=hashlib.sha256(rgb.tobytes()).hexdigest()
    tag=hashlib.sha256(path.encode()).hexdigest();suffix=Path(path).suffix.lower();dest=out/'images'/(tag+suffix)
    with dest.open('xb') as f:f.write(raw)
    records.append({'archive_path':path,'role':role,'defect_type':defect,'materialized_path':'images/'+dest.name,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'decoded_rgb_sha256':pixelhash,'size_wh':protocol['image_wh']})
  dbytes=duplicate_groups(records,'sha256');dpixels=duplicate_groups(records,'decoded_rgb_sha256');status='DUPLICATES_PRESENT_STOP' if dbytes or dpixels else 'MATERIALIZED_NO_EXACT_DUPLICATES'
  save_json(out/'manifest.json',{'status':status,'archive_sha256':sha.hexdigest(),'selection_sha256':sha256(a.selection),'materialization_protocol_sha256':sha256(P),'records':records,'byte_duplicates':dbytes,'decoded_rgb_duplicates':dpixels,'limitations':'Only 540 selected images checked. Exact file and decoded RGB identity are not tests of near-duplicates, same physical item, capture batch, historical exposure, or confirmation eligibility. Test good/bad are development queries. No model inference or ground-truth pixel masks.'})
  print(status,'images',len(records),'byte_duplicate_groups',len(dbytes),'pixel_duplicate_groups',len(dpixels))
 except Exception as e:
  save_json(out/'failure.json',{'status':'FAILED_PRESERVED','error':f'{type(e).__name__}: {e}','images_written':len(records)});raise
if __name__=='__main__':main()
