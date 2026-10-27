"""Verified archive central-directory inventory, without reading member contents."""
import argparse,collections,hashlib,json,re,stat,unicodedata,zipfile
from pathlib import Path,PurePosixPath
from common import ROOT,save_json,sha256
P=ROOT/'research/outputs/coindefect_archive_inventory_v1_1/protocol.json'
def classify(name):
 if '\\' in name or name.startswith('/') or any(s in ('..','.') for s in name.split('/')):return 'UNSAFE'
 parts=PurePosixPath(name).parts
 if len(parts)>=3:
  for i in range(len(parts)-1):
   if (parts[i],parts[i+1]) in (('train','good'),('test','good'),('test','bad')):
    return '/'.join(parts[i:i+2])
 return 'other'
def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path);p.add_argument('--receipt',type=Path);p.add_argument('--output',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  assert classify('a/train/good/01.png')=='train/good';assert classify('a/test/bad/01.png')=='test/bad';assert classify('../x')=='UNSAFE';assert classify('/x')=='UNSAFE';assert classify('a\\x')=='UNSAFE';assert classify('metadata.json')=='other';print('SELF_TEST_OK');return
 if not all((a.archive,a.receipt,a.output)):raise ValueError('ARCHIVE_RECEIPT_OUTPUT_REQUIRED')
 protocol=json.loads(P.read_text())
 if not re.fullmatch('[0-9a-f]{32}',protocol['publisher_md5']) or sha256(__file__)!=protocol['inspector_sha256']:raise ValueError('INSPECTOR_HASH')
 receipt=json.loads(a.receipt.read_text());archive=a.archive.resolve();out=a.output.resolve()
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 if receipt['status']!='DOWNLOADED_VERIFIED' or archive.stat().st_size!=protocol['expected_bytes'] or receipt['bytes']!=protocol['expected_bytes']:raise ValueError('SIZE_OR_RECEIPT')
 md5=hashlib.md5();sha=hashlib.sha256()
 with archive.open('rb') as f:
  while b:=f.read(4*1024*1024):md5.update(b);sha.update(b)
 if md5.hexdigest()!=protocol['publisher_md5'] or sha.hexdigest()!=receipt['local_sha256'] or receipt['publisher_md5']!=protocol['publisher_md5']:raise ValueError('ARCHIVE_INTEGRITY')
 seen=set();entries=[];counts=collections.Counter();unsafe=[]
 with zipfile.ZipFile(archive) as z:
  for e in z.infolist():
   name=e.filename;canonical=unicodedata.normalize('NFC',name);role=classify(name);mode=(e.external_attr>>16)&0xffff
   if canonical in seen or role=='UNSAFE' or stat.S_ISLNK(mode) or e.flag_bits&1:unsafe.append({'name':name,'duplicate':canonical in seen,'unsafe_path':role=='UNSAFE','symlink':stat.S_ISLNK(mode),'encrypted':bool(e.flag_bits&1)})
   seen.add(canonical)
   if e.is_dir():continue
   suffix=Path(name).suffix.lower();image=suffix in ('.png','.jpg','.jpeg','.bmp','.tif','.tiff');counts[role+('/image' if image else '/other')]+=1
   entries.append({'name':name,'role':role,'image_suffix':image,'bytes':e.file_size,'compressed_bytes':e.compress_size,'crc32_zip_metadata':format(e.CRC,'08x')})
 out.mkdir(parents=True)
 save_json(out/'inventory.json',{'status':'INVENTORY_UNSAFE' if unsafe else 'INVENTORY_METADATA_ONLY','archive_sha256':sha.hexdigest(),'publisher_md5':md5.hexdigest(),'protocol_sha256':sha256(P),'member_count':len(entries),'counts':dict(counts),'unsafe':unsafe,'entries':entries,'limitation':'ZIP central-directory metadata only. No member content has been read, decoded, extracted or verified; CRC metadata is not a payload integrity check. Paths include labels and are development-exposed. No inference or selection.'})
 print('INVENTORY_COMPLETE',len(entries),dict(counts),'unsafe',len(unsafe))
if __name__=='__main__':main()
