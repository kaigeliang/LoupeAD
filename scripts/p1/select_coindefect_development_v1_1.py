"""Select a fixed development-only roster from a verified metadata inventory."""
import argparse,collections,hashlib,json,re
from pathlib import Path,PurePosixPath
from common import ROOT,save_json,sha256
P=ROOT/'research/outputs/coindefect_development_selection_v1_1/protocol.json'

def build(inv,protocol):
 if not re.fullmatch('[0-9a-f]{32}',protocol['publisher_md5']):raise ValueError('PUBLISHER_MD5_FORMAT')
 if inv['status']!='INVENTORY_METADATA_ONLY' or inv['unsafe'] or inv['publisher_md5']!=protocol['publisher_md5']:raise ValueError('UNSAFE_OR_UNVERIFIED_INVENTORY')
 pools=collections.defaultdict(list);names=set();bad=collections.Counter();types=set(protocol['bad_defect_type_counts'])
 for e in inv['entries']:
  name=e['name'];role=e['role'];parts=PurePosixPath(name).parts
  if name in names:raise ValueError('DUPLICATE_NAME')
  names.add(name)
  if role not in ('train/good','test/good','test/bad'):
   if e['image_suffix']:raise ValueError('UNCLASSIFIED_IMAGE')
   continue
  if not e['image_suffix']:raise ValueError('NONIMAGE_IN_IMAGE_ROLE')
  if name.startswith('/') or '\\' in name or any(p in ('.','..') for p in name.split('/')) or len(parts)<4:raise ValueError('BAD_PATH')
  matches=[('/'.join(parts[i:i+2]),i) for i in range(len(parts)-1) if '/'.join(parts[i:i+2]) in ('train/good','test/good','test/bad')]
  if len(matches)!=1 or matches[0][0]!=role or matches[0][1]+2>=len(parts):raise ValueError('AMBIGUOUS_ROLE')
  record={'archive_path':name,'role':role,'bytes':e['bytes'],'crc32_zip_metadata':e['crc32_zip_metadata']}
  if role=='test/bad':
   components=parts[-1].split('__')
   if len(components)<3 or components[1] not in types:raise ValueError('BAD_DEFECT_ENCODING')
   record['defect_type']=components[1];bad[components[1]]+=1
  pools[role].append(record)
 for role,n in protocol['expected_role_counts'].items():
  if len(pools[role])!=n:raise ValueError(f'ROLE_COUNT:{role}:{len(pools[role])}!={n}')
 if dict(bad)!=protocol['bad_defect_type_counts']:raise ValueError('DEFECT_COUNT:'+str(dict(bad)))
 rank=lambda e:hashlib.sha256((protocol['ranking_domain']+'|'+e['archive_path']).encode()).digest()
 normal=sorted(pools['train/good'],key=rank); refs={str(seed):[e['archive_path'] for e in normal[i*4:(i+1)*4]] for i,seed in enumerate(protocol['seeds'])};fit=[e['archive_path'] for e in normal[12:44]];cal=[e['archive_path'] for e in normal[44:76]]
 selected=set(sum(refs.values(),[])+fit+cal)
 if len(selected)!=76:raise ValueError('NORMAL_ROLE_OVERLAP')
 query=sorted(pools['test/good']+pools['test/bad'],key=lambda x:x['archive_path'])
 if selected.intersection(e['archive_path'] for e in query):raise ValueError('TRAIN_TEST_PATH_OVERLAP')
 return {'status':'DEVELOPMENT_ROSTER_ONLY_NOT_MATERIALIZED','archive_sha256':inv['archive_sha256'],'publisher_md5':inv['publisher_md5'],'references':refs,'normal_fit':fit,'normal_calibration':cal,'development_queries':query,'unused_train_good_count':len(normal)-76,'limitations':'Central-directory names, ZIP CRC and sizes are untrusted metadata. Paths are disjoint; byte, decoded-pixel, near-duplicate and physical-item independence remain unverified. All test labels and IDs are development-exposed; no confirmation set is created. No image contents decoded.'}

def main():
 p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();protocol=json.loads(P.read_text())
 if sha256(__file__)!=protocol['selector_sha256']:raise ValueError('SELECTOR_HASH')
 out=a.output.resolve()
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 inv=json.loads(a.inventory.read_text());result=build(inv,protocol);result['inventory_sha256']=sha256(a.inventory);result['selection_protocol_sha256']=sha256(P);out.mkdir(parents=True);save_json(out/'selection.json',result);print('ROSTER_CREATED',len(result['development_queries']),'queries; content not read')
if __name__=='__main__':main()
