#!/usr/bin/env python3
"""Freeze a metadata-only logical roster, then bind qualified archive bytes."""
import argparse,csv,hashlib,io,json,zipfile
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def save(p,d):
 with Path(p).open('x') as f:json.dump(d,f,indent=2,allow_nan=False)
def roster(metadata,out):
 assert sha(metadata)=='bbeaa75c231c981e443c818859a701fcc0daf1769065abd91631f7e676725980'
 with zipfile.ZipFile(metadata) as z:m=json.loads(z.read('meta_unsupervised.json'))
 old={'Motor/Good/'+i for i in ('000','003','004','009','010')}|{'Motor/NG/bending_1_036'}
 rows={};groups={}
 for split in ('train','test'):
  for r in m[split]['Motor']:
   if r['view']!='000':continue
   group='Motor/'+('NG' if r['object_anomaly'] else 'Good')+'/'+r['object_name']
   assert r['image_anomaly']==r['object_anomaly']
   rows[group,r['illumination']]={'id':r['img_path'],'image':r['img_path'],'group':group,'light':r['illumination'],'view':'000','label':r['image_anomaly'],'mask':r['mask_path'],'official_split':split}
   groups[group]=(split,r['image_anomaly'])
 order=lambda items:sorted(items,key=lambda g:hashlib.sha256(('m2ad-logical-pilot-v1|'+g).encode()).hexdigest())
 train=order(g for g,v in groups.items() if v==('train',0) and g not in old);assert len(train)==25
 roles={'reference':train[:4],'fit':train[4:14],'cal':train[14:22]}
 roles['query']=order(g for g,v in groups.items() if v==('test',0) and g not in old)[:8]+order(g for g,v in groups.items() if v==('test',1) and g not in old)[:8]
 lights=[f'{i:02d}' for i in range(1,11)]
 refs=[{**rows[g,'01'],'role':'reference'} for g in roles['reference']]
 samples=[{**rows[g,l],'role':role} for role in ('fit','cal','query') for g in roles[role] for l in lights]
 save(out,{'status':'FROZEN_METADATA_ONLY_ROSTER','selection':'SHA256 m2ad-logical-pilot-v1|group, ascending; exclude known old exposed groups from all selected roles. Never replace by outcomes.','metadata_sha256':sha(metadata),'physical_independence':'UNVERIFIED; user permits logical exploration only','known_prior_exposure_excluded':sorted(old),'roles':roles,'references':refs,'samples':samples})
def bundle(roster_path,audit_dir,archive,out,cohort_out):
 roster=json.loads(Path(roster_path).read_text());a=json.loads((audit_dir/'data_audit.json').read_text());assert not a['errors'] and a['gate_for_independent_physical_mechanism']=='NOT_PASSED'
 assert a['metadata_sha256']==roster['metadata_sha256']
 for name,digest in a['output_sha256'].items():assert sha(audit_dir/name)==digest,('AUDIT_OUTPUT_HASH_MISMATCH',name)
 assert a['archive_sha256']=='eeffdb29450b5ffc5cb9bbc85afa5010ee633eefb87c4515c0f20b74f93e3e0f'
 geom=json.loads((audit_dir/'geometry.json').read_text());selected=set(sum([roster['roles'][k] for k in ('reference','fit','cal')],[]))
 actual=[(x['logical_group'],x['anchor_light'],x['other_light']) for x in geom if x['logical_group'] in selected]
 expected={(g,'01',f'{i:02d}') for g in selected for i in range(2,11)}
 assert len(actual)==len(set(actual))==198 and set(actual)==expected
 assert all(x['screen_pass'] for x in geom if x['logical_group'] in selected),'SELECTED_NORMAL_GEOMETRY_STOP_NO_REPLACEMENT'
 manifest={r['img_path']:r for r in csv.DictReader((audit_dir/'manifest.csv').open())}
 assert sha(archive)==a['archive_sha256']
 members=json.loads((audit_dir/'member_hashes.json').read_text());mapping={name[name.index('Motor/'):]:name for name in members if 'Motor/' in name};out.mkdir(parents=True,exist_ok=False)
 with zipfile.ZipFile(archive) as z:
  for r in roster['references']+roster['samples']:
   m=manifest[r['image']];assert m['logical_group']==r['group'] and m['official_split']==r['official_split'];r['image_sha256']=m['encoded_sha256'];r['mask_sha256']=None
   for rel in (r['image'],r['mask']):
    if not rel:continue
    name=mapping[rel]
    assert name in members,rel
    h=members[name]['encoded_sha256'];dest=out/rel
    if rel==r['image']:assert members[name]['image_header']['width']==members[name]['image_header']['height']==1024
    if not dest.exists():
     raw=z.read(name);assert hashlib.sha256(raw).hexdigest()==h;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(raw)
    assert sha(dest)==h
    if rel==r['mask']:r['mask_sha256']=h
 roster.update(status='FROZEN_QUALIFIED_LOGICAL_COHORT',roster_sha256=sha(roster_path),data_audit_sha256=sha(audit_dir/'data_audit.json'))
 save(cohort_out,roster)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['roster','bundle']);a.add_argument('--metadata',type=Path);a.add_argument('--roster',type=Path,required=True);a.add_argument('--audit',type=Path);a.add_argument('--archive',type=Path);a.add_argument('--out',type=Path);a.add_argument('--cohort',type=Path);v=a.parse_args()
 roster(v.metadata,v.roster) if v.stage=='roster' else bundle(v.roster,v.audit,v.archive,v.out,v.cohort)
