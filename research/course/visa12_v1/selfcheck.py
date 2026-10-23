import importlib.util, io, json, tempfile, tarfile
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
spec=importlib.util.spec_from_file_location('audit','research/course/visa12_v1/audit.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
old=json.load(open('research/outputs/course_p1p2/manifest.json'));pilot=json.load(open('research/outputs/p1_cpu_prep/selection_manifest.json'));p=json.load(open('research/course/visa12_v1/protocol.json'))
rows=[dict(image=s['image'],object=s['class_name'],split='test' if s['role']=='test' else 'train',label='anomaly' if s['label'] else 'normal',mask=s['mask'] or '') for s in old['samples']]
for cls in a.NEW_CLASSES:
 prior_train={s['image'] for s in pilot['samples'] if s['class_name']==cls and s['official_split']=='train'}
 prior_test={s['image'] for s in pilot['samples'] if s['class_name']==cls and s['official_split']=='test' and s['label']=='normal'}
 normals=sorted({f'{cls}/Data/Images/Normal/{i:04d}.JPG' for i in range(1000)}|prior_train|prior_test)
 test=prior_test|set([n for n in normals if n not in prior_train|prior_test][:100-len(prior_test)])
 rows += [dict(image=n,object=cls,split='test' if n in test else 'train',label='normal',mask='') for n in normals]
 for i in range(116 if cls=='pcb4' else 100):
  rows.append(dict(image=f'{cls}/Data/Images/Anomaly/{i:03d}.JPG',object=cls,split='test',label='anomaly',mask=f'{cls}/Data/Masks/Anomaly/{i:03d}.png'))
m, sep=a.freeze(rows,old,pilot,p)
assert len(rows)>=10821 and all(m['classes'][c]==old['classes'][c] for c in a.OLD_CLASSES)
legacy=json.load(open('research/outputs/p3_design_20261022/normal_split_design.json'))
assert all(m['p3_normal_split'][c]==legacy['classes'][c] for c in a.OLD_CLASSES)
assert m==a.freeze(rows,old,pilot,p)[0]
try:a.freeze(rows+[rows[0]],old,pilot,p)
except ValueError:pass
else:raise AssertionError('Duplicate CSV not rejected')
short=[r for r in rows if r['object']!='pcb4' or r['split']=='test' or r['image'].endswith('/0000.JPG')]
try:a.freeze(short,old,pilot,p)
except ValueError:pass
else:raise AssertionError('Budget shortage not rejected')
for path in ('../escape','/absolute','x/../escape','x//y'):
 try:a.safe_path(path)
 except ValueError:pass
 else:raise AssertionError(path)
with tempfile.TemporaryDirectory(prefix='visa12-audit-test-') as temp:
 t=Path(temp); ar=t/'fixture.tar';raw=t/'raw';raw.mkdir()
 buf=io.BytesIO();Image.new('RGB',(3,2),(12,34,56)).save(buf,format='PNG');payload=buf.getvalue()
 paths=['candle/Data/Images/Normal/a.PNG','candle/Data/Images/Normal/b.PNG']
 with tarfile.open(ar,'w') as tar:
  for path in paths:
   item=tarfile.TarInfo(path);item.size=len(payload);tar.addfile(item,io.BytesIO(payload))
 (raw/paths[0]).parent.mkdir(parents=True);(raw/paths[0]).write_bytes(payload)
 samples=[dict(image=path,mask=None,role='calibration',class_name='candle',official_split='train',label=0,sample_id=a.key(path)) for path in paths]
 toy=dict(samples=samples,counts={c:{} for c in a.CLASSES},p3_normal_split={'candle':{'normal_fit':[paths[0]],'normal_threshold':[paths[1]]}})
 audit=dict(errors=[]);args=SimpleNamespace(archive=ar,existing_root=raw,expected_archive_sha256=a.sha(ar))
 a.scan_archive(args,toy,audit)
 assert audit['archive']['sha256']==a.sha(ar) and not audit['errors']
 assert samples[0]['image_audit']['existing_root_status']=='sha256_match'
 assert samples[1]['image_audit']['existing_root_status']=='not_materialized'
 a.summarize(toy,dict(samples=[],classes={}),audit)
 assert any(e['kind']=='p3_cross_role_content_duplicate' for e in audit['errors'])
 assert not any(e['kind']=='cross_role_content_duplicate' for e in audit['errors'])
 try:a.decode_asset(b'corrupt',False)
 except Exception:pass
 else:raise AssertionError('Corrupt image accepted')
print('PASS: >10821-row synthetic freeze; exact old-six/P3 preservation; determinism; duplicate CSV/budget shortage/unsafe path rejection; streaming tar SHA and decode; materialization identity; P3 content leakage; corrupt-file rejection. Fixture self-check only, not real-data audit.')
