"""End-to-end materialization tests against generated images and local fixture ZIPs."""
import copy,hashlib,io,json,pathlib,shutil,subprocess,sys,tempfile,zipfile
from PIL import Image
from select_coindefect_development_v1 import build
src=pathlib.Path(__file__).resolve().parents[2];root=pathlib.Path(tempfile.mkdtemp(prefix='coin-materialize-test-'));sha=lambda b:hashlib.sha256(b).hexdigest()
try:
 (root/'scripts/p1').mkdir(parents=True);(root/'research/outputs/coindefect_development_selection_v1').mkdir(parents=True);(root/'research/outputs/coindefect_development_materialization_v1').mkdir(parents=True);(root/'research/outputs/coindefect_materialization_audit_v1').mkdir(parents=True);(root/'research/outputs/coindefect_baseline_v1_1').mkdir(parents=True);(root/'research/p1/configs').mkdir(parents=True);(root/'research/p1/configs/rotation_diagnostic.json').write_text('{}');(root/'runs').mkdir()
 for n in ('common.py','select_coindefect_development_v1.py','materialize_coindefect_development_v1.py','audit_coindefect_materialization_v1.py','run_coindefect_baseline_v1_1.py'):shutil.copyfile(src/'scripts/p1'/n,root/'scripts/p1'/n)
 (root/'scripts/p1/run_rotref_minimal.py').write_text('def verify_transferred_pins(): pass\ndef load_frozen_model(*a): pass\ndef nearest_gpu(*a): pass\n')
 sp=json.loads((src/'research/outputs/coindefect_development_selection_v1/protocol.json').read_text());sp['selector_sha256']=sha((root/'scripts/p1/select_coindefect_development_v1.py').read_bytes());entries=[]
 def add(role,name):entries.append({'name':'fixture/'+role+'/'+name,'role':role,'bytes':0,'crc32_zip_metadata':'00000000','image_suffix':True})
 for i in range(1038):add('train/good',f'n-{i}.png')
 for i in range(260):add('test/good',f'n-{i}.png')
 for defect,count in sp['bad_defect_type_counts'].items():
  for i in range(count):add('test/bad',f'F__{defect}__{i}.png')
 inv={'status':'INVENTORY_METADATA_ONLY','unsafe':[],'publisher_md5':sp['publisher_md5'],'archive_sha256':'pending','entries':entries};roster=build(inv,sp);paths=sum(roster['references'].values(),[])+roster['normal_fit']+roster['normal_calibration']+[x['archive_path'] for x in roster['development_queries']];assert len(paths)==540
 def case(duplicate):
  archive=root/('duplicate.zip' if duplicate else 'unique.zip');lookup={e['name']:e for e in entries};first=None
  with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
   for i,path in enumerate(paths):
    image=Image.new('RGB',(4,4),(i%256,i//256,17));b=io.BytesIO();image.save(b,format='PNG');raw=b.getvalue()
    if i==0:first=raw
    if duplicate and i==539:raw=first
    z.writestr(path,raw);info=z.getinfo(path);lookup[path]['bytes']=len(raw);lookup[path]['crc32_zip_metadata']=f'{info.CRC:08x}'
  rawzip=archive.read_bytes();md5=hashlib.md5(rawzip).hexdigest();zh=sha(rawzip);sp['publisher_md5']=md5;sp_path=root/'research/outputs/coindefect_development_selection_v1/protocol.json';sp_path.write_text(json.dumps(sp));inv['publisher_md5']=md5;inv['archive_sha256']=zh;inv_path=root/('inventory-dup.json' if duplicate else 'inventory.json');inv_path.write_text(json.dumps(inv));selection=build(inv,sp);selection['inventory_sha256']=sha(inv_path.read_bytes());selection['selection_protocol_sha256']=sha(sp_path.read_bytes());sel_path=root/('selection-dup.json' if duplicate else 'selection.json');sel_path.write_text(json.dumps(selection));receipt=root/('receipt-dup.json' if duplicate else 'receipt.json');receipt.write_text(json.dumps({'status':'DOWNLOADED_VERIFIED','bytes':len(rawzip),'publisher_md5':md5,'local_sha256':zh}));mp={'materializer_sha256':sha((root/'scripts/p1/materialize_coindefect_development_v1.py').read_bytes()),'publisher_bytes':len(rawzip),'publisher_md5':md5,'max_pixels':1000,'max_member_bytes':10000,'image_wh':[4,4]};(root/'research/outputs/coindefect_development_materialization_v1/protocol.json').write_text(json.dumps(mp));out=root/'runs'/('duplicate' if duplicate else 'unique');run=subprocess.run([sys.executable,str(root/'scripts/p1/materialize_coindefect_development_v1.py'),'--archive',str(archive),'--receipt',str(receipt),'--inventory',str(inv_path),'--selection',str(sel_path),'--output',str(out)],capture_output=True,text=True,timeout=30)
  assert run.returncode==0,(run.stdout,run.stderr);m=json.loads((out/'manifest.json').read_text());assert len(m['records'])==540;assert m['status']==('DUPLICATES_PRESENT_STOP' if duplicate else 'MATERIALIZED_NO_EXACT_DUPLICATES');assert bool(m['byte_duplicates'])==duplicate and bool(m['decoded_rgb_duplicates'])==duplicate
  ap={'auditor_sha256':sha((root/'scripts/p1/audit_coindefect_materialization_v1.py').read_bytes()),'publisher_bytes':len(rawzip),'publisher_md5':md5,'max_pixels':1000,'max_member_bytes':10000,'image_wh':[4,4],'role_counts':{'reference_17':4,'reference_29':4,'reference_43':4,'normal_fit':32,'normal_calibration':32,'query_good':260,'query_bad':204}};(root/'research/outputs/coindefect_materialization_audit_v1/protocol.json').write_text(json.dumps(ap));audit=root/'runs'/('audit-dup' if duplicate else 'audit');cmd=[sys.executable,str(root/'scripts/p1/audit_coindefect_materialization_v1.py'),'--archive',str(archive),'--receipt',str(receipt),'--inventory',str(inv_path),'--selection',str(sel_path),'--materialized',str(out),'--output',str(audit)];arun=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
  if duplicate:assert arun.returncode!=0
  else:
   assert arun.returncode==0,(arun.stdout,arun.stderr);assert json.loads((audit/'audit.json').read_text())['status']=='PASS_INDEPENDENT_PAYLOAD_ROLE_AUDIT'
   bp={'runner_sha256':sha((root/'scripts/p1/run_coindefect_baseline_v1_1.py').read_bytes()),'role_counts':ap['role_counts']};(root/'research/outputs/coindefect_baseline_v1_1/protocol.json').write_text(json.dumps(bp));bcommand=[sys.executable,str(root/'scripts/p1/run_coindefect_baseline_v1_1.py'),'--materialized',str(out),'--audit',str(audit/'audit.json'),'--output',str(root/'runs/baseline')];brun=subprocess.run(bcommand,capture_output=True,text=True,timeout=30);assert brun.returncode==0 and 'PREFLIGHT_OK' in brun.stdout,(brun.stdout,brun.stderr)
   invalid=json.loads((audit/'audit.json').read_text());invalid['manifest_sha256']='tampered';bad_audit=root/'audit-tampered.json';bad_audit.write_text(json.dumps(invalid));bcommand[bcommand.index('--audit')+1]=str(bad_audit);assert subprocess.run(bcommand,capture_output=True,text=True,timeout=30).returncode!=0

   m['records'][0]['role']='normal_fit';(out/'manifest.json').write_text(json.dumps(m));cmd[-1]=str(root/'runs/audit-tampered');assert subprocess.run(cmd,capture_output=True,text=True,timeout=30).returncode!=0
 case(False);case(True);print('MATERIALIZATION_AUDIT_FIXTURE_PASS: 540 images, baseline audit gate, tampering and duplicate stop')
finally:shutil.rmtree(root)
