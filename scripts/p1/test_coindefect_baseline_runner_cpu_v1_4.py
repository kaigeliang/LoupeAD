"""CPU-only mocked-encoder integration of the frozen baseline runner."""
import copy,hashlib,io,json,pathlib,shutil,subprocess,sys,tempfile,zipfile
from PIL import Image
from select_coindefect_development_v1_1 import build
src=pathlib.Path(__file__).resolve().parents[2];root=pathlib.Path(tempfile.mkdtemp(prefix='coin-materialize-test-'));sha=lambda b:hashlib.sha256(b).hexdigest()
try:
 (root/'scripts/p1').mkdir(parents=True);(root/'research/outputs/coindefect_development_selection_v1_1').mkdir(parents=True);(root/'research/outputs/coindefect_development_materialization_v1_1').mkdir(parents=True);(root/'research/outputs/coindefect_materialization_audit_v1_1').mkdir(parents=True);(root/'research/outputs/coindefect_baseline_v1_4').mkdir(parents=True);(root/'research/p1/configs').mkdir(parents=True);(root/'research/p1/configs/rotation_diagnostic.json').write_text('{}');(root/'runs').mkdir()
 for n in ('common.py','select_coindefect_development_v1_1.py','materialize_coindefect_development_v1_1.py','audit_coindefect_materialization_v1_1.py','screen_coindefect_nearduplicates_v1_1.py','run_coindefect_baseline_v1_4.py','analyze_coindefect_baseline_v1_4.py','trace_core.py'):shutil.copyfile(src/'scripts/p1'/n,root/'scripts/p1'/n)
 (root/'scripts/p1/run_rotref_minimal.py').write_text('def verify_transferred_pins(): pass\ndef load_frozen_model(*a): pass\ndef nearest_gpu(*a): pass\n')
 sp=json.loads((src/'research/outputs/coindefect_development_selection_v1_1/protocol.json').read_text());sp['selector_sha256']=sha((root/'scripts/p1/select_coindefect_development_v1_1.py').read_bytes());entries=[]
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
  rawzip=archive.read_bytes();md5=hashlib.md5(rawzip).hexdigest();zh=sha(rawzip);sp['publisher_md5']=md5;sp_path=root/'research/outputs/coindefect_development_selection_v1_1/protocol.json';sp_path.write_text(json.dumps(sp));inv['publisher_md5']=md5;inv['archive_sha256']=zh;inv_path=root/('inventory-dup.json' if duplicate else 'inventory.json');inv_path.write_text(json.dumps(inv));selection=build(inv,sp);selection['inventory_sha256']=sha(inv_path.read_bytes());selection['selection_protocol_sha256']=sha(sp_path.read_bytes());sel_path=root/('selection-dup.json' if duplicate else 'selection.json');sel_path.write_text(json.dumps(selection));receipt=root/('receipt-dup.json' if duplicate else 'receipt.json');receipt.write_text(json.dumps({'status':'DOWNLOADED_VERIFIED','bytes':len(rawzip),'publisher_md5':md5,'local_sha256':zh}));mp={'materializer_sha256':sha((root/'scripts/p1/materialize_coindefect_development_v1_1.py').read_bytes()),'publisher_bytes':len(rawzip),'publisher_md5':md5,'max_pixels':1000,'max_member_bytes':10000,'image_wh':[4,4]};(root/'research/outputs/coindefect_development_materialization_v1_1/protocol.json').write_text(json.dumps(mp));out=root/'runs'/('duplicate' if duplicate else 'unique');run=subprocess.run([sys.executable,str(root/'scripts/p1/materialize_coindefect_development_v1_1.py'),'--archive',str(archive),'--receipt',str(receipt),'--inventory',str(inv_path),'--selection',str(sel_path),'--output',str(out)],capture_output=True,text=True,timeout=30)
  assert run.returncode==0,(run.stdout,run.stderr);m=json.loads((out/'manifest.json').read_text());assert len(m['records'])==540;assert m['status']==('DUPLICATES_PRESENT_STOP' if duplicate else 'MATERIALIZED_NO_EXACT_DUPLICATES');assert bool(m['byte_duplicates'])==duplicate and bool(m['decoded_rgb_duplicates'])==duplicate
  ap={'auditor_sha256':sha((root/'scripts/p1/audit_coindefect_materialization_v1_1.py').read_bytes()),'publisher_bytes':len(rawzip),'publisher_md5':md5,'max_pixels':1000,'max_member_bytes':10000,'image_wh':[4,4],'role_counts':{'reference_17':4,'reference_29':4,'reference_43':4,'normal_fit':32,'normal_calibration':32,'query_good':260,'query_bad':204}};(root/'research/outputs/coindefect_materialization_audit_v1_1/protocol.json').write_text(json.dumps(ap));audit=root/'runs'/('audit-dup' if duplicate else 'audit');cmd=[sys.executable,str(root/'scripts/p1/audit_coindefect_materialization_v1_1.py'),'--archive',str(archive),'--receipt',str(receipt),'--inventory',str(inv_path),'--selection',str(sel_path),'--materialized',str(out),'--output',str(audit)];arun=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
  if duplicate:assert arun.returncode!=0
  else:
   assert arun.returncode==0,(arun.stdout,arun.stderr);assert json.loads((audit/'audit.json').read_text())['status']=='PASS_INDEPENDENT_PAYLOAD_ROLE_AUDIT'
   (root/'research/outputs/coindefect_nearduplicate_screen_v1_1').mkdir(parents=True);npp=root/'research/outputs/coindefect_nearduplicate_screen_v1_1/protocol.json';npp.write_text(json.dumps({'screen_sha256':sha((root/'scripts/p1/screen_coindefect_nearduplicates_v1_1.py').read_bytes())}));near=root/'near.json';near.write_text(json.dumps({'status':'NO_FLAGS_NOT_INDEPENDENCE_CERTIFICATION','images':540,'flagged_pairs':[],'flag_counts':{},'manifest_sha256':sha((out/'manifest.json').read_bytes()),'audit_sha256':sha((audit/'audit.json').read_bytes()),'protocol_sha256':sha(npp.read_bytes())}))
   bp={'runner_sha256':sha((root/'scripts/p1/run_coindefect_baseline_v1_4.py').read_bytes()),'analyzer_sha256':sha((root/'scripts/p1/analyze_coindefect_baseline_v1_4.py').read_bytes()),'role_counts':ap['role_counts'],'wall_seconds_cap':240};(root/'research/outputs/coindefect_baseline_v1_4/protocol.json').write_text(json.dumps(bp));bcommand=[sys.executable,str(root/'scripts/p1/run_coindefect_baseline_v1_4.py'),'--materialized',str(out),'--audit',str(audit/'audit.json'),'--neardup',str(near),'--output',str(root/'runs/baseline')];brun=subprocess.run(bcommand,capture_output=True,text=True,timeout=30);assert brun.returncode==0 and 'PREFLIGHT_OK' in brun.stdout,(brun.stdout,brun.stderr)
   bad_near=root/'near-flagged.json';flagged=json.loads(near.read_text());flagged.update({'status':'REVIEW_REQUIRED_FLAGS_PRESENT','flagged_pairs':[{'a':'x','b':'y'}],'flag_counts':{'train_vs_query':1}});bad_near.write_text(json.dumps(flagged));gatecmd=list(bcommand);gatecmd[gatecmd.index('--neardup')+1]=str(bad_near);assert subprocess.run(gatecmd,capture_output=True,text=True,timeout=30).returncode!=0
   (root/'research/p1/configs/rotation_diagnostic.json').write_text(json.dumps({'pca_random_state':0}))
   (root/'scripts/p1/src').mkdir();(root/'scripts/p1/src/__init__.py').write_text('');(root/'scripts/p1/src/utils.py').write_text('def rotate_image(rgb, angle): return rgb\n')
   (root/'scripts/p1/run_rotref_minimal.py').write_text("""import numpy as np, torch
import torch.nn.functional as F
def verify_transferred_pins(): pass
class FakeModel:
 def prepare_image(self, rgb):
  t=torch.from_numpy(rgb.copy()).permute(2,0,1).float()/255.0
  return F.interpolate(t.unsqueeze(0),size=(28,28),mode='nearest')[0],(2,2)
 def extract_features(self,t):
  return (t.reshape(3,2,14,2,14).mean((2,4)).permute(1,2,0).reshape(4,3)+0.01).numpy()
 def compute_background_mask(self,f,grid,threshold,masking_type): return np.ones(grid,dtype=bool)
def load_frozen_model(*args): return FakeModel()
def nearest_gpu(bank,bnorm,q,qn,torch):
 d=qn+bnorm.unsqueeze(0)-2.0*torch.mm(q,bank.T); v,i=torch.min(torch.clamp_min(d,0),dim=1);return (v*.5).numpy(),i.numpy()
""")
   wrapper=root/'fake_cpu_wrapper.py';wrapper.write_text("""import runpy,sys,torch
original=torch.Tensor.to
def fake_to(self,*args,**kwargs):
 if args and isinstance(args[0],str) and args[0].startswith('cuda'): return self
 if isinstance(kwargs.get('device'),str) and kwargs['device'].startswith('cuda'): kwargs['device']='cpu'
 return original(self,*args,**kwargs)
torch.Tensor.to=fake_to;torch.cuda.is_available=lambda:True;torch.cuda.get_device_name=lambda *a:'FAKE CPU MODEL'
script=sys.argv[1];sys.argv=sys.argv[1:];sys.path.insert(0,str(__import__('pathlib').Path(script).parent));runpy.run_path(script,run_name='__main__')
""")
   bcommand=[sys.executable,str(wrapper),str(root/'scripts/p1/run_coindefect_baseline_v1_4.py'),'--materialized',str(out),'--audit',str(audit/'audit.json'),'--neardup',str(near),'--output',str(root/'runs/fake-baseline'),'--execute-gpu'];brun=subprocess.run(bcommand,capture_output=True,text=True,timeout=240);assert brun.returncode==0,(brun.stdout,brun.stderr);raw=root/'runs/fake-baseline/raw.json';results=json.loads(raw.read_text());assert results['forward_images']==2208 and len(results['rows'])==6336 and len(results['parity'])==15 and results['gpu']=='FAKE CPU MODEL'
   analysis=root/'runs/fake-analysis.json';ares=subprocess.run([sys.executable,str(root/'scripts/p1/analyze_coindefect_baseline_v1_4.py'),str(raw),str(analysis)],capture_output=True,text=True,timeout=30);assert ares.returncode==0,(ares.stdout,ares.stderr);assert json.loads(analysis.read_text())['status']=='DEVELOPMENT_BASELINES_ONLY';print('FAKE_CPU_V14_BASELINE_PASS: near-duplicate stop, 2208 fake forwards, 6336 rows, 15 parity checks')
   invalid=json.loads((audit/'audit.json').read_text());invalid['manifest_sha256']='tampered';bad_audit=root/'audit-tampered.json';bad_audit.write_text(json.dumps(invalid));bcommand[bcommand.index('--audit')+1]=str(bad_audit);assert subprocess.run(bcommand,capture_output=True,text=True,timeout=30).returncode!=0

   m['records'][0]['role']='normal_fit';(out/'manifest.json').write_text(json.dumps(m));cmd[-1]=str(root/'runs/audit-tampered');assert subprocess.run(cmd,capture_output=True,text=True,timeout=30).returncode!=0
 case(False);print('FAKE_INFERENCE_ONLY: CPU fixture; no real model or dataset')
finally:shutil.rmtree(root)
