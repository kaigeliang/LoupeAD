import importlib.util,io,json,tempfile,unittest,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
spec=importlib.util.spec_from_file_location('m2ad',Path(__file__).parents[1]/'scripts/research/audit_m2ad_pnq.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class QualificationTest(unittest.TestCase):
 def test_geometry_known_translation(self):
  rng=np.random.default_rng(2);a=rng.integers(0,256,(512,512,3),dtype=np.uint8);b=np.roll(a,2,axis=1);r=m.geometry(a,b)
  self.assertAlmostEqual(r['shift_xy_at_longedge512'][0],2,delta=.1);self.assertTrue(r['screen_pass'])
 def test_complete_logical_stack_never_certifies_physical_identity(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);archive=root/'Motor.zip';metadata=root/'jsons.zip';meta={'train':{'Motor':[]},'test':{'Motor':[]}}
   with zipfile.ZipFile(archive,'w') as z:
    for split,status,obj in [('train','Good','000'),('test','NG','damage_000')]:
     for view in range(0,360,30):
      for light in range(1,11):
       path=f'Motor/{status}/{obj}/A{view:03d}_I{light:02d}.png';rng=np.random.default_rng(view+light+(1000 if status=='NG' else 0));a=rng.integers(0,256,(16,16,3),dtype=np.uint8);b=io.BytesIO();Image.fromarray(a).save(b,format='PNG');z.writestr(path,b.getvalue())
       meta[split]['Motor'].append(dict(img_path=path,view=f'{view:03d}',illumination=f'{light:02d}',object_name=obj,object_anomaly=int(status=='NG'),image_anomaly=int(status=='NG'),cls_name='Motor',mask_path=(f'Motor/Mask/NG/{obj}/A{view:03d}.png' if status=='NG' else ''),seg_path='',detectable=''))
       if status=='NG' and light==1:z.writestr(f'Motor/Mask/NG/{obj}/A{view:03d}.png',b.getvalue())
   with zipfile.ZipFile(metadata,'w') as z:z.writestr('meta_unsupervised.json',json.dumps(meta))
   p={'archive_bytes':archive.stat().st_size,'archive_sha256':m.sha(archive),'metadata_sha256':m.sha(metadata),'category':'Motor','lights':[f'{i:02d}' for i in range(1,11)],'view':'000','revision':'synthetic-fixture'};pp=root/'protocol.json';pp.write_text(json.dumps(p));out=root/'out';m.audit(pp,archive,metadata,out)
   r=json.loads((out/'data_audit.json').read_text());self.assertEqual(r['rgb_images'],240);self.assertEqual(r['normal_fixedview_images_decoded'],10);self.assertEqual(r['test_image_pixels_decoded'],0);self.assertEqual(r['mask_pixels_decoded'],0);self.assertEqual(r['gate_for_independent_physical_mechanism'],'NOT_PASSED')
   with self.assertRaises(FileExistsError):m.audit(pp,archive,metadata,out)
   cached=root/'normal_view000/Motor/Good/000/A000_I01.png';cached.write_bytes(b'corrupt cached image')
   with self.assertRaisesRegex(AssertionError,'Normal subset byte mismatch'):m.audit(pp,archive,metadata,root/'bad-cache-out')
   moved=meta['train']['Motor'].pop();meta['test']['Motor'].append(moved)
   with zipfile.ZipFile(metadata,'w') as z:z.writestr('meta_unsupervised.json',json.dumps(meta))
   p['metadata_sha256']=m.sha(metadata);pp.write_text(json.dumps(p))
   with self.assertRaisesRegex(AssertionError,'Logical group crosses official splits'):m.audit(pp,archive,metadata,root/'split-leak-out')
   meta['test']['Motor'].pop();meta['train']['Motor'].append(moved);meta['test']['Motor'][0]['mask_path']=''
   with zipfile.ZipFile(metadata,'w') as z:z.writestr('meta_unsupervised.json',json.dumps(meta))
   p['metadata_sha256']=m.sha(metadata);pp.write_text(json.dumps(p))
   with self.assertRaisesRegex(AssertionError,'Anomaly missing mask path'):m.audit(pp,archive,metadata,root/'missing-mask-out')
if __name__=='__main__':unittest.main()
