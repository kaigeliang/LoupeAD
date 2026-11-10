import tempfile,unittest
from pathlib import Path
import numpy as np
from .extract_features import validate,_validate_saved,verify_complete
from .inspect_assets import ROOT,read
from .inspect_assets import sha
class Tests(unittest.TestCase):
 def test_full_requires_separate_authorization(self):
  with self.assertRaises(PermissionError):validate({'execution_permitted':False,'user_authorization':None})
 def test_template_disabled_and_pins_when_simulated(self):
  import copy
  c=read(ROOT/'research/outputs/cross_layer_evidence_audit_v1/full_execution_contract.template.json')
  with self.assertRaises(PermissionError):validate(c)
  c['execution_permitted']=True;c['user_authorization']='synthetic contract validation';c['status']='AUTHORIZED_FULL_583';validate(c)
  wrong=copy.deepcopy(c);wrong['weight_sha256']='0'*64
  with self.assertRaisesRegex(ValueError,'Weight differs'):validate(wrong)
 def test_reject_scope_before_source_access(self):
  with self.assertRaises(ValueError):validate({'execution_permitted':True,'user_authorization':'test fixture','status':'AUTHORIZED_FULL_583','layers':[3,6,9,12],'max_new_forwards':584,'l12_atol':2e-5,'l12_rtol':0})
 def test_completed_seal_checks_manifest_and_contract(self):
  import json
  from types import SimpleNamespace
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);(p/'ledger.json').write_text('ledger');index={'a':{'key':'a'}};bound={'smoke_reused':[{'key':'b','path':'/smoke/b','sha256':'smokehash'}]}
   ledger=SimpleNamespace(data={'rows':[{'key':'a','sha256':'hash'}]});records=[{'view':{'key':'a'},'origin':'full_extraction','path':str(p/'a.npz'),'feature_sha256':'hash'},{'view':{'key':'b'},'origin':'a2_smoke','path':'/smoke/b','feature_sha256':'smokehash'}]
   m=p/'layer_feature_manifest.json';m.write_text(json.dumps({'contract_sha256':'id','records':records}));seal={'status':'FULL_EXTRACTION_COMPLETE_REQUIRES_REVIEW','contract_sha256':'id','ledger_sha256':sha(p/'ledger.json'),'feature_manifest_sha256':sha(m),'new_forward_calls':1,'unique_views':2};(p/'extraction_seal.json').write_text(json.dumps(seal))
   self.assertTrue(verify_complete(p,'id',ledger,index,bound));m.write_text('{}')
   with self.assertRaises(ValueError):verify_complete(p,'id',ledger,index,bound)
 def test_saved_layers_against_original_and_tamper(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);f=np.ones((6,384),np.float32);old=p/'original.npz';new=p/'new.npz';grid=np.array([2,3]);np.savez(old,features=f,grid=grid,input_sha256=np.array('x'))
   np.savez(new,L3=f,L6=f,L9=f,L12=f,grid=grid,input_sha256=np.array('x'));row={'path':str(old),'sha256':sha(old),'grid':[2,3],'input_sha256':'x'};h=sha(new);_validate_saved(new,row,2e-5,h)
   np.savez(old,features=f*2,grid=grid,input_sha256=np.array('x'))
   with self.assertRaisesRegex(ValueError,'hash mismatch'):_validate_saved(new,row,2e-5,h)
   row['sha256']=sha(old)
   with self.assertRaises(ValueError):_validate_saved(new,row,2e-5,h)
if __name__=='__main__':unittest.main()
