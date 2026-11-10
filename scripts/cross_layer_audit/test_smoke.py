import copy,unittest
from . import smoke
class Tests(unittest.TestCase):
 def test_contract_pins_and_rejects_changes(self):
  c=smoke.read(smoke.ROOT/'research/outputs/cross_layer_evidence_audit_v1/a2_execution_contract.json');smoke.validate_contract(c)
  for key,val in [('execution_permitted',False),('l12_atol',1),('max_views',5),('max_seconds',601)]:
   z=copy.deepcopy(c);z[key]=val
   with self.assertRaises((PermissionError,ValueError)):smoke.validate_contract(z)
  z=copy.deepcopy(c);z['views'][0]['image']='../unapproved.png'
  with self.assertRaises(ValueError):smoke.validate_contract(z)
 def test_no_io_before_authorization(self):
  c=smoke.read(smoke.ROOT/'research/outputs/cross_layer_evidence_audit_v1/a2_execution_contract.json');c['user_authorization']=None
  with self.assertRaises(PermissionError):smoke.validate_contract(c)
if __name__=='__main__':unittest.main()
