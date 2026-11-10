"""CPU-only contract guards; no model or dataset access."""
import copy,json,unittest
from pathlib import Path
from unittest.mock import patch
from scripts.cross_layer_audit import seed_extract as s

class SeedContractTest(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.c=json.loads((s.ROOT/'research/outputs/cross_layer_seed_stability_v1/execution_contract.template.json').read_text())
 def test_disabled_rejects(self):
  with self.assertRaisesRegex(RuntimeError,'authorization'):s.validate(self.c)
 def test_contract_checks(self):
  c=copy.deepcopy(self.c);c.update(status='AUTHORIZED_SEED_REFERENCE_EXTRACTION',execution_permitted=True,user_authorization='synthetic only')
  with patch.object(s,'sha',side_effect=lambda p:c['inputs'][str(Path(p).relative_to(s.ROOT))]):
   self.assertEqual(s.validate(c),c)
   for changes in ({'max_forwards':261},{'auto_retry':True},{'l12_atol':1e-3},{'qualification_views':0},{'max_gpu_gib':9},{'user_authorization':''}):
    q=copy.deepcopy(c);q.update(changes)
    with self.assertRaises(RuntimeError,msg=str(changes)):s.validate(q)
 def test_input_corruption_rejected(self):
  c=copy.deepcopy(self.c);c.update(status='AUTHORIZED_SEED_REFERENCE_EXTRACTION',execution_permitted=True,user_authorization='synthetic only')
  with patch.object(s,'sha',return_value='mismatch'):
   with self.assertRaisesRegex(RuntimeError,'input SHA'):s.validate(c)
if __name__=='__main__':unittest.main()
