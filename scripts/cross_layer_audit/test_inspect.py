"""Read-only identity and geometry guards; no model or real image access."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from . import inspect_assets as a
class Tests(unittest.TestCase):
 def test_grid_integer_geometry(self):
  self.assertEqual(a.expected_grid([100,103]),[32,32]);self.assertEqual(a.expected_grid([200,100]),[32,64])
  with self.assertRaises(ValueError):a.expected_grid([0,100])
 def test_inventory_contract_and_protocol_pinned(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td);i=p/'inventory';c=p/'contract';pr=p/'protocol';seal=p/'seal'
   for f in (i,c,pr):f.write_text(f.name)
   seal.write_text(json.dumps({'status':'PREDICTIONS_SEALED','bindings':{'inventory':a.sha(i),'contract':a.sha(c)}}))
   with patch.object(a,'INV',i),patch.object(a,'CONTRACT',c),patch.object(a,'PROTOCOL',pr),patch.object(a,'SEAL',seal),patch.object(a,'PROTOCOL_SHA',a.sha(pr)):
    a.verify_binding();i.write_text('changed')
    with self.assertRaisesRegex(ValueError,'binding'):a.verify_binding()
if __name__=='__main__':unittest.main()
