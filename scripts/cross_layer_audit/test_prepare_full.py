"""Synthetic four-view reuse verification and tamper rejection."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import prepare_full as p
class Tests(unittest.TestCase):
 def test_reuse_four_and_tamper(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);smoke=root/'smoke';smoke.mkdir();a2=root/'qualification.json';contract=root/'contract.json';manifest=root/'manifest.json';entries=[];views=[];rows=[]
   f=np.ones((6,384),np.float32);grid=np.array([2,3])
   for i in range(587):
    key=f'key{i:03}';e={'key':key,'dataset':'x','class_name':f'c{i}','image':f'im{i}','role':'calibration','angle':0,'grid':[2,3],'input_sha256':f'in{i}','per_layer_raw_bytes':6*384*4,'path':str(root/f'orig{i}.npz')}
    if i<4:
     np.savez(e['path'],features=f,grid=grid,input_sha256=np.array(e['input_sha256']));e['sha256']=p.sha(e['path']);out=smoke/f'{key}.npz';np.savez(out,L3=f,L6=f,L9=f,L12=f,grid=grid,input_sha256=np.array(e['input_sha256']))
     v={k:e[k] for k in ('key','dataset','class_name','image','role','angle','grid','input_sha256','sha256')};views.append(v);rows.append({'view':v,'file':out.name,'sha256':p.sha(out)})
    entries.append(e)
   manifest.write_text(json.dumps({'entries':entries}));contract.write_text(json.dumps({'views':views}));q={'status':'A2_SMOKE_PASS','contract_sha256':p.sha(contract),'forward_calls':4,'layers_one_based':[3,6,9,12],'norm':'final LayerNorm, raw float32; no row L2','rows':rows};a2.write_text(json.dumps(q));(smoke/'qualification.json').write_bytes(a2.read_bytes())
   with patch.object(p,'MANIFEST',manifest),patch.object(p,'A2',a2),patch.object(p,'CONTRACT',contract),patch.object(p,'SMOKE',smoke):
    out=p.build_plan();self.assertEqual((out['smoke_count'],out['remaining_count']),(4,583));self.assertEqual(len({r['key'] for r in out['remaining']}),583)
    (smoke/rows[0]['file']).write_bytes(b'tampered')
    with self.assertRaisesRegex(ValueError,'hash mismatch'):p.build_plan()
if __name__=='__main__':unittest.main()
