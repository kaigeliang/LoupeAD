"""Synthetic end-to-end qualification, including tamper detection."""
import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import run


def put(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
class QualificationTest(unittest.TestCase):
 def test_full_synthetic_seal_and_corruption(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td); pinned=root/'pinned';pinned.mkdir();out=root/'run';out.mkdir();(out/'maps').mkdir()
   d=np.stack([np.full((2,2),v) for v in (.1,.2,.3,.4)]);full=d.min(0);loo=np.stack([np.min(np.delete(d,i,axis=0),axis=0) for i in range(4)]);win=np.zeros((2,2),dtype=int);margin=np.full((2,2),.1);keep=np.ones((2,2),bool);records=[];scope=[]
   for j,n in enumerate((132,132,55,60)):
    ds='fake';cl=f'class{j}';cal=[f'{cl}/cal/{i}' for i in range(20)];test=[f'{cl}/test/{i}' for i in range(n)];refs=[f'{cl}/ref/{i}' for i in range(4)];scope.append(dict(dataset=ds,class_name=cl,reference=refs,calibration=cal,test=test))
    for role,imgs in [('calibration',cal),('test',test)]:
     for img in imgs:
      name=hashlib.sha256(img.encode()).hexdigest()[:24]+'.npz';p=out/'maps'/name
      np.savez_compressed(p,source_distance=d,full=full,loo=loo,keep=keep,winner=win,margin=margin,influence=loo-full)
      records.append(dict(dataset=ds,class_name=cl,image=img,role=role,scores=[.1,.2,.1,.1,.1],map='maps/'+name,map_sha256=run.sha(p)))
   contract=root/'contract.json';put(contract,{'scope':scope});thresholds={f"fake/class{j}":dict(references=s['reference'],thresholds=[.1,.2,.1,.1,.1]) for j,s in enumerate(scope)}
   put(out/'predictions.json',records);put(out/'thresholds.json',thresholds);put(out/'calibration_predictions.json',[r for r in records if r['role']=='calibration'])
   put(out/'calibration_seal.json',{'status':'CALIBRATION_SEALED_BEFORE_TEST','thresholds_sha256':run.sha(out/'thresholds.json'),'calibration_predictions_sha256':run.sha(out/'calibration_predictions.json')})
   seal={'status':'PREDICTIONS_SEALED','bindings':{'contract':run.sha(contract)},'files':{x:run.sha(out/x) for x in ('predictions.json','thresholds.json','calibration_predictions.json','calibration_seal.json')}};put(out/'seal.json',seal);put(pinned/'seal.json',seal)
   for n in ('image_evaluation.json','paired_changes.json','pixel_evaluation.json'):put(out/n,[])
   put(out/'image_evaluation_seal.json',{'prediction_seal_sha256':run.sha(out/'seal.json'),'files':{n:run.sha(out/n) for n in ('image_evaluation.json','paired_changes.json')}})
   put(out/'pixel_evaluation_seal.json',{'prediction_seal_sha256':run.sha(out/'seal.json'),'pixel_evaluation.json':run.sha(out/'pixel_evaluation.json')})
   for n in ('image_evaluation_seal.json','pixel_evaluation_seal.json'): (pinned/n).write_bytes((out/n).read_bytes())
   with patch.object(run,'PINNED',pinned),patch.object(run,'CONTRACT',contract):
    _,got,_=run.qualify(out);self.assertEqual(len(got),459)
    (out/records[0]['map']).write_bytes(b'corrupted')
    with self.assertRaisesRegex(ValueError,'Map hash'):run.qualify(out)
if __name__=='__main__':unittest.main()
