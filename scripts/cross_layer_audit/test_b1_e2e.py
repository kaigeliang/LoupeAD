import json,tempfile
from pathlib import Path
import numpy as np, cv2
from scripts.cross_layer_audit import b1_evaluate as m

def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
with tempfile.TemporaryDirectory(prefix='b1_e2e_') as d:
 base=Path(d);out=base/'out';out.mkdir();m.ROOT=base/'root';m.RIA=base/'ria';m.RIA.mkdir(); mask=base/'mask.png';a=np.zeros((448,448),np.uint8);a[:70,:70]=255;cv2.imwrite(str(mask),a);m.mask_path=lambda ds,p:mask
 keep=np.ones((32,32),bool);dist=np.ones((32,32));dist[:5,:5]=2
 np.savez(out/'map.npz',keep=keep,L3=dist,L6=dist,L9=dist,L12=dist)
 rows=[];paired=[];scope=[];counter=0
 for cls,n in [('candle',132),('pcb1',132),('capsule',55),('carpet',60)]:
  images=[];assets={}
  for j in range(n):
   im=f'{cls}/{j:03}.png';images.append(im); y=int(counter<128); pred=int(counter>=18) if y else 0;counter+=1
   assets[im]={'size_wh':[448,448],'label':y,'mask':'mask.png' if y else None,'mask_sha256':m.sha(mask) if y else None}
   rows.append({'dataset':'visa','class_name':cls,'image':im,'key':str(counter),'grid':[32,32],'map':'map.npz','map_sha256':m.sha(out/'map.npz'),'l12_max_error':0,'l12_score_error':0})
   paired.append({'dataset':'visa','image':im,'source':0,'threshold_mode':'own','label':y,'baseline_pred':pred})
  scope.append({'dataset':'visa','test':images,'expected_assets':assets})
 put(m.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json',{'scope':scope});put(m.RIA/'paired_changes.json',paired);put(m.RIA/'seal.json',{'status':'PREDICTIONS_SEALED'});put(m.RIA/'image_evaluation_seal.json',{'prediction_seal_sha256':m.sha(m.RIA/'seal.json'),'files':{'paired_changes.json':m.sha(m.RIA/'paired_changes.json')}})
 put(out/'predictions.json',rows);score=base/'score_contract.json';put(score,{'synthetic':True});put(out/'prediction_seal.json',{'status':'PREDICTIONS_SEALED_BEFORE_GT','count':379,'max_l12_native_error':0,'predictions_sha256':m.sha(out/'predictions.json'),'contract_sha256':m.sha(score)})
 ec={'status':'B1_EVALUATION_CONTRACT_FROZEN_PRE_GT','execution_permitted':True,'prediction_output_path':str(out),'prediction_seal_sha256':m.sha(out/'prediction_seal.json'),'evaluator_sha256':m.sha(m.__file__),'score_contract_path':str(score),'ria_image_seal_sha256':m.sha(m.RIA/'image_evaluation_seal.json'),'scope_contract_sha256':m.sha(m.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'),'wall_seconds_max':7200,'ram_bytes_max':4294967296,'output_bytes_max':1073741824}
 contract=base/'eval.json';put(contract,ec);m.main(out,contract)
 result=m.read(out/'b1_audit.json')
 if result['groups']!={'FN':18,'TP':110,'normal':251} or not (out/'b1_casebook.csv').exists() or m.read(out/'b1_evaluation_seal.json')['status']!='B1_EVALUATION_COMPLETE_REQUIRES_REVIEW':raise ValueError('synthetic output mismatch')
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('repeat evaluation overwrote output')
 print('PASS synthetic 379-view end-to-end, seal and no-overwrite')
