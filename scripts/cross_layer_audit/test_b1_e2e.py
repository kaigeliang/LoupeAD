import csv,json,tempfile
from pathlib import Path
import numpy as np, cv2
from scripts.cross_layer_audit import b1_evaluate as m

def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
with tempfile.TemporaryDirectory(prefix='b1_e2e_') as d:
 base=Path(d);out=base/'out';out.mkdir();m.ROOT=base/'root';m.RIA=base/'ria';m.RIA.mkdir(); mask=base/'mask.png';a=np.zeros((448,448),np.uint8);a[:70,:70]=255;cv2.imwrite(str(mask),a);mask_opens=[]
 def fake_mask_path(ds,p):
  mask_opens.append((ds,p));return mask
 m.mask_path=fake_mask_path
 keep=np.ones((32,32),bool);dist=np.ones((32,32));dist[:5,:5]=2
 np.savez(out/'map.npz',keep=keep,L3=dist,L6=dist,L9=dist,L12=dist)
 rows=[];paired=[];scope=[];counter=0
 for cls,n,nfn,nfp in [('candle',132,6,16),('pcb1',132,8,21),('capsule',55,4,5),('carpet',60,0,9)]:
  images=[];assets={}
  for j in range(n):
   im=f'{cls}/{j:03}.png';images.append(im); y=int(j<32); pred=(int(j>=nfn) if y else int(j-32<nfp));counter+=1
   assets[im]={'size_wh':[448,448],'label':y,'mask':'mask.png' if y else None,'mask_sha256':m.sha(mask) if y else None}
   rows.append({'dataset':'visa','class_name':cls,'image':im,'key':str(counter),'grid':[32,32],'map':'map.npz','map_sha256':m.sha(out/'map.npz'),'l12_max_error':0,'l12_score_error':0})
   paired.append({'dataset':'visa','image':im,'source':0,'threshold_mode':'own','label':y,'baseline_pred':pred})
  scope.append({'dataset':'visa','test':images,'expected_assets':assets})
 put(m.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json',{'scope':scope});put(m.RIA/'paired_changes.json',paired);put(m.RIA/'seal.json',{'status':'PREDICTIONS_SEALED'});put(m.RIA/'image_evaluation_seal.json',{'prediction_seal_sha256':m.sha(m.RIA/'seal.json'),'files':{'paired_changes.json':m.sha(m.RIA/'paired_changes.json')}})
 put(out/'predictions.json',rows);score=base/'score_contract.json';put(score,{'synthetic':True});put(out/'prediction_seal.json',{'status':'PREDICTIONS_SEALED_BEFORE_GT','count':379,'max_l12_native_error':0,'predictions_sha256':m.sha(out/'predictions.json'),'contract_sha256':m.sha(score)})
 ec={'status':'B1_EVALUATION_CONTRACT_FROZEN_PRE_GT','execution_permitted':True,'prediction_output_path':str(out),'prediction_seal_sha256':m.sha(out/'prediction_seal.json'),'evaluator_sha256':m.sha(m.__file__),'score_contract_path':str(score),'ria_image_seal_sha256':m.sha(m.RIA/'image_evaluation_seal.json'),'scope_contract_sha256':m.sha(m.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'),'wall_seconds_max':7200,'ram_bytes_max':4294967296,'output_bytes_max':1073741824}
 contract=base/'eval.json';put(contract,ec)
 for invalid in (False,'false'):
  bad=dict(ec);bad['execution_permitted']=invalid;put(contract,bad)
  try:m.main(out,contract)
  except RuntimeError:pass
  else:raise ValueError('invalid GT evaluation authorization accepted')
  if mask_opens:raise ValueError('GT accessed without authorization')
 put(contract,ec)
 grid=m.project(np.ones((480,642),bool),(32,42),'area')
 if grid.shape!=(32,42) or not np.allclose(grid,1):raise ValueError('rectangular resize')
 corner=np.zeros((480,642),bool);corner[-1,-1]=True
 if m.project(corner,(32,42),'area').any():raise ValueError('bottom/right crop')
 tiny=np.zeros((448,448),bool);tiny[1,1]=True
 if not m.project(tiny,(32,32),'area').any() or m.project(tiny,(32,32),'nearest').any():raise ValueError('occupancy sensitivity')
 sealed=(out/'prediction_seal.json').read_bytes();(out/'prediction_seal.json').unlink()
 try:m.main(out,contract)
 except (RuntimeError,FileNotFoundError):pass
 else:raise ValueError('missing seal accepted')
 if mask_opens:raise ValueError('GT accessed with missing seal')
 (out/'prediction_seal.json').write_bytes(sealed)
 original=(out/'map.npz').read_bytes();(out/'map.npz').write_bytes(original+b'tamper')
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('changed prediction map accepted')
 if mask_opens:raise ValueError('GT accessed before prediction integrity verification')
 (out/'map.npz').write_bytes(original)
 m.main(out,contract)
 case_rows=list(csv.DictReader((out/'b1_casebook.csv').open()));case_ids={(r['dataset'],r['image']) for r in case_rows}
 if len(case_ids)!=69 or len(case_rows)!=69*8:raise ValueError('FN/FP casebook coverage')
 if any(r['auroc']!='1.0' or r['ap']!='1.0' for r in case_rows if r['group']=='FN' and r['projection']=='area'):raise ValueError('known synthetic metric')
 result=m.read(out/'b1_audit.json')
 if any(x['mean_delta_vs_L12'] not in (0.0,None) for x in result['summary']):raise ValueError('paired deltas')
 main_fn=next(x for x in result['summary'] if x['projection']=='area' and x['group']=='FN' and x['metric']=='auroc' and x['layer']==3)
 if [main_fn['by_class']['visa/'+k]['valid'] for k in ('candle','pcb1','capsule','carpet')]!=[6,8,4,0]:raise ValueError('class stratification')
 if result['groups']!={'FN':18,'TP':110,'normal':251} or not (out/'b1_casebook.csv').exists() or m.read(out/'b1_evaluation_seal.json')['status']!='B1_EVALUATION_COMPLETE_REQUIRES_REVIEW':raise ValueError('synthetic output mismatch')
 before={n:m.sha(out/n) for n in ('b1_audit.json','b1_casebook.csv','b1_evaluation_seal.json')};open_count=len(mask_opens)
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('repeat evaluation overwrote output')
 if len(mask_opens)!=open_count or before!={n:m.sha(out/n) for n in before}:raise ValueError('repeat call touched GT or output')
 print('PASS synthetic 379-view end-to-end, seal and no-overwrite')
