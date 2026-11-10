"""Synthetic evaluator test; no real GT or model execution."""
import inspect,json,tempfile
from pathlib import Path
import numpy as np
from scripts.cross_layer_audit import seed_evaluate as m

def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
with tempfile.TemporaryDirectory(prefix='seed_eval_test_') as td:
 base=Path(td);out=base/'out';out.mkdir();m.ROOT=base/'root';m.RIA=base/'ria';m.RIA.mkdir();m.ss.A4=base/'a4.json';opened=[]
 def gt(ds,asset):
  opened.append((ds,asset['label']));g=np.zeros((4,4),bool)
  if asset['label']:g[:2,:2]=True
  return g
 m.be.load_gt=gt
 d=np.full((2,2),.2,np.float64);np.savez(out/'map.npz',keep=np.ones((2,2),bool),L9=d,L12=d);hh=m.sha(out/'map.npz');score=m.core_top(d)
 rows=[];cal=[];views=[];scope=[];prior=[];thresholds={}
 for ds,cl,n,nfn,nfp in [('visa','candle',132,6,16),('visa','pcb1',132,8,21),('mvtec_ad','capsule',55,4,5),('mvtec_ad','carpet',60,0,9)]:
  for j in range(32):views.append({'view':{'key':f'{ds}-{cl}-ref{j}','dataset':ds,'class_name':cl,'image':f'{cl}/ref{j}','role':'reference','grid':[2,2],'size_wh':[4,4]}})
  for j in range(20):
   key=f'{ds}-{cl}-cal{j}';im=f'{cl}/cal{j}';views.append({'view':{'key':key,'dataset':ds,'class_name':cl,'image':im,'role':'calibration','grid':[2,2],'size_wh':[4,4]}})
   for seed in (1,2):cal.append({'seed':seed,'dataset':ds,'class_name':cl,'image':im,'key':key,'map':'map.npz','map_sha256':hh,'scores':{'9':score,'12':score}})
  ims=[];assets={}
  for j in range(n):
   key=f'{ds}-{cl}-test{j}';im=f'{cl}/test{j}';y=int(j<32);bp=int(j>=nfn) if y else int(j-32<nfp);ims.append(im);assets[im]={'label':y,'size_wh':[4,4]};views.append({'view':{'key':key,'dataset':ds,'class_name':cl,'image':im,'role':'test','grid':[2,2],'size_wh':[4,4]}});prior.append({'dataset':ds,'image':im,'source':0,'threshold_mode':'own','label':y,'baseline_pred':bp})
   for seed in (1,2):rows.append({'seed':seed,'dataset':ds,'class_name':cl,'image':im,'key':key,'grid':[2,2],'size_wh':[4,4],'map':'map.npz','map_sha256':hh,'scores':{'9':score,'12':score}})
  scope.append({'dataset':ds,'class_name':cl,'test':ims,'expected_assets':assets})
  for seed in (1,2):thresholds[f'{seed}/{ds}/{cl}']={'9':score,'12':score}
 put(m.ss.A4,{'records':views});put(m.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json',{'scope':scope});put(m.RIA/'paired_changes.json',prior);put(m.RIA/'image_evaluation_seal.json',{'files':{'paired_changes.json':m.sha(m.RIA/'paired_changes.json')}})
 put(out/'calibration_predictions.json',cal);put(out/'thresholds.json',thresholds);put(out/'seed0_parity.json',[]);scorecontract=base/'score.json';put(scorecontract,{'dummy':1});put(out/'calibration_seal.json',{'status':'ALL_SEED_CALIBRATION_SEALED_BEFORE_TEST','contract_sha256':m.sha(scorecontract),'calibration_sha256':m.sha(out/'calibration_predictions.json'),'thresholds_sha256':m.sha(out/'thresholds.json'),'seed0_parity_sha256':m.sha(out/'seed0_parity.json')});put(out/'test_predictions.json',rows)
 put(out/'prediction_seal.json',{'status':'SEED_PREDICTIONS_SEALED_BEFORE_GT','test_records':758,'test_predictions_sha256':m.sha(out/'test_predictions.json'),'calibration_seal_sha256':m.sha(out/'calibration_seal.json'),'contract_sha256':m.sha(scorecontract),'runtime_versions':{'numpy':np.__version__,'faiss':m.faiss.__version__}})
 c={'status':'SEED_EVALUATION_AUTHORIZED','execution_permitted':True,'output_path':str(out),'max_seconds':7200,'max_ram_gib':16,'max_disk_gib':12,'cpu_threads':6,'evaluator_sha256':m.sha(m.__file__),'scorer_sha256':m.sha(m.ss.__file__),'core_sha256':m.sha(m.ss.core.__file__),'b2_scorer_sha256':m.sha(m.be.score.__file__),'b2_evaluator_sha256':m.sha(m.be.__file__),'pixel_code_sha256':m.sha(inspect.getsourcefile(m.be.exact)),'gt_loader_sha256':m.sha(inspect.getsourcefile(m.be.load_gt)),'prediction_seal_sha256':m.sha(out/'prediction_seal.json'),'ria_image_seal_sha256':m.sha(m.RIA/'image_evaluation_seal.json'),'scoring_contract_path':str(scorecontract),'a4_manifest_sha256':m.sha(m.ss.A4),'scope_sha256':m.sha(m.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json')};contract=base/'contract.json';put(contract,c)
 raw=(out/'map.npz').read_bytes();(out/'map.npz').write_bytes(raw+b'tamper')
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('tamper accepted')
 if opened:raise ValueError('GT before verification')
 (out/'map.npz').write_bytes(raw);m.main(out,contract)
 image=read_result=m.read(out/'image_metrics.json')['results'];pixel=m.read(out/'pixel_metrics.json')['results']
 if len(image)!=16 or len(pixel)!=16 or any(r['fp']!=0 or r['fn']!=32 for r in image):raise ValueError('synthetic metrics')
 before=m.sha(out/'evaluation_seal.json');count=len(opened)
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('overwrite')
 if before!=m.sha(out/'evaluation_seal.json') or count!=len(opened):raise ValueError('overwrite/GT')
 print('PASS seed evaluation synthetic seals, GT order, metrics, no overwrite')
