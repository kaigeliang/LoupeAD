"""Synthetic B3 evaluation: sealed identity, GT order, image/pixel and overwrite."""
import inspect,json,tempfile
from pathlib import Path
import numpy as np
from scripts.cross_layer_audit import b3_evaluate as m

def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
with tempfile.TemporaryDirectory(prefix='b3_eval_') as td:
 base=Path(td);out=base/'out';out.mkdir();m.ROOT=base/'root';m.RIA=base/'ria';m.RIA.mkdir();m.B2=base/'b2';m.B2.mkdir();m.fusion.A4=base/'a4.json';opened=[]
 def gt(ds,asset):
  opened.append((ds,asset['label']));a=np.zeros((4,4),bool)
  if asset['label']:a[:2,:2]=True
  return a
 m.be.load_gt=gt
 np.savez(out/'map.npz',L12_L9=np.full((4,4),.4,np.float32),L12_L6_L3=np.full((4,4),.6,np.float32));map_sha=m.sha(out/'map.npz')
 rows=[];cal=[];banks=[];views=[];scope=[];prior=[];baseline_images=[];baseline_pixels=[];thresholds={};b2th={};b2rows=[]
 for ds,cl,n,nfn,nfp in [('visa','candle',132,6,16),('visa','pcb1',132,8,21),('mvtec_ad','capsule',55,4,5),('mvtec_ad','carpet',60,0,9)]:
  for l in m.fusion.LAYERS:
   p=out/f'{ds}_{cl}_{l}.npy';np.save(p,np.array([0.,1.]));banks.append({'dataset':ds,'class_name':cl,'layer':l,'path':p.name,'sha256':m.sha(p)})
  for j in range(32):views.append({'view':{'key':f'{ds}-{cl}-ref{j}','dataset':ds,'class_name':cl,'image':f'{cl}/ref{j}','role':'reference','size_wh':[4,4]}})
  for j in range(20):
   key=f'{ds}-{cl}-cal{j}';im=f'{cl}/cal{j}';views.append({'view':{'key':key,'dataset':ds,'class_name':cl,'image':im,'role':'calibration','size_wh':[4,4]}});cal.append({'dataset':ds,'class_name':cl,'image':im,'key':key,'map':'map.npz','map_sha256':map_sha,'scores':{'L12_L9':float(np.float32(.4)),'L12_L6_L3':float(np.float32(.6))}})
  thresholds[ds+'/'+cl]={'L12_L9':float(np.float32(.4)),'L12_L6_L3':float(np.float32(.6))};b2th[ds+'/'+cl]={'12':.5};ims=[];assets={}
  for j in range(n):
   key=f'{ds}-{cl}-test{j}';im=f'{cl}/test{j}';y=int(j<32);pred=int(j>=nfn) if y else int(j-32<nfp);score=.8 if pred else .2;ims.append(im);assets[im]={'label':y,'size_wh':[4,4]};views.append({'view':{'key':key,'dataset':ds,'class_name':cl,'image':im,'role':'test','size_wh':[4,4]}})
   rows.append({'dataset':ds,'class_name':cl,'image':im,'key':key,'size_wh':[4,4],'map':'map.npz','map_sha256':map_sha,'scores':{'L12':score,'L12_L9':float(np.float32(.4)),'L12_L6_L3':float(np.float32(.6))}});b2rows.append({'dataset':ds,'class_name':cl,'image':im,'key':key,'size_wh':[4,4],'scores':{'12':score}});prior.append({'dataset':ds,'image':im,'source':0,'threshold_mode':'own','label':y,'baseline_pred':pred})
  scope.append({'dataset':ds,'class_name':cl,'test':ims,'expected_assets':assets});baseline_images.append({'dataset':ds,'class_name':cl,'layer':12,'threshold':.5,'fp':nfp,'fn':nfn});baseline_pixels.append({'dataset':ds,'class_name':cl,'layer':12,'regions':32,'pixel_ap':.5,'pixel_auroc':.5,'aupro30':.5})
 put(m.fusion.A4,{'records':views});put(m.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json',{'scope':scope});put(m.RIA/'paired_changes.json',prior);put(m.RIA/'image_evaluation_seal.json',{'files':{'paired_changes.json':m.sha(m.RIA/'paired_changes.json')}})
 put(m.B2/'b2_image_evaluation.json',{'results':baseline_images});put(m.B2/'b2_pixel_evaluation.json',{'results':baseline_pixels});put(m.B2/'test_predictions.json',b2rows);put(m.B2/'thresholds.json',b2th);put(m.B2/'calibration_seal.json',{'thresholds_sha256':m.sha(m.B2/'thresholds.json')});put(m.B2/'prediction_seal.json',{'test_predictions_sha256':m.sha(m.B2/'test_predictions.json'),'calibration_seal_sha256':m.sha(m.B2/'calibration_seal.json')});put(m.B2/'b2_evaluation_seal.json',{'status':'B2_EVALUATION_COMPLETE_REQUIRES_REVIEW','prediction_seal_sha256':m.sha(m.B2/'prediction_seal.json'),'files':{n:m.sha(m.B2/n) for n in ('b2_image_evaluation.json','b2_pixel_evaluation.json')}})
 put(out/'rank_banks.json',banks);put(out/'calibration_predictions.json',cal);put(out/'thresholds.json',thresholds);put(out/'calibration_seal.json',{'status':'B3_CALIBRATION_SEALED_BEFORE_B3_TEST','calibration_count':80,'bank_count':16,'banks_sha256':m.sha(out/'rank_banks.json'),'calibration_predictions_sha256':m.sha(out/'calibration_predictions.json'),'thresholds_sha256':m.sha(out/'thresholds.json')});put(out/'test_predictions.json',rows)
 scorecontract=base/'score.json';put(scorecontract,{'manifest_sha256':m.sha(m.fusion.A4)});put(out/'prediction_seal.json',{'status':'B3_PREDICTIONS_SEALED_BEFORE_B3_GT_EVALUATION','count':379,'test_predictions_sha256':m.sha(out/'test_predictions.json'),'calibration_seal_sha256':m.sha(out/'calibration_seal.json'),'contract_sha256':m.sha(scorecontract)})
 c={'status':'B3_EVALUATION_CONTRACT_FROZEN','execution_permitted':True,'output_path':str(out),'cpu_threads':6,'wall_seconds_max':7200,'ram_bytes_max':17179869184,'output_bytes_max':17179869184,'evaluator_sha256':m.sha(m.__file__),'scorer_sha256':m.sha(m.fusion.__file__),'b2_evaluator_sha256':m.sha(m.be.__file__),'core_sha256':m.sha(m.fusion.b2.core.__file__),'pixel_code_sha256':m.sha(inspect.getsourcefile(m.be.exact)),'gt_loader_sha256':m.sha(inspect.getsourcefile(m.be.load_gt)),'prediction_seal_sha256':m.sha(out/'prediction_seal.json'),'b2_evaluation_seal_sha256':m.sha(m.B2/'b2_evaluation_seal.json'),'b2_prediction_seal_sha256':m.sha(m.B2/'prediction_seal.json'),'score_contract_path':str(scorecontract),'scope_contract_sha256':m.sha(m.ROOT/'research/outputs/context_mixture_pilot_v1/contract.json'),'ria_image_seal_sha256':m.sha(m.RIA/'image_evaluation_seal.json'),'limitations':['synthetic']}
 contract=base/'contract.json';put(contract,c);raw=(out/'map.npz').read_bytes();(out/'map.npz').write_bytes(raw+b'tamper')
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('tampered map accepted')
 if opened:raise ValueError('GT accessed before seal verification')
 (out/'map.npz').write_bytes(raw);m.main(out,contract)
 image=m.read(out/'b3_image_evaluation.json')['results'];pixel=m.read(out/'b3_pixel_evaluation.json')['results']
 if len(image)!=12 or len(pixel)!=12 or sum(r['fn'] for r in image if r['arm']=='L12')!=18 or sum(r['fp'] for r in image if r['arm']=='L12')!=51:raise ValueError('synthetic metrics')
 h=m.sha(out/'b3_evaluation_seal.json');count=len(opened)
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('overwrite accepted')
 if h!=m.sha(out/'b3_evaluation_seal.json') or count!=len(opened):raise ValueError('repeat touched output or GT')
 print('PASS B3 synthetic GT order, image/pixel and no overwrite')
