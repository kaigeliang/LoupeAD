"""Synthetic only: B2 seal, threshold, map tamper and metric flow."""
import inspect,json,shutil,tempfile
from pathlib import Path
import numpy as np
from scripts.cross_layer_audit import b2_evaluate as m

def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
with tempfile.TemporaryDirectory(prefix='b2_e2e_') as td:
 base=Path(td);out=base/'out';out.mkdir();root=base/'root';ria=base/'ria';ria.mkdir();b1=base/'b1';b1.mkdir()
 oldroot=m.ROOT
 for n in ('scripts/reference_influence/pixel.py','scripts/context_mixture/evaluate.py'):
  dest=root/n;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(oldroot/n,dest)
 m.ROOT=root;m.RIA=ria;m.B1=b1
 opened=[]
 def gt(ds,asset):
  opened.append((ds,asset['label']));a=np.zeros((4,4),bool)
  if asset['label']:a[:2,:2]=True
  return a
 m.load_gt=gt
 d=np.array([[.1,.8],[.2,.3]],np.float64);np.savez(b1/'native.npz',keep=np.ones((2,2),bool),L3=d,L6=d,L9=d,L12=d)
 np.savez(out/'cal.npz',L12=d);cal=[{'dataset':'visa','class_name':cl,'image':f'{cl}/cal{j}','map':'cal.npz','map_sha256':m.sha(out/'cal.npz'),'scores':{str(l):.5 for l in (3,6,9,12)}} for cl in ('candle','pcb1','capsule','carpet') for j in range(20)];put(out/'calibration_predictions.json',cal);put(out/'thresholds.json',{f'visa/{cl}':{str(l):.5 for l in (3,6,9,12)} for cl in ('candle','pcb1','capsule','carpet')})
 score_contract=base/'score.json';put(score_contract,{'synthetic':True});put(out/'calibration_seal.json',{'status':'B2_CALIBRATION_SEALED_BEFORE_B2_TEST_MAPS','count':80,'thresholds_sha256':m.sha(out/'thresholds.json'),'predictions_sha256':m.sha(out/'calibration_predictions.json')})
 native_hash=m.sha(b1/'native.npz');digest=m.score.map_hash(m.score.render(d,(4,4)));rows=[];prior=[];scope=[];idx=0
 for cl,n,nfn,nfp in [('candle',132,6,16),('pcb1',132,8,21),('capsule',55,4,5),('carpet',60,0,9)]:
  imgs=[];assets={}
  for j in range(n):
   im=f'{cl}/{j}';imgs.append(im);y=int(j<32);pred=int(j>=nfn) if y else int(j-32<nfp);v=.8 if pred else .2;idx+=1
   assets[im]={'label':y,'size_wh':[4,4]};rows.append({'dataset':'visa','class_name':cl,'image':im,'size_wh':[4,4],'b1_map':'native.npz','b1_map_sha256':native_hash,'scores':{str(l):v for l in (3,6,9,12)},'rendered_map_sha256_le_float64':{str(l):digest for l in (3,6,9,12)}});prior.append({'dataset':'visa','image':im,'source':0,'threshold_mode':'own','label':y,'baseline_pred':pred})
  scope.append({'dataset':'visa','class_name':cl,'test':imgs,'expected_assets':assets})
 put(root/'research/outputs/context_mixture_pilot_v1/contract.json',{'scope':scope});put(ria/'seal.json',{'dummy':1});put(ria/'paired_changes.json',prior);put(ria/'image_evaluation_seal.json',{'files':{'paired_changes.json':m.sha(ria/'paired_changes.json')}});put(b1/'prediction_seal.json',{'dummy':1});put(out/'test_predictions.json',rows)
 old_image=[];old_pixel=[]
 rendered=m.score.render(d,(4,4));g=np.zeros((4,4),bool);g[:2,:2]=True
 for cl,n,nfn,nfp in [('candle',132,6,16),('pcb1',132,8,21),('capsule',55,4,5),('carpet',60,0,9)]:
  rs=[r for r in rows if r['class_name']==cl]; labs=np.array([int(j<32) for j in range(n)]);scores=np.array([r['scores']['12'] for r in rs]);pred=scores>.5
  old_image.append({'dataset':'visa','class_name':cl,'arm':0,'threshold':.5,'fp':int(((labs==0)&pred).sum()),'fn':int(((labs==1)&~pred).sum()),'fpr':float(((labs==0)&pred).sum()/(labs==0).sum()),'recall':float(((labs==1)&pred).sum()/(labs==1).sum()),'image_auroc':float(m.roc_auc_score(labs,scores)),'image_ap':float(m.average_precision_score(labs,scores))})
  yy=np.concatenate([g.ravel() if x else np.zeros(16,bool) for x in labs]);vv=np.tile(rendered.ravel(),n);ww=np.zeros(len(yy),np.float32);ww[yy]=1/(4*32)
  old_pixel.append({'dataset':'visa','class_name':cl,'arm':0,'regions':32,**m.exact(vv,yy,ww)})
 put(ria/'image_evaluation.json',{'summary':old_image});priorseal=m.read(ria/'image_evaluation_seal.json');priorseal['files']['image_evaluation.json']=m.sha(ria/'image_evaluation.json');put(ria/'image_evaluation_seal.json',priorseal)
 put(ria/'pixel_evaluation.json',{'results':old_pixel});put(ria/'pixel_evaluation_seal.json',{'prediction_seal_sha256':m.sha(ria/'seal.json'),'pixel_evaluation.json':m.sha(ria/'pixel_evaluation.json')})
 put(out/'prediction_seal.json',{'status':'B2_PREDICTIONS_SEALED_BEFORE_B2_GT_EVALUATION','test_count':379,'test_predictions_sha256':m.sha(out/'test_predictions.json'),'contract_sha256':m.sha(score_contract),'calibration_seal_sha256':m.sha(out/'calibration_seal.json'),'runtime_versions':{'numpy':np.__version__,'opencv':m.cv2.__version__,'scipy':m.score.scipy.__version__,'faiss':m.score.faiss.__version__}})
 c={'status':'B2_EVALUATION_CONTRACT_FROZEN','execution_permitted':True,'output_path':str(out),'cpu_threads':6,'wall_seconds_max':7200,'ram_bytes_max':17179869184,'output_bytes_max':12884901888,'evaluator_sha256':m.sha(m.__file__),'scorer_sha256':m.sha(m.score.__file__),'core_sha256':m.sha(m.score.core.__file__),'pixel_code_sha256':m.sha(inspect.getsourcefile(m.exact)),'gt_loader_sha256':m.sha(inspect.getsourcefile(m.load_gt)),'prediction_seal_sha256':m.sha(out/'prediction_seal.json'),'score_contract_path':str(score_contract),'b1_prediction_seal_sha256':m.sha(b1/'prediction_seal.json'),'ria_seal_sha256':m.sha(ria/'seal.json'),'scope_contract_sha256':m.sha(root/'research/outputs/context_mixture_pilot_v1/contract.json'),'ria_image_seal_sha256':m.sha(ria/'image_evaluation_seal.json'),'ria_pixel_seal_sha256':m.sha(ria/'pixel_evaluation_seal.json')}
 contract=base/'contract.json';put(contract,c);orig=(b1/'native.npz').read_bytes();(b1/'native.npz').write_bytes(orig+b'tamper')
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('tampered native map accepted')
 if opened:raise ValueError('opened GT before validation')
 (b1/'native.npz').write_bytes(orig);m.main(out,contract)
 image=m.read(out/'b2_image_evaluation.json')['results'];pixel=m.read(out/'b2_pixel_evaluation.json')['results']
 if len(image)!=16 or len(pixel)!=16 or sum(r['fn'] for r in image if r['layer']==12)!=18 or sum(r['fp'] for r in image if r['layer']==12)!=51:raise ValueError('synthetic metrics')
 before=m.sha(out/'b2_evaluation_seal.json');count=len(opened)
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('overwrite accepted')
 if before!=m.sha(out/'b2_evaluation_seal.json') or count!=len(opened):raise ValueError('repeat changed evidence')
 print('PASS B2 synthetic seal, GT order, image/pixel and no overwrite')
