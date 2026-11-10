"""Synthetic B3 seal ordering, identity, deterministic ranks and no-overwrite."""
import json,tempfile
from pathlib import Path
import numpy as np
from scripts.cross_layer_audit import b3_score as m

def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
with tempfile.TemporaryDirectory(prefix='b3_e2e_') as td:
 base=Path(td);m.B1=base/'b1';m.B2=base/'b2';m.A4=base/'a4.json';m.B1.mkdir();m.B2.mkdir();put(m.B1/'prediction_seal.json',{'dummy':1})
 z={'L3':np.array([[0.,1.],[.5,1.]],np.float64),'L6':np.array([[.5,1.],[.5,0.]],np.float64),'L9':np.array([[0.,.5],[1.,.5]],np.float64),'L12':np.array([[.5,1.],[0.,.5]],np.float64)}
 np.savez(m.B1/'native.npz',**z);np.savez(m.B2/'cal.npz',**z);native_sha=m.sha(m.B1/'native.npz');cal_sha=m.sha(m.B2/'cal.npz');rend={str(l):m.b2.map_hash(m.b2.render(z[f'L{l}'],(4,4))) for l in m.LAYERS}
 views=[];cal=[];tests=[];idx=0
 for ds,cl,n in [('visa','candle',132),('visa','pcb1',132),('mvtec_ad','capsule',55),('mvtec_ad','carpet',60)]:
  for j in range(32):views.append({'view':{'key':f'ref{idx}_{j}','dataset':ds,'class_name':cl,'image':f'{cl}/ref{j//8}','role':'reference','size_wh':[4,4]}})
  for j in range(20):
   key=f'cal{idx}_{j}';image=f'{cl}/cal{j}';views.append({'view':{'key':key,'dataset':ds,'class_name':cl,'image':image,'role':'calibration','size_wh':[4,4]}});cal.append({'key':key,'dataset':ds,'class_name':cl,'image':image,'map':'cal.npz','map_sha256':cal_sha})
  for j in range(n):
   key=f'test{idx}_{j}';image=f'{cl}/test{j}';views.append({'view':{'key':key,'dataset':ds,'class_name':cl,'image':image,'role':'test','size_wh':[4,4]}});tests.append({'key':key,'dataset':ds,'class_name':cl,'image':image,'size_wh':[4,4],'b1_map':'native.npz','b1_map_sha256':native_sha,'scores':{'12':.25},'rendered_map_sha256_le_float64':rend})
  idx+=1
 put(m.A4,{'records':views});put(m.B2/'calibration_predictions.json',cal);put(m.B2/'thresholds.json',{});put(m.B2/'calibration_seal.json',{'predictions_sha256':m.sha(m.B2/'calibration_predictions.json'),'thresholds_sha256':m.sha(m.B2/'thresholds.json'),'count':80});put(m.B2/'test_predictions.json',tests)
 put(m.B2/'prediction_seal.json',{'test_count':379,'test_predictions_sha256':m.sha(m.B2/'test_predictions.json'),'calibration_seal_sha256':m.sha(m.B2/'calibration_seal.json')});put(m.B2/'b2_evaluation_seal.json',{'status':'B2_EVALUATION_COMPLETE_REQUIRES_REVIEW','prediction_seal_sha256':m.sha(m.B2/'prediction_seal.json'),'files':{}})
 out=base/'out';c={'status':'B3_SCORE_CONTRACT_FROZEN','execution_permitted':True,'output_path':str(out),'layers':list(m.LAYERS),'arms':list(m.ARMS),'semantics':{'rank':'per-class layer empirical CDF over all normal calibration pixels, pixel-weighted','ties':'right-inclusive','calibration_self_included':True,'fusion':'equal weights after ECDF','storage':'little-endian float32 after float64 averaging','fusion_image_score':'mean top 1 percent of full-resolution fusion pixels','baseline':'original L12 native top1 percent with B2 L12 q95','threshold':'per-class arm linear q95 of same 20 calibration images'},'wall_seconds_max':7200,'ram_bytes_max':17179869184,'output_bytes_max':12884901888,'scorer_sha256':m.sha(m.__file__),'b2_score_sha256':m.sha(m.b2.__file__),'core_sha256':m.sha(m.b2.core.__file__),'manifest_sha256':m.sha(m.A4),'b1_prediction_seal_sha256':m.sha(m.B1/'prediction_seal.json'),'b2_prediction_seal_sha256':m.sha(m.B2/'prediction_seal.json'),'b2_evaluation_seal_sha256':m.sha(m.B2/'b2_evaluation_seal.json')}
 contract=base/'contract.json';put(contract,c);native_bytes=(m.B1/'native.npz').read_bytes();(m.B1/'native.npz').write_bytes(native_bytes+b'tamper')
 try:m.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('tampered native accepted')
 if not (out/'calibration_seal.json').exists() or (out/'prediction_seal.json').exists():raise ValueError('calibration ordering')
 # New output is a separate synthetic attempt, never a production retry.
 (m.B1/'native.npz').write_bytes(native_bytes);out2=base/'out2';c['output_path']=str(out2);put(contract,c);m.main(out2,contract)
 result=m.read(out2/'test_predictions.json');seal=m.read(out2/'prediction_seal.json')
 if len(result)!=379 or seal['count']!=379 or len(m.read(out2/'rank_banks.json'))!=16:raise ValueError('coverage')
 with np.load(out2/result[0]['map']) as q:
  if not all(q[a].dtype==np.float32 and np.all((q[a]>=0)&(q[a]<=1)) for a in m.ARMS):raise ValueError('map range/dtype')
 try:m.main(out2,contract)
 except RuntimeError:pass
 else:raise ValueError('overwrite allowed')
 print('PASS B3 synthetic calibration-first, map tamper and coverage')
