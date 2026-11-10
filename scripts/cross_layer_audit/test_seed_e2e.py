"""Synthetic seed scorer: test calibration-first, coverage, SHA and no overwrite."""
import json,tempfile
from pathlib import Path
import numpy as np
from scripts.cross_layer_audit import seed_score as s

def put(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
with tempfile.TemporaryDirectory(prefix='seed_score_test_') as td:
 base=Path(td);s.ROOT=base/'root';s.REF=base/'ref';s.REF.mkdir();s.RIA=base/'ria';s.RIA.mkdir();s.B2=base/'b2';s.B2.mkdir();s.A4=base/'a4'/'manifest.json';s.A4.parent.mkdir()
 f=np.ones((4,384),np.float32);f[1,0]=2;f[2,1]=2;f[3,2]=2;keep=np.ones((2,2),bool)
 np.savez(base/'a4.npz',L9=f,L12=f);ah=s.sha(base/'a4.npz');np.savez(s.RIA/'map.npz',keep=keep);rh=s.sha(s.RIA/'map.npz')
 idx=s.core.bank([f]*32);d=s.core.distances(idx,f,(2,2),keep);np.savez(s.B2/'map.npz',keep=keep,L9=d,L12=d);bh=s.sha(s.B2/'map.npz')
 pre=[];refs=[];a4=[];old=[];b2cal=[];ledger=[];counter=0
 for ds,cl,n in [('visa','candle',132),('visa','pcb1',132),('mvtec_ad','capsule',55),('mvtec_ad','carpet',60)]:
  for source in range(4):
   for angle in range(0,360,45):
    key=f'a4ref{counter}';counter+=1;v={'key':key,'dataset':ds,'class_name':cl,'image':f'{cl}/old{source}','angle':angle,'role':'reference','grid':[2,2],'size_wh':[4,4]};a4.append({'view':v,'path':str(base/'a4.npz'),'feature_sha256':ah})
  for role,count in [('calibration',20),('test',n)]:
   for j in range(count):
    key=f'{ds}-{cl}-{role}-{j}';im=f'{cl}/{role}{j}';v={'key':key,'dataset':ds,'class_name':cl,'image':im,'role':role,'grid':[2,2],'size_wh':[4,4]};a4.append({'view':v,'path':str(base/'a4.npz'),'feature_sha256':ah});old.append({'dataset':ds,'class_name':cl,'image':im,'role':role,'map':'map.npz','map_sha256':rh})
    if role=='calibration':b2cal.append({'dataset':ds,'class_name':cl,'image':im,'map':'map.npz','map_sha256':bh,'scores':{'9':s.core.top1(d),'12':s.core.top1(d)}})
  for seed in (1,2):
   for source in range(4):
    for angle in range(0,360,45):
     key=f'{ds}-{cl}-{seed}-{source}-{angle}';v={'key':key,'dataset':ds,'class_name':cl,'seed':seed,'image':f'{cl}/new{seed}_{source}','angle':angle,'grid':[2,2]};pre.append(v);path=s.REF/(key+'.npz');np.savez(path,L9=f,L12=f);hh=s.sha(path);refs.append({'view':v,'path':str(path),'feature_sha256':hh});ledger.append({'key':key,'status':'COMMITTED','sha256':hh})
 for i in range(4):ledger.append({'key':f'qual{i}','status':'COMMITTED','sha256':'x'})
 put(s.A4,{'records':a4});put(s.A4.parent/'extraction_seal.json',{'feature_manifest_sha256':s.sha(s.A4)});prepath=s.ROOT/'research/outputs/cross_layer_seed_stability_v1/reference_preflight.json';put(prepath,{'views':pre});put(s.REF/'ledger.json',{'identity':'contract','rows':ledger});put(s.REF/'reference_feature_manifest.json',{'records':refs});put(s.REF/'qualification_seal.json',{'status':'PASS'});put(s.REF/'extraction_seal.json',{'status':'REFERENCE_EXTRACTION_REQUIRES_INDEPENDENT_AUDIT','forward_calls':260,'ledger_sha256':s.sha(s.REF/'ledger.json'),'manifest_sha256':s.sha(s.REF/'reference_feature_manifest.json'),'qualification_seal_sha256':s.sha(s.REF/'qualification_seal.json')})
 put(s.RIA/'predictions.json',old);put(s.RIA/'seal.json',{'status':'PREDICTIONS_SEALED','files':{'predictions.json':s.sha(s.RIA/'predictions.json')}});put(s.B2/'calibration_predictions.json',b2cal);put(s.B2/'calibration_seal.json',{'predictions_sha256':s.sha(s.B2/'calibration_predictions.json')});put(s.B2/'prediction_seal.json',{'calibration_seal_sha256':s.sha(s.B2/'calibration_seal.json')})
 out=base/'out';c={'status':'SEED_SCORE_AUTHORIZED','execution_permitted':True,'output_path':str(out),'seeds':[1,2],'layers':[9,12],'max_seconds':7200,'max_ram_gib':16,'max_disk_gib':2,'scorer_sha256':s.sha(s.__file__),'core_sha256':s.sha(s.core.__file__),'b1_scorer_sha256':s.sha(s.b1.__file__),'a4_manifest_sha256':s.sha(s.A4),'a4_seal_sha256':s.sha(s.A4.parent/'extraction_seal.json'),'reference_seal_sha256':s.sha(s.REF/'extraction_seal.json'),'ria_seal_sha256':s.sha(s.RIA/'seal.json'),'b2_prediction_seal_sha256':s.sha(s.B2/'prediction_seal.json'),'preflight_sha256':s.sha(prepath),'extraction_contract_sha256':'contract'};contract=base/'contract.json';put(contract,c)
 # Tampering is refused before any output is made.
 original=(s.REF/'ledger.json').read_bytes();(s.REF/'ledger.json').write_bytes(original+b'tamper')
 try:s.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('tampered ledger accepted')
 if out.exists():raise ValueError('output created before source check')
 (s.REF/'ledger.json').write_bytes(original);s.main(out,contract)
 seal=s.read(out/'prediction_seal.json');assert seal['test_records']==758 and len(s.read(out/'calibration_predictions.json'))==160
 try:s.main(out,contract)
 except RuntimeError:pass
 else:raise ValueError('output overwritten')
 print('PASS synthetic seed scoring seal and coverage')
