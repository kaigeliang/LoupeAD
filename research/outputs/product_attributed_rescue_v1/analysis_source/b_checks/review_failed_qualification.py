import subprocess,json,hashlib,pathlib,math
out=pathlib.Path('/tmp/cv-product-attribution-ab004')
script='''import json,pathlib,hashlib
r=pathlib.Path("/data/disk1/home/kgliang033/runs/product_attributed_rescue_v1_20261103")
files={}
for name in ["results/qualification.json","results/operations.jsonl","results/support_rules.json","results/qualification_selection.json","results/failure.txt","source/protocol.json","pipeline_status.json"]:
 p=r/name;data=p.read_bytes();files[name]={"sha256":hashlib.sha256(data).hexdigest(),"text":data.decode()}
source={n:hashlib.sha256((r/"source"/n).read_bytes()).hexdigest() for n in ["product_attributed_rescue.py","evaluate_product_attribution.py"]}
print(json.dumps({"run":str(r),"files":files,"source_sha256":source,"prediction_seal_exists":(r/"results/prediction_seal.json").exists(),"evaluation_exists":(r/"results/evaluation").exists(),"maps_count":len(list((r/"results/maps").glob("*.npz"))),"gradient_count":len(list((r/"results/gradients").glob("*.npz")))}))
'''
r=subprocess.run(['ssh','kliang-server','python3','-'],input=script,text=True,capture_output=True,check=True,timeout=40)
raw=json.loads(r.stdout);(out/'failed_qualification_inputs.json').write_text(json.dumps(raw,indent=2,sort_keys=True)+'\n')
f=raw['files'];load=lambda n:json.loads(f[n]['text']);p=load('source/protocol.json');q=load('results/qualification.json');ledger=[json.loads(x) for x in f['results/operations.jsonl']['text'].splitlines()]
assert raw['source_sha256']['product_attributed_rescue.py']==p['runner_sha256']
assert raw['source_sha256']['evaluate_product_attribution.py']==p['evaluator_sha256']
assert not raw['prediction_seal_exists'] and not raw['evaluation_exists'] and raw['maps_count']==raw['gradient_count']==0
counts={'forward':0,'backward':0};checks=6
for item in ledger:
 counts[item['kind']]+=1;assert item['counts']==counts;checks+=1
assert counts==q['counts']=={'forward':40,'backward':4};assert len(q['rows'])==4
rows=[];passed=0
for rec in q['rows']:
 assert rec['identity']==rec['score'] and rec['feature_parity']<=2e-5
 for direction in rec['directions']:
  errors=[]
  for t in direction['checks']:
   fd=(t['values'][1]-t['values'][0])/(2*t['eps']);assert fd==t['observed'];checks+=1
   good=abs(fd-t['expected'])<=p['fd_atol']+p['fd_rtol']*abs(t['expected']);assert good==t['passed'];checks+=1
   errors.append(abs(fd-t['expected'])/abs(t['expected']))
  passed+=direction['checks'][-1]['passed'];assert errors[1]<errors[0]
  large=direction['checks'][0]
  rows.append({'image':rec['image'],'region':direction['region'],'relative_error_large_h':errors[0],'relative_error_small_h':errors[1],'absolute_error_ratio_small_over_large':errors[1]/errors[0],'direction_L2':direction['direction_L2'],'actual_L2_large_h':large['eps']*direction['direction_L2'],'large_h_predicted_score_change':large['eps']*large['expected'],'baseline_score':rec['score'],'negative_linear_prediction':rec['score']-large['eps']*large['expected']})
assert passed==q['passed_directions']==2 and q['status']=='STOP_QUALIFICATION';checks+=3
report={'status':'VERIFIED_STOP_QUALIFICATION','task':'AB-004','reviewer':'B independent CPU arithmetic/source review','checks':checks,'source_sha256':raw['source_sha256'],'input_sha256':{n:x['sha256'] for n,x in f.items()},'operation_counts':counts,'small_h_pass':passed,'directions':8,'all_eight_errors_decrease_when_h_halved':True,'rows':rows,'new_forward_or_VJP':0,'GT_masks_decoded':0,'main_prediction_files':0,'main_evaluation':'NOT_RUN','conclusion':['Frozen qualification genuinely failed 2/8 versus required7/8; no detector efficacy result exists.','The raw RGB chain rule g/std and perturbation x+h*d/std are correct in reviewed source; saved identity repetitions are exactly equal and feature differences at most1.1920928955078125e-7.','RMS-one directions have L2 about800-950. For some directions the first-order negative-step score would be negative although the score is nonnegative, showing these steps cannot be treated as infinitesimal linear response.','Smaller-step error decreases on all eight directions, consistent with finite-step nonlinearity, but does not uniquely prove the internal cause or validate gradients outside this sampled qualification.'],'permitted_numerical_revision':{'condition':'New pinned protocol/run preserving this STOP and source bytes; one retry only, no automatic further step search.','change':'Normalize finite-difference qualification directions to L2=1 instead of RMS=1; same h, AD tolerance and main algorithm. This materially reduces effective RGB perturbation by about800-950 and must be declared as a qualification protocol change.','scope':'No calibration fitting, GT-driven parameter selection, model or threshold change.','aggregate_budget':{'failed_attempt_operations':44,'new_qualification_operations':44,'main_operations':1176,'total':1264,'cap':1280}},'limitations':['Only saved scalar FD values, counts and source identities were independently checked here; qualification signed-gradient tensors were not saved, so gradients were not independently re-derived.','No proof of true task semantics or detector performance follows from this numeric diagnosis.']}
(out/'failed_qualification_review.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
print(json.dumps({'status':report['status'],'checks':checks,'source':raw['source_sha256'],'small_h_pass':passed,'relative_error_range':[min(x['relative_error_small_h'] for x in rows),max(x['relative_error_small_h'] for x in rows)],'expected_derivative_range':[min(z['checks'][0]['expected'] for r in q['rows'] for z in r['directions']),max(z['checks'][0]['expected'] for r in q['rows'] for z in r['directions'])],'receipt_sha256':hashlib.sha256((out/'failed_qualification_review.json').read_bytes()).hexdigest()},indent=2))
