import tempfile,pathlib,sys,importlib.util,json,hashlib,numpy as np,io,contextlib
base=pathlib.Path('/Users/kaigeliang/course/y3/cv/project/product-attributed-rescue/scripts/research');sys.path.insert(0,str(base))
def mod(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
au=mod('independent','/tmp/cv-product-attribution-ab004/audit_product_attribution.py');ev=mod('frozen_evaluator',base/'evaluate_product_attribution.py');sha=au.sha;write=au.save
with tempfile.TemporaryDirectory(prefix='synthetic-',dir='/tmp/cv-product-attribution-ab004') as temporary:
 root=pathlib.Path(temporary);run=root/'results';parent=root/'parent';spatial=root/'spatial'
 for d in [run/'maps',run/'gradients',parent/'predictions',spatial/'arrays']:d.mkdir(parents=True)
 pred=[];meta=[];thresholds=[];spatialhash={};a=au.Audit(120)
 for ci,cls in enumerate(au.CLASSES):
  sources=[]
  for role,y,count in [('cal',0,20),('query',0,32),('query',1,32)]:
   for i in range(count):
    id=f'{cls}/{role}_{y}_{i:03}.JPG';sources.append((id,role,y,i))
    if role=='query':
     key=cls+('_A_' if y else '_N_')+pathlib.Path(id).stem;fraction=np.array([[.25,0],[0,1.]]) if y else np.zeros((2,2));path=spatial/'arrays'/f'{key}.npz';np.savez(path,**{f'gt_fraction_{s}':fraction for s in au.SEEDS});spatialhash[f'arrays/{key}.npz']=sha(path)
  for seed in au.SEEDS:
   cal=[]
   for id,role,y,i in sources:
    peak=.1+.005*i if role=='cal' else .1+.01*((i+3*seed+ci)%20);raw=np.array([[peak,.3*peak],[.6*peak,.9*peak]])
    mask=np.zeros((28,28),bool);mask[14:]=True;mass=np.ones((2,28,28));mass[0,14:]=1+i%4;mass[1,:14]=1+(i+seed)%3
    maps,ix,diag=au.maps_from_mass(raw,np.ones(4,bool),mask,mass,a,'fixture')
    official=.2+.01*i if role=='cal' else .24+.01*((i+7*y+seed)%22)
    name=hashlib.sha256((id+str(seed)).encode()).hexdigest()[:16]+'.npz';file=run/'maps'/name;gf=run/'gradients'/name
    np.savez(file,maps=maps,keep=np.ones(4,bool),mask=mask,indices=ix);np.savez(gf,mass=mass)
    r=dict(id=id,image=id,class_name=cls,seed=seed,role=role,official_score=official,scores=maps.reshape(8,-1).max(1).tolist(),file='maps/'+name,sha256=sha(file),gradient_file='gradients/'+name,gradient_sha256=sha(gf));pred.append(r);meta.append(dict(id=id,image=id,class_name=cls,seed=seed,role=role,label=y))
    if role=='cal':cal.append(r)
   values=np.max([r['scores'] for r in cal],axis=0);values[-1]=values[0]
   thresholds.append(dict(class_name=cls,seed=seed,cal_ids=[r['id'] for r in cal],official=au.q95([r['official_score'] for r in cal]),rescue=dict(zip(au.ARMS,values.tolist()))))
 write(parent/'predictions/manifest.json',meta);write(spatial/'receipt.json',dict(output_sha256=spatialhash));write(run/'predictions.json',pred);write(run/'thresholds.json',thresholds);write(run/'qualification.json',dict(status='PASS'));write(run/'support_rules.json',{})
 ledger=[dict(kind='forward') for _ in range(208)]+[dict(kind='backward') for _ in range(1012)];(run/'operations.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in ledger))
 p=dict(status='FROZEN',arms=au.ARMS,classes=au.CLASSES,seeds=au.SEEDS,source_run=str(parent),spatial_run=str(spatial),parent_sha256={'predictions/manifest.json':sha(parent/'predictions/manifest.json')},spatial_receipt_sha256=sha(spatial/'receipt.json'),runner_sha256=sha(base/'product_attributed_rescue.py'),evaluator_sha256=sha(base/'evaluate_product_attribution.py'),planned_forward=208,planned_backward=1012)
 write(root/'protocol.json',p);write(run/'prediction_seal.json',dict(status='SEALED_BEFORE_LABEL_EVALUATION',runner_sha256=p['runner_sha256'],GT_decodes=0,training_updates=0,protocol_sha256=sha(root/'protocol.json'),counts=dict(forward=208,backward=1012),operations_sha256=sha(run/'operations.jsonl'),**{name+'_sha256':sha(run/(name+'.json')) for name in ['predictions','thresholds','support_rules','qualification']}))
 with contextlib.redirect_stdout(io.StringIO()):ev.evaluate(root/'protocol.json',run)
 a=au.Audit(120);result=au.audit_metrics(p,run,pred,{(m['id'],m['seed']):m for m in meta},thresholds,a);a.final_hashes()
 print(json.dumps(dict(status='PASS',checks=a.checks,numeric_comparisons=a.numeric_comparisons,error_families=a.errors,synthetic_sources=168,maps=504,decisions=3456,real_RGB_GT_model_access=False)))
