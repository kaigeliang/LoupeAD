"""Independent AB-010 CPU result audit. No imports of production algorithms.

Run only after A reports sealed prediction/evaluation completion. Reads frozen
weights as plain tensors; never instantiates an encoder/adapter model or uses GPU.
"""
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse, csv, gzip, hashlib, json, math, sys, time, traceback
from pathlib import Path
import numpy as np
from scipy.special import erf
from scipy.spatial.distance import cdist

CLASSES=('capsules','cashew')
CONDS=('clean','dim','bright','rotate_plus','rotate_minus','blur','combined')
TRAIN=('ordinary','protected','shuffled','synthetic')
ARMS=('official','raw_max','raw_two_layer','rotation_map_mean','rotation_score_mean')+tuple(a+'_'+r for a in TRAIN for r in ('top','max'))
SPLITS={'train':8,'validation':4,'heldout':4,'sham':1}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(4<<20),b''):h.update(x)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,x):
    with Path(path).open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def adapt(x,state):
    x=np.asarray(x,dtype=np.float64)
    h=x@state['down.weight'].T
    h=h*.5*(1+erf(h/math.sqrt(2)))
    return normalize(x+h@state['up.weight'].T)
def nearest(q,b,chunk=32):
    q=np.asarray(q,np.float64);b=np.asarray(b,np.float64)
    return np.concatenate([cdist(q[i:i+chunk],b,'sqeuclidean').min(1)*.5 for i in range(0,len(q),chunk)])
def top(v):
    v=np.asarray(v,np.float64).ravel();n=max(1,len(v)//100)
    return float(sum(sorted(v.tolist())[-n:])/n)
def quant(v,q):
    v=sorted(map(float,v));p=(len(v)-1)*q;i=math.floor(p);f=p-i
    return v[i]+f*(v[min(i+1,len(v)-1)]-v[i])
def official_mask(raw,hw):
    # Independent transcription of pinned official PCA, including its N x 1 morphology.
    import cv2
    from sklearn.decomposition import PCA
    np.random.seed(0)
    pc=PCA(n_components=1,svd_solver='randomized').fit_transform(raw.astype(np.float32))
    m=pc>10;gh,gw=map(int,hw)
    center=m.reshape(gh,gw)[int(gh*.2):int(gh*.8),int(gw*.2):int(gw*.8)]
    if center.sum()<=center.size*.35:m=-pc>10
    kernel=np.ones((3,3),np.uint8)
    m=cv2.dilate(m.astype(np.uint8),kernel)
    return cv2.morphologyEx(m,cv2.MORPH_CLOSE,kernel).astype(bool).ravel()
def auc(labels,scores):
    labels=np.asarray(labels);scores=np.asarray(scores)
    d=scores[labels==1,None]-scores[labels==0][None,:]
    return float(((d>0).sum()+.5*(d==0).sum())/d.size)
def roc(labels,scores):
    labels=np.asarray(labels);scores=np.asarray(scores)
    vals=sorted(set(map(float,scores)),reverse=True)
    return ([0.]+[float((scores[labels==0]>=v).mean()) for v in vals],
            [0.]+[float((scores[labels==1]>=v).mean()) for v in vals],[None]+vals)

class Audit:
    def __init__(self,output,seconds):
        self.out=Path(output);self.out.mkdir(parents=True,exist_ok=False)
        self.start=time.monotonic();self.seconds=seconds;self.checks=0;self.values=0
        self.max_error={};self.bound={};self.distance_samples=[]
    def check(self,v,msg):
        self.checks+=1
        if time.monotonic()-self.start>self.seconds:raise TimeoutError('audit CPU budget')
        if not bool(v):raise AssertionError(msg)
    def eq(self,a,b,msg):self.check(a==b,msg)
    def close(self,a,b,msg,tol=1e-12,kind='scalar'):
        a=np.asarray(a);b=np.asarray(b);self.check(a.shape==b.shape,msg+' shape')
        self.check(np.isfinite(a).all() and np.isfinite(b).all(),msg+' finite')
        error=float(np.max(abs(a-b))) if a.size else 0.
        self.values+=a.size;self.max_error[kind]=max(self.max_error.get(kind,0.),error)
        self.check(error<=tol,msg+' numerical '+str(error))
    def bind(self,path,h=None):
        path=Path(path).resolve();actual=sha(path)
        if h is not None:self.eq(actual,h,'hash '+str(path))
        if str(path) in self.bound:self.eq(actual,self.bound[str(path)],'stable input '+str(path))
        self.bound[str(path)]=actual;return path
    def finish(self,extra):
        for f,h in self.bound.items():self.eq(sha(f),h,'end rehash '+f)
        limits=['No independent optimizer replay; source/plan/logs/endpoint lineage only.',
                'Historically exposed K4/seed0 development protocol; no independent generalization claim.']
        if extra.get('audit_mode')=='PROXY_STOP':
            limits += ['Prediction/metric audit branch is prepared but NOT_RUN; no query array or GT grid loaded.',
                       'Stopped producer sealed proxy manifest identities but not individual proxy blob SHA; audit-start/end hashes establish observed stability only.',
                       'Checkpoint tensors and training/proxy JSON are bound by the original training seal.']
        else:
            limits += ['All saved map scores/decisions replayed; full-bank distances use predefined sampled tokens.',
                       'GT fractions are reused from pinned old evaluation, not new native-mask decoding.',
                       'PCA and OpenCV primitives shared with official definition; no producer imports.']
        receipt=dict(status='PASS',checks=self.checks,numeric_values=self.values,max_error=self.max_error,
            seconds=time.monotonic()-self.start,input_files=len(self.bound),input_sha256=self.bound,
            auditor_sha256=sha(__file__),new_encoder_forwards=0,new_GT_decodes=0,GPU_calls=0,
            limits=limits,**extra)
        write(self.out/'receipt.json',receipt);print(json.dumps({k:receipt[k] for k in ('status','checks','numeric_values','max_error','seconds','input_files')}),flush=True)

def verify(root,a):
    root=Path(root);run=root/'attempt01';p=read(a.bind(root/'protocol.json'))
    a.eq(p['status'],'FROZEN','frozen');a.eq(p['arms'],list(ARMS),'arms');a.eq(p['classes'],list(CLASSES),'classes')
    a.eq((p['seed'],p['rank'],p['updates']),(0,8,600),'frozen setting')
    seal=read(a.bind(run/'prediction_seal.json'));a.eq(seal['status'],'SEALED_PRE_GT','seal');a.eq(seal['GT_decodes'],0,'GT seal')
    a.bind(root/'protocol.json',seal['protocol_sha256']);contract=read(a.bind(root/'contract.json',seal['contract_sha256']))
    for f,h in contract['files'].items():a.bind(root/f,h)
    for f,h in seal['files'].items():a.bind(run/f,h)
    for f,h in seal['bindings'].items():a.bind(f,h)
    parent=Path(p['parent']);old=Path(p['acquisition'])
    for f,h in p['parent_sha256'].items():a.bind(parent/f,h)
    for f,h in p['acquisition_sha256'].items():a.bind(old/f,h)
    arrays=read(run/'array_manifest.json');a.eq(len(arrays),2008,'136proxy+1872observation arrays')
    a.eq(len({r['file'] for r in arrays}),len(arrays),'unique arrays')
    hashes={r['file']:r['sha256'] for r in arrays}
    for r in arrays:a.bind(run/r['file'],r['sha256'])
    trseal=read(run/'training_seal.json');a.eq(trseal['status'],'FROZEN_BEFORE_QUERY','training seal')
    for f in ('training','proxy_metrics','proxy_manifest'):a.bind(run/(f+'.json'),trseal[f+'_sha256'])
    a.eq(trseal['forwards'],396,'prequery forward count')
    co=read(parent/'cohort.json');src={r['id']:r for r in co['samples']};a.eq(len(src),168,'source count')
    for r in src.values():a.eq(r['image'],r['id'],'image/id domain')
    refs={c:co['references'][c]['0'] for c in CLASSES}
    for c in CLASSES:
        a.eq(len(set(refs[c])),4,'K4');a.check(set(refs[c]).isdisjoint(src),'refs not cal/query')
        for role,y,n in (('cal',0,20),('query',0,32),('query',1,32)):
            a.eq(sum(r['class_name']==c and r['role']==role and r['label']==y for r in src.values()),n,'cohort stratum')
    records=read(run/'predictions.json');expected={(i,c) for i,r in src.items() for c in (('clean',) if r['role']=='cal' else CONDS)}
    a.eq(len(records),936,'record count');a.eq(len({(r['id'],r['condition']) for r in records}),936,'record unique')
    a.eq({(r['id'],r['condition']) for r in records},expected,'complete observations')
    for r in records:
        a.eq((r['role'],r['class_name']),(src[r['id']]['role'],src[r['id']]['class_name']),'record metadata')
        a.eq(r['sha256'],hashes[r['file']],'map binding');a.eq(r['feature_sha256'],hashes[r['feature_file']],'feature binding')
        a.eq(len(r['scores']),13,'score arms')
    oldrec={(r['id'],r['condition']):r for r in read(old/'predictions.json')}
    oldeval=read(old/'evaluation/receipt.json')
    for r in records:
        oldr=oldrec[r['id'],r['condition']];a.bind(old/oldr['file'],oldr['sha256'])
        if r['role']=='query':
            f='masks/'+Path(oldr['file']).name;a.bind(old/'evaluation'/f,oldeval['outputs'][f])
    evaluation=read(a.bind(run/'evaluation/receipt.json'));a.eq(evaluation['status'],'COMPLETE','completed evaluation')
    a.bind(run/'prediction_seal.json',evaluation['seal_sha256'])
    for f,h in evaluation['outputs'].items():a.bind(run/'evaluation'/f,h)
    training=read(run/'training.json');a.eq(len(training),8,'8 checkpoints')
    a.eq({(r['class_name'],r['arm']) for r in training},{(c,t) for c in CLASSES for t in TRAIN},'training coverage')
    import torch
    torch.set_num_threads(2)
    states={}
    for r in training:
        path=a.bind(run/r['checkpoint'],r['sha256']);ck=torch.load(path,map_location='cpu',weights_only=True)
        a.eq(ck['updates'],600,'checkpoint update count');a.eq(r['history'][-1]['step'],599,'last step')
        a.eq([x['step'] for x in r['history']],[0,100,200,300,400,500,599],'logged steps')
        states[r['class_name'],r['arm']]={k:v.detach().numpy().astype(np.float64) for k,v in ck['adapter'].items()}
        a.eq(set(states[r['class_name'],r['arm']]),{'down.weight','up.weight'},'state names')
        a.eq(states[r['class_name'],r['arm']]['down.weight'].shape,(8,384),'down shape')
        a.eq(states[r['class_name'],r['arm']]['up.weight'].shape,(384,8),'up shape')
        for h in r['history']:
            total=h['inv']+.1*h['tail']+h['anchor']
            if r['arm'] in ('protected','shuffled'):total+=h['preserve']
            if r['arm']=='synthetic':total+=.1*h['classification']
            a.close(total,h['total'],'loss arithmetic',3e-6,'logged_losses')
    for c in CLASSES:
        rr=[r for r in training if r['class_name']==c]
        for r in rr[1:]:
            for k in ('inv','anchor','tail'):a.close(r['history'][0][k],rr[0]['history'][0][k],'initial shared base loss',0)
    ledger=[json.loads(x) for x in (run/'forwards.jsonl').read_text().splitlines()]
    a.eq(len(ledger),1164,'forward ledger');a.eq([r['n'] for r in ledger],list(range(1,1165)),'forward sequence')
    a.eq(seal['forwards'],1164,'sealed forwards');a.eq(seal['updates'],4800,'sealed updates')
    a.check(seal['seconds']<p['wall_seconds'] and seal['peak_allocated_bytes']<p['gpu_bytes'],'cost caps')
    return dict(root=root,run=run,p=p,seal=seal,src=src,refs=refs,records=records,parent=parent,old=old,oldrec=oldrec,states=states,ledger=ledger)

def verify_stop(root,a):
    """A failed pre-query run has no prediction seal; do not fabricate one."""
    root=Path(root);run=root/'attempt01';p=read(a.bind(root/'protocol.json'))
    a.eq(p['status'],'FROZEN','frozen');a.eq(p['arms'],list(ARMS),'arms');a.eq(p['classes'],list(CLASSES),'classes')
    a.eq((p['seed'],p['rank'],p['updates']),(0,8,600),'frozen setting')
    contract=read(a.bind(root/'contract.json'))
    for f,h in contract['files'].items():a.bind(root/f,h)
    for f in ('prediction_seal.json','predictions.json','thresholds.json','array_manifest.json','evaluation','features','maps'):
        a.check(not(run/f).exists(),'prequery output absent '+f)
    failure=read(a.bind(root/'failure.json'))
    a.check('protected proxy collapse; stop before queries' in failure['error'],'expected frozen gate failure')
    status=read(a.bind(root/'pipeline_status.json'));a.eq(status['status'],'STOPPED','pipeline stopped')
    parent=Path(p['parent']);old=Path(p['acquisition'])
    for f,h in p['parent_sha256'].items():a.bind(parent/f,h)
    for f,h in p['acquisition_sha256'].items():a.bind(old/f,h)
    pp=read(parent/'protocol.json');asset=Path(pp['asset_root'])
    for f,h in pp['asset_sha256'].items():a.bind(asset/f,h)
    co=read(parent/'cohort.json');src={r['id']:r for r in co['samples']};a.eq(len(src),168,'source count')
    refs={c:co['references'][c]['0'] for c in CLASSES}
    for c in CLASSES:
        a.eq(len(set(refs[c])),4,'K4');a.check(set(refs[c]).isdisjoint(src),'reference/cal/query disjoint')
        for name in refs[c]:a.bind(Path(p['data_root'])/name,co['identities'][name]['sha256'])
        for role,y,n in (('cal',0,20),('query',0,32),('query',1,32)):
            a.eq(sum(r['class_name']==c and r['role']==role and r['label']==y for r in src.values()),n,'cohort stratum')
    qual=read(a.bind(run/'qualification.json'));a.eq(qual['status'],'PASS','reported feature parity')
    expected_qual=[i for c in CLASSES for i in sorted(i for i,r in src.items() if r['class_name']==c and r['role']=='cal')[:2]]
    a.eq([r['id'] for r in qual['checks']],expected_qual,'qualification fixed normal IDs')
    for r in qual['checks']:
        a.check(np.isfinite(r['error']) and 0<=r['error']<=2e-5,'reported parity tolerance')
        a.bind(Path(p['data_root'])/r['id'],co['identities'][r['id']]['sha256'])
    trseal=read(a.bind(run/'training_seal.json'));a.eq(trseal['status'],'PROXY_COLLAPSE_STOP','training stop seal')
    for f in ('training','proxy_metrics','proxy_manifest'):a.bind(run/(f+'.json'),trseal[f+'_sha256'])
    a.eq(trseal['forwards'],396,'all396prequery forwards');a.check(trseal['seconds']<p['wall_seconds'],'wall cap')
    manifest=read(run/'proxy_manifest.json');a.eq(len(manifest),136,'proxy count')
    a.eq(set(run.glob('proxies/*.npz')),{run/r['file'] for r in manifest},'exact proxy blob inventory')
    # These blobs lack a producer-sealed hash on this stopped path. Record that limit.
    for r in manifest:a.bind(run/r['file'])
    training=read(run/'training.json');a.eq(len(training),8,'checkpoints')
    a.eq({(r['class_name'],r['arm']) for r in training},{(c,t) for c in CLASSES for t in TRAIN},'training coverage')
    a.eq(set(run.glob('checkpoints/*.pt')),{run/r['checkpoint'] for r in training},'exact checkpoint inventory')
    import torch
    torch.set_num_threads(2);states={}
    for r in training:
        path=a.bind(run/r['checkpoint'],r['sha256']);ck=torch.load(path,map_location='cpu',weights_only=True)
        a.eq(ck['updates'],600,'checkpoint update metadata');a.eq([h['step'] for h in r['history']],[0,100,200,300,400,500,599],'logged steps')
        states[r['class_name'],r['arm']]={k:v.detach().numpy().astype(np.float64) for k,v in ck['adapter'].items()}
        st=states[r['class_name'],r['arm']];a.eq(set(st),{'down.weight','up.weight'},'weights names')
        a.eq(st['down.weight'].shape,(8,384),'down rank');a.eq(st['up.weight'].shape,(384,8),'up rank')
        a.check(all(np.isfinite(v).all() for v in st.values()),'finite checkpoint')
        a.eq(ck['head'] is None,r['arm']!='synthetic','classification head only control')
        for h in r['history']:
            v=h['inv']+.1*h['tail']+h['anchor']
            if r['arm'] in ('protected','shuffled'):v+=h['preserve']
            if r['arm']=='synthetic':v+=.1*h['classification']
            a.close(v,h['total'],'logged objective arithmetic',3e-6,'logged_losses')
    for c in CLASSES:
        rr=[r for r in training if r['class_name']==c]
        for r in rr[1:]:
            for k in ('inv','anchor','tail'):a.close(r['history'][0][k],rr[0]['history'][0][k],'initial shared base loss',0)
    ledger=[json.loads(x) for x in a.bind(run/'forwards.jsonl').read_text().splitlines()]
    a.eq(len(ledger),396,'stopped forward count');a.eq([r['n'] for r in ledger],list(range(1,397)),'forward IDs')
    return dict(root=root,run=run,p=p,seal=trseal,src=src,refs=refs,records=[],parent=parent,old=old,
                oldrec={},states=states,ledger=ledger,stop_mode=True,qualification_report=qual)

def audit_proxies(ctx,a):
    run,p,parent=ctx['run'],ctx['p'],ctx['parent'];manifest=read(run/'proxy_manifest.json')
    a.eq(len(manifest),136,'proxy count')
    expected={(c,s,split,j) for c in CLASSES for s in range(4) for split,n in SPLITS.items() for j in range(n)}
    a.eq({(r['class_name'],r['source_index'],r['split'],r['j']) for r in manifest},expected,'proxy exact identities')
    fm={r['file']:r['sha256'] for r in read(parent/'feature_manifest.json')}
    bm={r['class_name']:r for r in read(parent/'bank_manifest.json') if r['seed']==0}
    banks={};small={};owner=np.repeat(np.arange(4),256);clean={};proxy={};expected_reasons=[];identity=[]
    for c in CLASSES:
        for i in sorted(i for i,r in ctx['src'].items() if r['class_name']==c and r['role']=='cal')[:2]:expected_reasons.append('qualification|'+i)
    for ci,c in enumerate(CLASSES):
        br=bm[c];a.bind(parent/br['file'],br['sha256']);banks[c]=load(parent/br['file'])
        a.eq([(r['image'],r['angle']) for r in br['blocks']],[(i,d) for i in ctx['refs'][c] for d in range(0,360,45)],'reference block order')
        all_deep=[];all_mid=[];parts_small=[]
        for si,s in enumerate(ctx['refs'][c]):
            pieces=[]
            for b in br['blocks']:
                if b['image']!=s:continue
                a.bind(parent/b['feature_file'],fm[b['feature_file']]);z=load(parent/b['feature_file'])
                pieces.append(z['deep']);all_deep.append(z['deep']);all_mid.append(z['mid'])
                if b['angle']==0:clean[c,si]=z['deep']
            z=np.concatenate(pieces);parts_small.append(z[np.linspace(0,len(z)-1,256,dtype=int)])
        a.close(banks[c]['deep'],np.concatenate(all_deep),'bank deep exact',0,'bank_identity')
        a.close(banks[c]['mid'],np.concatenate(all_mid),'bank mid exact',0,'bank_identity')
        small[c]=np.concatenate(parts_small).astype(np.float64)
        for r in [r for r in manifest if r['class_name']==c]:
            si,split,j=r['source_index'],r['split'],r['j'];s=ctx['refs'][c][si]
            a.eq(r['source'],s,'proxy source');a.eq(r['seed'],20261104+ci*100000+si*1000+{'train':0,'validation':100,'heldout':200,'sham':300}[split]+j,'proxy RNG')
            a.eq(r['transform'],p['train_transforms'][j%8],'same frozen transform')
            z=load(run/r['file']);data=z['data'];a.eq(data.shape,(4,int(np.prod(z['grid_hw'])),384),'proxy shape')
            a.close(data[0],clean[c,si],'original clean teacher cache',0,'teacher_identity')
            gh,gw=map(int,z['grid_hw']);y,x=r['edit']['y'],r['edit']['x']
            center=np.zeros((gh,gw),bool);center[y:y+3,x:x+3]=True
            ring=np.zeros((gh,gw),bool);ring[y-1:y+4,x-1:x+4]=True
            a.eq(z['center'].tolist(),center.ravel().tolist(),'center ROI');a.eq(z['region'].tolist(),ring.ravel().tolist(),'ring ROI')
            a.close(np.linalg.norm(data,axis=-1),np.ones(data.shape[:2]),'unit proxy',1e-6,'unit_norm')
            if split=='sham':a.close(data[0],data[1],'sham clean',0);a.close(data[2],data[3],'sham shifted',0)
            else:expected_reasons.append(c+'|'+s+'|'+split+'|'+str(j)+'|edit')
            expected_reasons.append(s+'|'+split+'|'+str(j)+'|normalT')
            if split!='sham':expected_reasons.append(s+'|'+split+'|'+str(j)+'|editT')
            proxy[c,si,split,j]=z
            x0,e0,t0,te0=data.astype(np.float64);delta=e0-x0;shift=te0-t0;reg=z['region']
            energy=float(np.square(delta[reg]).sum(1).mean())
            retained=float(np.square(shift[reg]).sum(1).mean())
            error=float(np.square(shift[reg]-delta[reg]).sum(1).mean())
            dot=float((shift[reg]*delta[reg]).sum(1).mean())
            identity.append(dict(class_name=c,source=s,source_index=si,split=split,j=j,kind=r['edit']['kind'],transform=r['transform'],
                delta_energy=energy,delta_retained_energy=retained,delta_error=error,delta_dot=dot,
                energy_ratio=retained/max(energy,1e-12),relative_error=error/max(energy,1e-12),directional_retention=dot/max(energy,1e-12)))
    if not ctx.get('stop_mode'):
        for c in CLASSES:
            for i in sorted(i for i,r in ctx['src'].items() if r['class_name']==c and r['role']=='query'):
                expected_reasons.extend(i+'|'+cond for cond in CONDS[1:])
    a.eq([x['reason'] for x in ctx['ledger']],expected_reasons,'all forward roles/order')
    identity_groups=[]
    for grouping in ('split','edit_type_and_transform'):
        group={}
        for r in identity:
            key=(r['class_name'],r['split']) if grouping=='split' else (r['class_name'],r['split'],r['kind'],tuple(r['transform']))
            group.setdefault(key,[]).append(r)
        for key,rr in group.items():
            v={k:float(np.mean([r[k] for r in rr])) for k in ('delta_energy','delta_retained_energy','delta_error','delta_dot')}
            v.update(energy_ratio=v['delta_retained_energy']/max(v['delta_energy'],1e-12),relative_error=v['delta_error']/max(v['delta_energy'],1e-12),directional_retention=v['delta_dot']/max(v['delta_energy'],1e-12))
            identity_groups.append(dict(grouping=grouping,key=list(key),n=len(rr),**v))
    write(a.out/'identity_proxy_diagnostics.json',dict(scope='Posthoc description of already saved K4 normal-derived proxy features; no parameter selection, no new encoder, not a defect performance test.',
        ratio_policy='Ratio of equal-proxy mean energies; zero-energy sham denominator floor1e-12; original frozen features without adapter.',per_proxy=identity,groups=identity_groups))
    reports=[];saved={(r['class_name'],r['arm'],r['split']):r for r in read(run/'proxy_metrics.json')}
    for c in CLASSES:
        for arm in TRAIN:
            state=ctx['states'][c,arm]
            for split in ('validation','heldout','sham'):
                values=[]
                for si in range(4):
                    b=small[c][owner!=si];ab=adapt(b,state)
                    for j in range(SPLITS[split]):
                        z=proxy[c,si,split,j];data=z['data'].astype(np.float64);reg=z['region'];x,e,t,te=data
                        gx,ge,gt,gte=adapt(data,state);delta=e-x;pred=gte-gt
                        dist=nearest(gt,ab);base=nearest(t,b)
                        vals=dict(inv=float(np.square(gt-gx).sum(1).mean()),base_inv=float(np.square(t-x).sum(1).mean()),
                            delta_energy=float(np.square(delta[reg]).sum(1).mean()),delta_retained_energy=float(np.square(pred[reg]).sum(1).mean()),
                            delta_error=float(np.square(pred[reg]-delta[reg]).sum(1).mean()),delta_dot=float((pred[reg]*delta[reg]).sum(1).mean()),
                            tail=top(dist),base_tail=top(base))
                        values.append(vals)
                report=saved[c,arm,split];a.eq(len(report['per_proxy']),len(values),'proxy report rows')
                for i,vals in enumerate(values):
                    for k,v in vals.items():a.close(v,report['per_proxy'][i][k],'proxy '+k,4e-6,'proxy_'+k)
                agg={k:float(np.mean([v[k] for v in values])) for k in values[0]}
                agg.update(energy_ratio=agg['delta_retained_energy']/max(agg['delta_energy'],1e-12),
                    relative_error=agg['delta_error']/max(agg['delta_energy'],1e-12),directional_retention=agg['delta_dot']/max(agg['delta_energy'],1e-12))
                for k,v in agg.items():a.close(v,report[k],'proxy aggregate '+k,1e-4 if k in ('energy_ratio','relative_error','directional_retention') else 4e-6,'proxy_aggregate')
                stop=arm=='protected' and split!='sham' and agg['inv']<agg['base_inv'] and agg['energy_ratio']<.5
                saved_stop=arm=='protected' and split!='sham' and report['inv']<report['base_inv'] and report['energy_ratio']<.5
                a.eq(stop,saved_stop,'independent proxy gate agreement')
                if not ctx.get('stop_mode'):a.check(not stop,'proxy anti-collapse gate')
                reports.append(dict(class_name=c,arm=arm,split=split,stop_gate_triggered=stop,**agg))
    write(a.out/'proxy_recompute.json',reports)
    # Plan identity is reproducible, but saved endpoints cannot prove every optimizer input.
    schedules={}
    for c in CLASSES:
        rng=np.random.default_rng(0);h=hashlib.sha256()
        for step in range(600):
            ix=int(rng.integers(32));si,j=divmod(ix,8);z=proxy[c,si,'train',j]
            pos=np.unique(np.r_[rng.choice(len(z['region']),256,replace=False),np.flatnonzero(z['region'])])
            h.update(json.dumps([step,ix,pos.tolist()],separators=(',',':')).encode())
            other=proxy[c,(si+1)%4,'train',j];donor=(other['data'][1]-other['data'][0])[other['region']]
            a.check((np.linalg.norm(donor,axis=1)>1e-8).all(),'shuffled donor nonzero')
        schedules[c]=h.hexdigest()
    ctx.update(banks=banks,proxy_reports=reports,schedules=schedules,identity_proxy_groups=identity_groups)
    if ctx.get('stop_mode'):a.check(any(r['stop_gate_triggered'] for r in reports),'stop gate actually triggered')

def audit_maps(ctx,a):
    run,old=ctx['run'],ctx['old'];records=ctx['records'];tau=read(run/'thresholds.json');raw=read(ctx['root']/'raw_control.json')
    a.eq(len(raw['scores']),168,'raw control scores');allrows={};sample_candidates={}
    for c in CLASSES:
        for cond in CONDS:
            # Fixed 8 image IDs x 4 evenly spaced kept tokens = 32 tokens/group, before scores.
            rr=sorted([r for r in records if r['class_name']==c and r['condition']==cond and r['role']=='query'],key=lambda r:r['id'])
            positions=np.linspace(0,len(rr)-1,8,dtype=int)
            sample_candidates[c,cond]={rr[i]['id'] for i in positions}
    adapted_banks={(c,t):adapt(ctx['banks'][c]['deep'],ctx['states'][c,t]) for c in CLASSES for t in TRAIN}
    recomputed=[];pca_count=0
    for r in records:
        z=load(run/r['file']);f=load(run/r['feature_file']);m=np.asarray(z['maps']);keep=np.asarray(z['keep']);hw=tuple(r['grid_hw']);n=int(np.prod(hw))
        a.eq(m.shape,(13,n),'map shape');a.eq(keep.shape,(n,),'mask shape');a.check(keep.dtype==np.bool_ and keep.any(),'keep valid')
        a.check(np.isfinite(m).all() and m.min()>=0 and m.max()<=2+1e-6,'map domain');a.close(m[:,~keep],np.zeros_like(m[:,~keep]),'mask zeros',0)
        a.eq(f['deep'].shape,(n,384),'deep shape');a.eq(f['mid'].shape,(n,384),'mid shape')
        a.close(np.linalg.norm(f['deep'],axis=1),np.ones(n),'unit deep',1e-6,'unit_norm')
        a.close(normalize(f['raw_deep']),f['deep'],'raw unit consistency',3e-7,'raw_unit')
        a.eq(official_mask(f['raw_deep'],hw).tolist(),keep.tolist(),'independent observed PCA keep');pca_count+=1
        oldr=ctx['oldrec'][r['id'],r['condition']];oz=load(old/oldr['file']);views=oz['views'][:,0].reshape(4,-1).astype(np.float64);views[:,~keep]=0
        a.eq(oz['keep'].ravel().tolist(),keep.tolist(),'old keep exact')
        a.close(m[0],views[0],'official map exact',0,'inherited_map');a.close(m[1],m[0],'raw max shares official map',0)
        a.close(m[3],views.mean(0),'rotation map exact',0,'inherited_map');a.close(m[4],m[3],'rotation scores map same',0)
        for j in (5,7,9,11):a.close(m[j],m[j+1],'readouts share representation',0)
        scores=[top(m[0]),float(m[1].max()),float(m[2].max()),top(m[3]),float(np.mean([top(v) for v in views]))]
        for j in (5,7,9,11):scores.extend((top(m[j]),float(m[j].max())))
        a.close(scores,r['scores'],'all thirteen scores',1e-12,'scores')
        for j,oldj in ((0,0),(3,1),(4,8)):a.close(scores[j],oldr['scores'][oldj],'inherited score',1e-12)
        if r['condition']=='clean':a.close(scores[2],raw['scores'][r['id']],'historical rawdual clean',1e-12)
        recomputed.append(dict(id=r['id'],class_name=r['class_name'],role=r['role'],condition=r['condition'],scores=scores))
        if r['role']=='query' and r['id'] in sample_candidates[r['class_name'],r['condition']]:
            kept=np.flatnonzero(keep);idx=kept[np.linspace(0,len(kept)-1,4,dtype=int)];c=r['class_name']
            d=nearest(f['deep'][idx],ctx['banks'][c]['deep']);mid=nearest(f['mid'][idx],ctx['banks'][c]['mid'])
            a.close(d,m[0,idx],'FP64 fullbank official',2e-5,'NN_official')
            a.close(np.sqrt(m[0,idx]*mid),m[2,idx],'FP64 rawdual',2e-5,'NN_rawdual')
            for j,t in enumerate(TRAIN):
                v=nearest(adapt(f['deep'][idx],ctx['states'][c,t]),adapted_banks[c,t])
                a.close(v,m[5+2*j,idx],'FP64 adapted NN '+t,2e-5,'NN_'+t)
            a.distance_samples.append(dict(id=r['id'],condition=r['condition'],indices=idx.tolist(),arms=['official','raw_two_layer']+list(TRAIN),full_bank_rows=len(ctx['banks'][c]['deep'])))
        allrows[r['id'],r['condition']]=(m,keep,scores)
    for c in CLASSES:
        cal=[r for r in recomputed if r['class_name']==c and r['role']=='cal'];a.eq(len(cal),20,'cal score count')
        for j,arm in enumerate(ARMS):
            values=[r['scores'][j] for r in cal];v=max(values) if arm=='raw_two_layer' else quant(values,.95)
            a.close(v,tau[c][arm],'independent calibration',1e-12,'thresholds')
        a.close(tau[c]['raw_two_layer'],raw['thresholds'][c],'old max20 threshold',1e-12)
    ctx.update(maps=allrows,tau=tau)
    write(a.out/'distance_samples.json',a.distance_samples)
    return dict(scores=936*13,PCA_masks=pca_count,distance_sample_images=len(a.distance_samples),distance_sample_tokens=sum(len(x['indices']) for x in a.distance_samples),distance_arms_per_token=6)

def audit_metrics(ctx,a):
    run,old=ctx['run'],ctx['old'];src=ctx['src'];tau=ctx['tau'];rows=[];supports={}
    for record in ctx['records']:
        if record['role']!='query':continue
        i,c=record['id'],record['condition'];s=src[i];cls=s['class_name'];m,keep,scores=ctx['maps'][i,c]
        oldr=ctx['oldrec'][i,c];z=load(old/'evaluation/masks'/Path(oldr['file']).name)
        frac=z['gt_fraction'].ravel();valid=z['valid_fraction'].ravel();n=m.shape[1];k=max(1,n//100)
        a.eq(len(frac),n,'GT geometry');a.check(np.isfinite(frac).all() and np.isfinite(valid).all(),'GT finite')
        official=scores[0]>tau[cls]['official']
        order0=np.lexsort((np.arange(n),-m[0]))[:k]
        for j,arm in enumerate(ARMS):
            threshold=tau[cls][arm];score=scores[j];alarm=score>threshold;peak=int(np.argmax(m[j]))
            curve_score=score
            if arm=='raw_two_layer':
                alarm=alarm or official;idx=np.flatnonzero(m[j]>threshold)
                if official:idx=np.unique(np.r_[idx,order0])
                a.check(threshold>0 and tau[cls]['official']>0,'OR thresholds positive')
                curve_score=max(score/threshold,scores[0]/tau[cls]['official'])
            elif arm=='rotation_score_mean':
                v=load(old/oldr['file'])['views'][:,0].reshape(4,-1).astype(np.float64);v[:,~keep]=0
                idx=np.unique(np.concatenate([np.lexsort((np.arange(n),-x))[:k] for x in v]))
            elif arm.endswith('_max') or arm=='raw_max':idx=np.flatnonzero(m[j]>threshold) if alarm else np.array([peak])
            else:idx=np.lexsort((np.arange(n),-m[j]))[:k]
            row=dict(id=i,class_name=cls,condition=c,arm=arm,label=int(s['label']),score=score,threshold=threshold,
                curve_score=curve_score,alarm=bool(alarm),peak=peak,peak_GT=bool(frac[peak]>0),peak_valid=bool(valid[peak]==1),
                GT_assessable=bool(s['label']==0 or np.any(frac>0)),support_GT=bool(np.any(frac[idx]>0)),
                valid_support_GT=bool(np.any((frac[idx]>0)&(valid[idx]==1))),any_incomplete_support=bool(np.any(valid[idx]<1)),
                contributing_cells=len(idx))
            rows.append(row);supports[i,c,arm]=dict(indices=idx.tolist(),gt_fraction=frac[idx].tolist(),valid_fraction=valid[idx].tolist())
    keys={(r['id'],r['condition'],r['arm']):r for r in rows};a.eq(len(keys),11648,'query rows128x7x13')
    for r in rows:
        clean=keys[r['id'],'clean',r['arm']];oc=keys[r['id'],'clean','official'];y=bool(r['label'])
        r['new_FP_vs_clean']=r['label']==0 and r['alarm'] and not clean['alarm']
        r['new_FN_vs_clean']=r['label']==1 and not r['alarm'] and clean['alarm']
        r['harm_on_official_clean_correct']=oc['alarm']==y and r['alarm']!=y
    with gzip.open(run/'evaluation/per_image.csv.gz','rt',newline='') as f:csvrows=list(csv.DictReader(f))
    a.eq(len(csvrows),11648,'saved CSV size');a.eq(len({(r['id'],r['condition'],r['arm']) for r in csvrows}),11648,'saved CSV unique')
    for r in csvrows:
        exp=keys[r['id'],r['condition'],r['arm']];a.eq(set(r),set(exp),'CSV fields')
        for k,v in exp.items():
            if isinstance(v,(bool,np.bool_)):a.eq(r[k],str(bool(v)),'CSV bool '+k)
            elif isinstance(v,(int,np.integer)):a.eq(int(r[k]),int(v),'CSV integer '+k)
            elif isinstance(v,(float,np.floating)):a.close(float(r[k]),v,'CSV scalar '+k,1e-12,'CSV')
            else:a.eq(r[k],v,'CSV identity '+k)
    saved=read(run/'evaluation/summary.json');summaries={}
    for cls in CLASSES+('pooled',):
        for cond in CONDS+('nonclean',):
            for arm in ARMS:
                rr=[r for r in rows if r['arm']==arm and (cls=='pooled' or cls==r['class_name']) and (r['condition']!='clean' if cond=='nonclean' else r['condition']==cond)]
                d=dict(class_name=cls,condition=cond,arm=arm,normal=sum(r['label']==0 for r in rr),anomaly=sum(r['label']==1 for r in rr),
                    FP=sum(r['label']==0 and r['alarm'] for r in rr),FN=sum(r['label']==1 and not r['alarm'] for r in rr),
                    new_FP=sum(r['new_FP_vs_clean'] for r in rr),new_FN=sum(r['new_FN_vs_clean'] for r in rr),
                    harm_official_clean_correct=sum(r['harm_on_official_clean_correct'] for r in rr))
                summaries[cls,cond,arm]=d
    a.eq(len(saved['by_condition']),len(summaries),'summary count')
    for r in saved['by_condition']:a.eq(r,summaries[r['class_name'],r['condition'],r['arm']],'summary group exact')
    ids=sorted({r['id'] for r in rows});worst={}
    for arm in ARMS:
        worst[arm]={k:sum(any(keys[i,c,arm]['alarm']!=bool(y) for c in CONDS) for i in ids if src[i]['label']==y) for k,y in (('FP_sources',0),('FN_sources',1))}
    a.eq(worst,saved['worst'],'worst source')
    comparisons={};gates={};changes={};boots={}
    for candidate in ('protected_top','protected_max'):
        suffix=candidate.split('_')[-1]
        controls=['official','raw_max','raw_two_layer','rotation_map_mean','rotation_score_mean','ordinary_'+suffix,'synthetic_'+suffix,'shuffled_'+suffix]
        for control in controls:
            for cond in ('clean','nonclean','all'):
                d=dict(candidate=candidate,control=control,condition=cond,rescued_FN=0,new_FN=0,new_FP=0,removed_FP=0,
                    GT_supported_rescues=0,GT_supported_losses=0,nonGT_rescues=0,GT_unassessable_rescues=0)
                for i in ids:
                    for c in CONDS:
                        if cond=='clean' and c!='clean' or cond=='nonclean' and c=='clean':continue
                        r,q=keys[i,c,candidate],keys[i,c,control]
                        if r['alarm']==q['alarm']:continue
                        if r['label']==1:
                            if r['alarm']:
                                d['rescued_FN']+=1;d['GT_supported_rescues']+=int(r['support_GT'])
                                d['nonGT_rescues']+=int(r['GT_assessable'] and not r['support_GT'])
                                d['GT_unassessable_rescues']+=int(not r['GT_assessable'])
                            else:d['new_FN']+=1;d['GT_supported_losses']+=int(q['support_GT'])
                        elif r['alarm']:d['new_FP']+=1
                        else:d['removed_FP']+=1
                        if cond=='all':changes[candidate,control,i,c]=dict(candidate=candidate,control=control,row=r,control_row=q,
                            support=supports[i,c,candidate],control_support=supports[i,c,control])
                comparisons[candidate,control,cond]=d
            ac,bc=summaries['pooled','clean',candidate],summaries['pooled','clean',control]
            an,bn=summaries['pooled','nonclean',candidate],summaries['pooled','nonclean',control]
            d=comparisons[candidate,control,'nonclean'];name=candidate+'_vs_'+control
            gates[name]=dict(clean_FP=ac['FP']<=bc['FP'],clean_FN=ac['FN']<=bc['FN'],shift_FP=an['FP']<=bn['FP'],shift_FN_gain=an['FN']<bn['FN'],
                normal_worst=worst[candidate]['FP_sources']<=worst[control]['FP_sources'],GT_net_positive=d['GT_supported_rescues']>d['GT_supported_losses'])
            vec=np.zeros((len(ids),2),int)
            for j,i in enumerate(ids):
                y=src[i]['label']
                vec[j,y]=sum(int(keys[i,c,candidate]['alarm']!=bool(y))-int(keys[i,c,control]['alarm']!=bool(y)) for c in CONDS[1:])
            strata=[[j for j,i in enumerate(ids) if src[i]['class_name']==cls and src[i]['label']==y] for cls in CLASSES for y in (0,1)]
            rng=np.random.default_rng(20261104);boot=[]
            for _ in range(2000):
                draw=np.concatenate([rng.choice(st,len(st),replace=True) for st in strata]);boot.append(vec[draw].sum(0))
            boot=np.asarray(boot);ci=[[quant(boot[:,k],q) for k in range(2)] for q in (.025,.975)]
            a.close(ci,saved['paired_count_ci95'][name],'source bootstrap count CI',1e-12,'bootstrap');boots[name]=ci
    a.eq(gates,saved['gates'],'all96 gate booleans');a.eq(len(saved['comparisons']),48,'comparison count')
    for r in saved['comparisons']:a.eq(r,comparisons[r['candidate'],r['control'],r['condition']],'paired counts')
    oldchanges=read(run/'evaluation/changes.json')
    a.eq(len(oldchanges),len(changes),'changed decisions count')
    seen=set()
    for r in oldchanges:
        key=(r['candidate'],r['control'],r['row']['id'],r['row']['condition']);a.check(key not in seen,'changed unique');seen.add(key)
        exp=changes[key]
        for k in ('candidate','control'):a.eq(r[k],exp[k],'changed contrast')
        for side in ('row','control_row'):
            a.eq(set(r[side]),set(exp[side]),'changed row fields')
            for k,v in exp[side].items():
                if isinstance(v,(float,np.floating)):a.close(r[side][k],v,'changed scalar',1e-12,'changes')
                else:a.eq(r[side][k],v,'changed exact field '+k)
        for side in ('support','control_support'):
            a.eq(r[side]['indices'],exp[side]['indices'],'changed contributing indices')
            for k in ('gt_fraction','valid_fraction'):a.close(r[side][k],exp[side][k],'changed support '+k,0,'support')
    required=['official','ordinary_max','synthetic_max','raw_max','raw_two_layer','rotation_map_mean','rotation_score_mean']
    decision='DEVELOPMENT_SIGNAL' if all(all(gates['protected_max_vs_'+c].values()) for c in required) else 'NO_GO_FIXED_RECIPE'
    a.eq(saved['status'],decision,'scientific decision')
    curves=read(run/'evaluation/roc_curves.json');a.eq(len(curves),2*7*13,'ROC coverage')
    for r in curves:
        rr=[keys[i,r['condition'],r['arm']] for i in ids if src[i]['class_name']==r['class_name']]
        labels=[x['label'] for x in rr];scores=[x['curve_score'] for x in rr]
        a.close(auc(labels,scores),r['auc'],'AUROC pair wins',1e-12,'AUROC')
        fpr,tpr,thresholds=roc(labels,scores)
        a.close(fpr,r['fpr'],'ROC FPR',1e-12,'ROC');a.close(tpr,r['tpr'],'ROC TPR',1e-12,'ROC')
        a.eq(r['thresholds'][0],None,'ROC infinity endpoint');a.close(thresholds[1:],r['thresholds'][1:],'ROC thresholds',1e-12,'ROC')
    compact=dict(status=decision,pooled=[summaries['pooled',c,t] for c in ('clean','nonclean') for t in ARMS],worst=worst,gates=gates,
        paired_comparisons=list(comparisons.values()),paired_count_ci95=boots,changes=len(changes),
        GT_unassessable_observations=sum(not keys[i,c,'official']['GT_assessable'] for i in ids for c in CONDS))
    write(a.out/'metrics_recompute.json',compact)
    return dict(query_rows=len(rows),changed_decisions=len(changes),gates=len(gates)*6,scientific_status=decision,
                pooled_nonclean={t:{k:summaries['pooled','nonclean',t][k] for k in ('FP','FN')} for t in ARMS})

def selftest():
    import tempfile
    with tempfile.TemporaryDirectory(prefix='ab010-audit-selftest-') as temp:
        a=Audit(Path(temp)/'audit',60);rng=np.random.default_rng(4)
        x=normalize(rng.normal(size=(13,17)));state={'down.weight':rng.normal(size=(3,17)),'up.weight':np.zeros((17,3))}
        a.close(adapt(x,state),x,'identity',1e-14)
        state['up.weight']=rng.normal(size=(17,3))*.03;y=adapt(x,state)
        a.close(np.linalg.norm(y,axis=1),np.ones(13),'unit',1e-14)
        b=normalize(rng.normal(size=(19,17)));manual=np.array([min(sum((q-v)**2)/2 for v in b) for q in x])
        a.close(nearest(x,b),manual,'cdist/direct',1e-14)
        for n in (1,2,20,127):
            v=rng.normal(size=n)
            for q in (0,.025,.5,.95,.975,1):a.close(quant(v,q),np.quantile(v,q),'quantile',1e-14)
        a.close(top(np.r_[3.,2.,np.zeros(298)]),5/3,'full-grid floor1%',0)
        a.close(auc([0,0,1,1],[1,1,1,2]),.75,'tied AUROC',0)
        f,t,th=roc([0,0,1,1],[1,1,1,2]);a.eq(f,[0.,0.,1.],'tied ROC fpr');a.eq(t,[0.,.5,1.],'tied ROC tpr')
        a.eq(ARMS.index('protected_max'),8,'candidate not final trap')
        rejects=0
        for aa,bb,tol in ((1.,2.,1e-12),(np.array([1]),np.array([1,2]),0),(float('nan'),0,1)):
            try:a.close(aa,bb,'intentional reject',tol)
            except AssertionError:rejects+=1
        a.eq(rejects,3,'reject coverage')
        result=dict(status='PASS',checks=a.checks,numeric_values=a.values,deliberate_rejections=rejects,auditor_sha256=sha(__file__))
        print(json.dumps(result));return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--seconds',type=int,default=1800);parser.add_argument('--selftest',action='store_true')
    parser.add_argument('--audit-proxy-stop',action='store_true');args=parser.parse_args()
    if args.selftest:selftest();return
    if args.root is None or args.output is None:parser.error('--root and --output required')
    if not 60<=args.seconds<=2400:parser.error('CPU seconds must be60..2400')
    a=Audit(args.output,args.seconds)
    try:
        (a.out/'audit_source.py').write_bytes(Path(__file__).read_bytes())
        ctx=verify_stop(args.root,a) if args.audit_proxy_stop else verify(args.root,a);print('VERIFIED_IDENTITY',flush=True)
        audit_proxies(ctx,a);print('PROXIES_AND_CHECKPOINTS_PASS',flush=True)
        if args.audit_proxy_stop:
            a.finish(dict(audit_mode='PROXY_STOP',scientific_status='PROXY_COLLAPSE_STOP',detection_FP_FN='NOT_RUN',
                training_updates_metadata=4800,encoder_forward_ledger=396,checkpoint_count=8,proxy_count=136,
                training_schedule_sha256=ctx['schedules'],triggered_gates=[r for r in ctx['proxy_reports'] if r['stop_gate_triggered']],
                proxy_blob_producer_sealed_hashes=False,proxy_blob_hash_policy='Captured at audit start and rehashed at finish; original stopped producer did not persist array_manifest.',
                qualification_scope='Four producer-reported fresh-vs-cache errors; no independent re-encoding.',
                identity_proxy_summary=[r for r in ctx['identity_proxy_groups'] if r['grouping']=='split'],
                interpretation='Proxy gate triggered; no evidence here of actual query FP/FN or real defect harm. Heldout smooth brightness is a normal-source edit, possibly acceptable variation.'))
            return
        maps=audit_maps(ctx,a);print('MAPS_AND_SCORES_PASS',flush=True)
        metrics=audit_metrics(ctx,a);print('METRICS_PASS',flush=True)
        a.finish(dict(map_audit=maps,metric_audit=metrics,training_schedule_sha256=ctx['schedules']))
    except BaseException as e:
        write(a.out/'failure.json',dict(status='FAIL',error=repr(e),traceback=traceback.format_exc(),checks=a.checks,
            numeric_values=a.values,max_error=a.max_error,seconds=time.monotonic()-a.start,auditor_sha256=sha(__file__)))
        raise

if __name__=='__main__':main()
