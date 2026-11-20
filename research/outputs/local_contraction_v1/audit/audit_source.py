"""Independent CPU audit of AB-011; no producer import, encoder or optimizer.

All saved fields/maps/scores/decisions are checked. Exhaustive nearest-neighbor
optimality is sampled by the fixed plan below; it is not claimed for every token.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import argparse,csv,gzip,hashlib,json,math,shutil,time,traceback
from pathlib import Path
import numpy as np
from scipy.special import erf
from scipy.spatial.distance import cdist

CLASSES=('capsules','cashew')
CONDS=('clean','dim','bright','rotate_plus','rotate_minus','blur','combined')
CONTROLS=('official','ordinary_top','raw_two_layer')
NEW=('local_contraction','local_density','shuffle_contraction','global_contraction')
ARMS=CONTROLS+NEW
EXPECTED_CONTRACT='6c35397caa4cb19d822569e577b8416a77740fad914e6fa9ac8eb5535df1b5f5'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def top(values):
    values=sorted(np.asarray(values,np.float64).ravel().tolist())
    k=max(1,len(values)//100)
    return math.fsum(values[-k:])/k
def quant(values,q):
    v=sorted(map(float,values));u=(len(v)-1)*q;i=int(math.floor(u));t=u-i
    return (1-t)*v[i]+t*v[min(i+1,len(v)-1)]
def adapt(x,state):
    x=np.asarray(x,np.float64);h=x@state['down.weight'].T
    y=x+(h*.5*(1+erf(h/math.sqrt(2))))@state['up.weight'].T
    return y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-12)
def selected_distance(q,bank,index):
    return np.einsum('ij,ij->i',q-bank[index],q-bank[index])*.5
def ordered_top(m):
    # Python stable ordering makes row-major tie semantics explicit.
    return sorted(range(len(m)),key=lambda i:(-float(m[i]),i))[:max(1,len(m)//100)]

class Audit:
    def __init__(self,out,seconds):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
        self.start=time.monotonic();self.seconds=seconds;self.checks=0;self.values=0
        self.errors={};self.inputs={};self.samples=[];self.ties=[]
    def check(self,ok,why):
        self.checks+=1
        if time.monotonic()-self.start>self.seconds:raise TimeoutError('CPU audit budget')
        if not bool(ok):raise AssertionError(why)
    def eq(self,x,y,why):self.check(x==y,why)
    def close(self,x,y,why,tol=1e-12,kind='scalar'):
        x=np.asarray(x);y=np.asarray(y)
        self.eq(x.shape,y.shape,why+' shape')
        self.check(np.isfinite(x).all() and np.isfinite(y).all(),why+' finite')
        e=float(np.max(np.abs(x-y))) if x.size else 0.
        self.errors[kind]=max(e,self.errors.get(kind,0.));self.values+=x.size
        self.check(e<=tol,why+' error '+str(e))
    def bind(self,path,expected=None):
        path=Path(path).resolve();key=str(path)
        if key not in self.inputs:self.inputs[key]=sha(path)
        if expected is not None:self.eq(self.inputs[key],expected,'input SHA '+key)
        return path
    def tree(self,x,y,why):
        if isinstance(x,dict):
            self.eq(set(x),set(y),why+' keys')
            for k,v in x.items():self.tree(v,y[k],why+'/'+str(k))
        elif isinstance(x,list):
            self.eq(len(x),len(y),why+' length')
            for i,v in enumerate(x):self.tree(v,y[i],why+'/'+str(i))
        elif isinstance(x,float):self.close(x,y,why,1e-12,'json_float')
        else:self.eq(x,y,why)
    def finish(self,extra):
        for f,h in self.inputs.items():self.eq(sha(f),h,'end input SHA '+f)
        shutil.copyfile(__file__,self.out/'audit_source.py')
        write(self.out/'distance_samples.json',self.samples)
        write(self.out/'near_ties.json',self.ties)
        receipt=dict(status='PASS',checks=self.checks,numeric_values=self.values,max_error=self.errors,
            seconds=time.monotonic()-self.start,input_files=len(self.inputs),input_sha256=self.inputs,
            auditor_sha256=sha(__file__),new_encoder_forwards=0,new_optimizer_updates=0,
            GPU_calls=0,new_GT_decodes=0,contract_sha256=EXPECTED_CONTRACT,
            limitations=['Historically exposed two-class K4 seed0 development; not independent confirmation.',
              'All scalar fields and maps reconstructed; exhaustive NN optimality checked only at the fixed sampled tokens.',
              'All saved query NN objectives checked against immutable ordinary maps; this alone does not prove exhaustive NN optimality.',
              'No training or encoder replay. Frozen checkpoints are read as CPU tensors for NumPy adapter arithmetic.',
              'GT fractions and valid fractions reused from pinned prior evaluation; no new native mask decoding.',
              'Near ties may select distinct indices across FP64 arithmetic implementations. Their field sensitivity is reported, not erased by distance tolerance.',
              'Source ordering proves implemented fit-before-cal-before-query dependency; it is not an external time attestation.'],**extra)
        write(self.out/'receipt.json',receipt)
        print(json.dumps({k:receipt[k] for k in ('status','checks','numeric_values','max_error','seconds','input_files')}),flush=True)

def setup(root,a):
    root=Path(root);out=root/'attempt01'
    a.bind(root/'contract.json',EXPECTED_CONTRACT);contract=read(root/'contract.json')
    for f,h in contract['files'].items():a.bind(root/f,h)
    p=read(root/'protocol.json');a.eq(p['status'],'FROZEN','frozen protocol')
    for key,value in [('classes',CLASSES),('conditions',CONDS),('controls',CONTROLS),('new_arms',NEW)]:a.eq(p[key],list(value),'protocol '+key)
    a.eq(p['epsilon'],1e-8,'fixed epsilon');a.eq(p['shuffle_seed'],0,'fixed shuffle seed')
    a.eq(p['shots'],4,'K4');a.eq(p['seed'],0,'reference seed');a.eq(p['reference_rotations'],8,'rotation count')
    seal=read(a.bind(out/'prediction_seal.json'))
    a.eq(seal['status'],'SEALED_PRE_EVALUATION','prediction seal')
    a.eq(seal['protocol_sha256'],sha(root/'protocol.json'),'protocol pin');a.eq(seal['contract_sha256'],EXPECTED_CONTRACT,'contract pin')
    for k in ('GT_decodes','encoder_forwards','optimizer_updates'):a.eq(seal[k],0,'zero '+k)
    for f,h in seal['files'].items():a.bind(out/f,h)
    for f,h in seal['bindings'].items():a.bind(f,h)
    arrays=read(out/'array_manifest.json')
    for f,h in arrays.items():a.bind(out/f,h)
    oldroot=Path(p['frozen_root']);old=oldroot/'attempt01'
    a.bind(oldroot/'protocol.json',p['frozen_protocol_sha256']);op=read(oldroot/'protocol.json')
    a.bind(old/'prediction_seal.json',p['frozen_seal_sha256']);os=read(old/'prediction_seal.json')
    a.eq(os['status'],'SEALED_PRE_GT','old seal')
    for f,h in os['files'].items():a.bind(old/f,h)
    parent=Path(op['parent'])
    for f in ('cohort.json','bank_manifest.json','feature_manifest.json'):a.bind(parent/f,op['parent_sha256'][f])
    sources={r['id']:r for r in read(parent/'cohort.json')['samples']}
    expected={(i,cond) for i,s in sources.items() for cond in (('clean',) if s['role']=='cal' else CONDS)}
    a.eq(len(sources),168,'all sources');a.eq(sum(s['role']=='query' and s['label']==0 for s in sources.values()),64,'64 normal query sources')
    a.eq(sum(s['role']=='query' and s['label']==1 for s in sources.values()),64,'64 anomaly query sources')
    records=read(out/'predictions.json');orecords=read(old/'predictions.json');oldkey={(r['id'],r['condition']):r for r in orecords}
    a.eq(len(records),936,'936 records');a.eq(len(oldkey),936,'old unique records')
    a.eq({(r['id'],r['condition']) for r in records},expected,'exact new cohort');a.eq(set(oldkey),expected,'exact old cohort')
    for r in records:
        i,cond=r['id'],r['condition'];s=sources[i];o=oldkey[i,cond]
        for k in ('class_name','role'):a.eq(r[k],s[k],'source '+k);a.eq(r[k],o[k],'old '+k)
        a.eq(set(r['scores']),set(ARMS),'score arm coverage');a.eq(arrays[r['file']],r['sha256'],'record map hash')
        a.bind(old/o['feature_file'],o['feature_sha256']);a.bind(old/o['file'],o['sha256'])
    fitseal=read(out/'fit_seal.json');ts=read(out/'threshold_seal.json')
    a.eq(fitseal['status'],'REFERENCE_ONLY_FIT_SEALED','fit seal');a.eq(fitseal['protocol_sha256'],sha(root/'protocol.json'),'fit protocol')
    a.eq(fitseal['contract_sha256'],EXPECTED_CONTRACT,'fit contract')
    a.eq(ts['status'],'CAL_ONLY_SEALED_BEFORE_QUERY','threshold seal');a.eq(ts['fit_seal_sha256'],sha(out/'fit_seal.json'),'fit seal pin')
    a.eq(ts['thresholds_sha256'],sha(out/'thresholds.json'),'threshold pin')
    a.tree(ts['cal_predictions'],[r for r in records if r['role']=='cal'],'sealed cal rows')
    a.check(not set(fitseal['inputs']).intersection(str(old/r['feature_file']) for r in orecords),'no cal/query feature blobs in fit seal')
    for f,h in fitseal['inputs'].items():a.eq(seal['bindings'][f],h,'fit input also final bound')
    a.eq(set(arrays),{r['file'] for r in records}|{f['file'] for f in fitseal['fits']},'exact prediction arrays')
    costs=read(out/'costs.json');a.eq(costs['encoder_forwards'],0,'zero encoding');a.eq(costs['optimizer_updates'],0,'zero optimizer')
    a.check(costs['seconds']<p['wall_seconds'],'producer time budget');a.check(costs['peak_gpu_bytes']<p['gpu_bytes'],'producer memory budget')
    a.check(costs['max_ordinary_map_error']<2e-5,'producer old map parity')
    # All evaluation and GT-grid hashes are verified before the first GT-grid decode.
    a.bind(old/'evaluation/receipt.json',p['frozen_evaluation_receipt_sha256']);er=read(old/'evaluation/receipt.json')
    a.eq(er['seal_sha256'],p['frozen_seal_sha256'],'old evaluator seal');a.bind(old/'evaluation/per_image.csv.gz',er['outputs']['per_image.csv.gz'])
    acquisition=Path(op['acquisition']);a.bind(acquisition/'evaluation/receipt.json',op['acquisition_sha256']['evaluation/receipt.json'])
    a.bind(acquisition/'predictions.json',op['acquisition_sha256']['predictions.json'])
    ar=read(acquisition/'evaluation/receipt.json');aq={(r['id'],r['condition']):r for r in read(acquisition/'predictions.json')};gtpaths={}
    for r in records:
        if r['role']=='query':
            k=r['id'],r['condition'];rel='masks/'+Path(aq[k]['file']).name
            gtpaths[k]=a.bind(acquisition/'evaluation'/rel,ar['outputs'][rel])
    ev=read(a.bind(out/'evaluation/receipt.json'));a.eq(ev['prediction_seal_sha256'],sha(out/'prediction_seal.json'),'evaluation seal')
    a.eq(ev['new_GT_decodes'],0,'reused GT')
    for f,h in ev['outputs'].items():a.bind(out/'evaluation'/f,h)
    a.eq(ev['GT_grid_hashes'],{'masks/'+path.name:sha(path) for path in gtpaths.values()},'GT grid exact identities')
    with gzip.open(old/'evaluation/per_image.csv.gz','rt') as f:oldcsv={(r['id'],r['condition'],r['arm']):r for r in csv.DictReader(f)}
    return dict(root=root,out=out,p=p,op=op,old=old,parent=parent,sources=sources,records=records,oldkey=oldkey,
        arrays=arrays,fitseal=fitseal,gtpaths=gtpaths,oldcsv=oldcsv,costs=costs)

def fit_audit(ctx,a):
    import torch
    torch.set_num_threads(2)
    parent=ctx['parent'];bm=read(parent/'bank_manifest.json');fm={r['file']:r['sha256'] for r in read(parent/'feature_manifest.json')}
    cps=read(ctx['old']/'checkpoint_receipt.json')['checkpoints'];models={};fields={};fitcounts=[]
    for cls in CLASSES:
        cpr=[r for r in cps if r['class_name']==cls and r['arm']=='ordinary'];a.eq(len(cpr),1,'one frozen ordinary checkpoint')
        cp=cpr[0];a.bind(cp['file'],ctx['op']['checkpoint_sha256'][cls+'/ordinary'])
        ck=torch.load(cp['file'],map_location='cpu',weights_only=True);a.eq(ck['updates'],600,'frozen update endpoint')
        state={k:v.detach().numpy().astype(np.float64) for k,v in ck['adapter'].items()}
        a.eq(set(state),{'down.weight','up.weight'},'adapter tensor set')
        a.eq(state['down.weight'].shape,(8,384),'rank8 down');a.eq(state['up.weight'].shape,(384,8),'rank8 up')
        br=[r for r in bm if r['class_name']==cls and r['seed']==0];a.eq(len(br),1,'bank group');br=br[0]
        a.bind(parent/br['file'],br['sha256']);bank=load(parent/br['file'])['deep'];names=sorted({b['image'] for b in br['blocks']})
        a.eq(len(names),4,'four reference originals');a.eq(len(br['blocks']),32,'four times eight blocks')
        a.check(set(names).isdisjoint(ctx['sources']),'reference/cal/query identity disjoint')
        for name in names:a.eq(sorted(b['angle'] for b in br['blocks'] if b['image']==name),list(range(0,360,45)),'eight rotations per original')
        groups=[];offset=0
        for block in br['blocks']:
            a.bind(parent/block['feature_file'],fm[block['feature_file']]);part=load(parent/block['feature_file'])['deep']
            a.close(bank[offset:offset+len(part)],part,'bank block exact',0,'bank_identity')
            groups.extend([names.index(block['image'])]*len(part));offset+=len(part)
        a.eq(offset,len(bank),'full bank concatenation');groups=np.array(groups,np.int64)
        fs=next(f for f in ctx['fitseal']['fits'] if f['class_name']==cls);a.eq(fs['reference_sources'],names,'fit reference identities')
        a.eq(fs['tokens'],len(bank),'fit bank size');a.eq(fs['sha256'],ctx['arrays'][fs['file']],'fit array SHA')
        fit=load(ctx['out']/fs['file']);a.eq(fit['source_index'].tolist(),groups.tolist(),'saved source assignment')
        raw,ad=fit['raw'],fit['adapted'];a.eq(raw.shape,(len(bank),4),'raw field matrix');a.eq(ad.shape,raw.shape,'adapted field matrix')
        mask=np.arange(4)[None,:]!=groups[:,None]
        a.eq(np.isnan(raw).tolist(),(~mask).tolist(),'raw own-source exclusion');a.eq(np.isnan(ad).tolist(),(~mask).tolist(),'adapted own-source exclusion')
        a.check(np.isfinite(raw[mask]).all() and np.isfinite(ad[mask]).all(),'finite cross-source distances')
        a.check((raw[mask]>1e-8).all() and (ad[mask]>1e-8).all(),'frozen degeneracy stop not triggered')
        ratios=(ad[mask]/raw[mask]).reshape(-1,3);c=np.sort(ratios,axis=1)[:,1];density=np.sort(ad[mask].reshape(-1,3),axis=1)[:,1]
        a.close(c,fit['contraction'],'median of source ratios',0,'contraction_field');a.close(density,fit['density'],'source median density',0,'density_field')
        perm=np.random.default_rng(0).permutation(len(bank));a.eq(fit['permutation'].tolist(),perm.tolist(),'fixed PCG64 permutation')
        gc=quant(c,.5);a.close(gc,fs['global_contraction'],'global median',1e-12)
        a.close([quant(c,q) for q in (0,.01,.5,.99,1)],fs['contraction_quantiles'],'c quantiles',1e-12)
        a.close([quant(density,q) for q in (0,.01,.5,.99,1)],fs['density_quantiles'],'density quantiles',1e-12)
        bank64=bank.astype(np.float64);adapted=adapt(bank64,state)
        # Exactly eight uniformly positioned tokens per source; all three other full source banks.
        for owner in range(4):
            oi=np.flatnonzero(groups==owner);chosen=oi[np.linspace(0,len(oi)-1,8,dtype=int)]
            for target in range(4):
                if target==owner:continue
                ti=np.flatnonzero(groups==target)
                d0=cdist(bank64[chosen],bank64[ti],'sqeuclidean').min(1)*.5
                da=cdist(adapted[chosen],adapted[ti],'sqeuclidean').min(1)*.5
                a.close(d0,raw[chosen,target],'independent raw cross-source NN',2e-11,'fit_raw_NN')
                a.close(da,ad[chosen,target],'independent adapted cross-source NN',2e-11,'fit_adapted_NN')
                a.samples.append(dict(stage='fit',class_name=cls,source=owner,target=target,indices=chosen.tolist(),bank_rows=len(ti),raw_and_adapted=True))
        fields[cls]=(c,density,c[perm],gc);models[cls]=(bank64,adapted,state)
        fitcounts.append(dict(class_name=cls,tokens=len(bank),cross_source_cells=int(mask.sum()),exhaustive_sample_tokens=32,raw_and_adapted_distances=192))
        print('AUDIT FIT '+cls,flush=True)
    ctx.update(fields=fields,models=models)
    return fitcounts

def map_audit(ctx,a):
    selected={}
    for cls in CLASSES:
        for cond in CONDS:
            rr=sorted([r for r in ctx['records'] if r['class_name']==cls and r['condition']==cond and r['role']=='query'],key=lambda r:r['id'])
            selected[cls,cond]={rr[i]['id'] for i in np.linspace(0,len(rr)-1,8,dtype=int)}
    # Cal first and last per class are also sampled, independently of score values.
    calselected={cls:{rr[i]['id'] for i in (0,-1)} for cls in CLASSES for rr in [sorted([r for r in ctx['records'] if r['class_name']==cls and r['role']=='cal'],key=lambda r:r['id'])]}
    allmaps={};scores={};maxparity=0.;samplecount=0;objectives=0
    oi=ctx['op']['arms'].index('ordinary_top')
    for index,r in enumerate(ctx['records']):
        cls=r['class_name'];key=r['id'],r['condition'];oldr=ctx['oldkey'][key]
        z=load(ctx['out']/r['file']);oz=load(ctx['old']/oldr['file']);features=load(ctx['old']/oldr['feature_file'])
        m=z['maps'];n=oz['maps'].shape[1];keep=z['keep'];idx=z['nn']
        a.eq(m.shape,(4,n),'four maps');a.eq(keep.shape,(n,),'keep shape');a.check(keep.dtype==np.bool_ and keep.any(),'nonempty bool keep')
        a.eq(keep.tolist(),oz['keep'].tolist(),'original keep exact');a.eq(z['grid_hw'].tolist(),features['grid_hw'].tolist(),'original geometry')
        a.eq(int(np.prod(z['grid_hw'])),n,'full-grid size');a.eq(idx.shape,(n,),'NN length');a.check(np.issubdtype(idx.dtype,np.integer),'integer NN')
        c,density,shuffled,gc=ctx['fields'][cls];bank,adapted,state=ctx['models'][cls]
        a.check(((idx>=0)&(idx<len(bank))).all(),'NN index range');a.check(np.isfinite(m).all() and (m>=0).all(),'nonnegative finite corrected maps')
        a.close(m[:,~keep],np.zeros_like(m[:,~keep]),'outside keep zeros',0)
        base=oz['maps'][oi].astype(np.float64)
        # Separate arithmetic from producer's stack expression.
        rebuilt=np.zeros_like(m)
        for token in np.flatnonzero(keep):
            j=int(idx[token]);numerator=float(base[token])
            rebuilt[:,token]=[numerator/float(c[j]),numerator/float(density[j]),numerator/float(shuffled[j]),numerator/gc]
        a.close(rebuilt,m,'all corrected maps',0,'map_formula')
        q=adapt(features['deep'],state);d=selected_distance(q,adapted,idx);objectives+=len(d)
        e=float(np.max(np.abs(d[keep]-base[keep])));maxparity=max(maxparity,e)
        a.close(d[keep],base[keep],'all saved NN objectives vs old distance',2e-5,'old_ordinary_map')
        sr={}
        for arm in CONTROLS:
            j=ctx['op']['arms'].index(arm);sr[arm]=top(oz['maps'][j]) if arm!='raw_two_layer' else float(np.max(oz['maps'][j]))
            a.close(sr[arm],oldr['scores'][j],'old control score',1e-12,'control_scores')
        for j,arm in enumerate(NEW):sr[arm]=top(m[j])
        a.tree(sr,r['scores'],'all record scores');a.close(sr['global_contraction'],sr['ordinary_top']/gc,'global score identity',1e-12)
        scores[key]=sr;allmaps[key]=m
        if (r['role']=='query' and r['id'] in selected[cls,r['condition']]) or (r['role']=='cal' and r['id'] in calselected[cls]):
            kept=np.flatnonzero(keep);fixed=kept[np.linspace(0,len(kept)-1,4,dtype=int)]
            tops=[ordered_top(mm)[0] for mm in m]+[ordered_top(base)[0]]
            chosen=np.unique(np.concatenate((fixed,np.array(tops,dtype=int))))
            distance=cdist(q[chosen],adapted,'sqeuclidean')*.5;oracle=distance.argmin(1);minimum=distance[np.arange(len(chosen)),oracle]
            saved=idx[chosen];savedvalue=distance[np.arange(len(chosen)),saved]
            a.close(savedvalue,minimum,'sampled full-bank saved NN objective',2e-11,'query_NN_objective')
            second=np.partition(distance,1,axis=1)[:,1];gap=second-minimum
            for pos,token in enumerate(chosen):
                s=int(saved[pos]);o=int(oracle[pos]);near=np.flatnonzero(distance[pos]<=minimum[pos]+2e-11)
                if gap[pos]>2e-11:a.eq(s,o,'unique separated nearest index')
                if len(near)>1 or s!=o:
                    a.ties.append(dict(class_name=cls,id=r['id'],condition=r['condition'],token=int(token),saved_index=s,oracle_index=o,
                        saved_objective=float(savedvalue[pos]),oracle_objective=float(minimum[pos]),second_gap=float(gap[pos]),near_indices=near.tolist(),
                        saved_c=float(c[s]),oracle_c=float(c[o]),near_c_min=float(c[near].min()),near_c_max=float(c[near].max()),
                        saved_corrected=float(base[token]/c[s]),oracle_corrected=float(base[token]/c[o]),
                        statement='Objective-equivalent NN is not assumed to give equivalent corrected evidence.'))
            samplecount+=len(chosen)
            a.samples.append(dict(stage='query',class_name=cls,id=r['id'],condition=r['condition'],role=r['role'],indices=chosen.tolist(),fixed_keep_indices=fixed.tolist(),top1_diagnostic_indices=tops,bank_rows=len(bank)))
        if index%150==0:print('AUDIT MAP '+str(index),flush=True)
    tau=read(ctx['out']/'thresholds.json');oldtau=read(ctx['old']/'thresholds.json')
    for cls in CLASSES:
        cal=[r for r in ctx['records'] if r['class_name']==cls and r['role']=='cal'];a.eq(len(cal),20,'cal20')
        for arm in ARMS:
            values=[scores[r['id'],r['condition']][arm] for r in cal]
            threshold=max(values) if arm=='raw_two_layer' else quant(values,.95)
            a.close(threshold,tau[cls][arm],'all seven calibration thresholds',1e-12,'thresholds')
            if arm in CONTROLS:a.close(threshold,oldtau[cls][arm],'unchanged control threshold',1e-12)
        a.close(tau[cls]['global_contraction'],tau[cls]['ordinary_top']/ctx['fields'][cls][3],'global threshold identity',1e-12)
    for r in ctx['records']:
        sr=scores[r['id'],r['condition']];t=tau[r['class_name']]
        a.eq(sr['ordinary_top']>t['ordinary_top'],sr['global_contraction']>t['global_contraction'],'all global alarms identical')
    ctx.update(maps=allmaps,scores=scores,tau=tau)
    return dict(records=len(ctx['records']),new_map_values=sum(m.size for m in allmaps.values()),image_scores=len(scores)*7,thresholds=14,
        saved_NN_objectives=objectives,fullbank_query_sample_tokens=samplecount,near_tie_sample_tokens=len(a.ties),max_old_distance_error=maxparity)

def metrics_audit(ctx,a):
    rows=[];keys={};sources=ctx['sources'];tau=ctx['tau']
    for r in ctx['records']:
        if r['role']!='query':continue
        key=r['id'],r['condition'];src=sources[r['id']];label=int(src['label']);cls=r['class_name']
        gt=load(ctx['gtpaths'][key]);frac=gt['gt_fraction'];valid=gt['valid_fraction'];maps=ctx['maps'][key]
        a.eq(frac.shape,(maps.shape[1],),'GT grid size');a.eq(valid.shape,frac.shape,'valid grid size')
        assessable=bool(label==0 or np.any(frac>0))
        for arm in ARMS:
            s=ctx['scores'][key][arm];threshold=tau[cls][arm];alarm=s>threshold
            if arm in NEW:
                ix=ordered_top(maps[NEW.index(arm)]);hit=bool(np.any(frac[ix]>0));vhit=bool(np.any((frac[ix]>0)&(valid[ix]==1)))
            else:
                old=ctx['oldcsv'][key+(arm,)];ix=[];hit=old['support_GT']=='True';vhit=old['valid_support_GT']=='True'
                a.close(s,float(old['score']),'old CSV score',1e-12);a.close(threshold,float(old['threshold']),'old CSV threshold',1e-12)
                if arm=='raw_two_layer':alarm=bool(alarm or ctx['scores'][key]['official']>tau[cls]['official'])
                a.eq(alarm,old['alarm']=='True','old control alarm');a.eq(label,int(old['label']),'old control label')
                a.eq(assessable,old['GT_assessable']=='True','old GT assessability')
            row=dict(id=r['id'],condition=r['condition'],class_name=cls,arm=arm,label=label,score=s,threshold=threshold,
                alarm=bool(alarm),support_GT=hit,valid_support_GT=vhit,top_indices=ix,GT_assessable=assessable)
            rows.append(row);keys[key+(arm,)]=row
    a.eq(len(rows),128*7*7,'all query arms');a.tree(rows,read(ctx['out']/'evaluation/rows.json'),'all evaluation rows')
    summaries=[]
    for cls in CLASSES+('pooled',):
        for condition in CONDS+('nonclean','all'):
            for arm in ARMS:
                rs=[r for r in rows if r['arm']==arm and (cls=='pooled' or r['class_name']==cls) and (condition=='all' or (r['condition']!='clean' if condition=='nonclean' else r['condition']==condition))]
                summaries.append(dict(class_name=cls,condition=condition,arm=arm,normal=sum(r['label']==0 for r in rs),anomaly=sum(r['label']==1 for r in rs),
                    FP=sum(r['label']==0 and r['alarm'] for r in rs),FN=sum(r['label']==1 and not r['alarm'] for r in rs),
                    new_FP_vs_clean=sum(r['label']==0 and r['alarm'] and not keys[r['id'],'clean',arm]['alarm'] for r in rs),
                    new_FN_vs_clean=sum(r['label']==1 and not r['alarm'] and keys[r['id'],'clean',arm]['alarm'] for r in rs)))
    changes=[];comparisons=[]
    for arm in NEW:
        for control in CONTROLS:
            for scope in ('clean','nonclean','all'):
                rs=[r for r in rows if r['arm']==arm and (scope=='all' or (r['condition']!='clean' if scope=='nonclean' else r['condition']=='clean'))]
                d={name:0 for name in ('new_FP','removed_FP','new_FN','rescued_FN','GT_rescues','nonGT_rescues','GT_unassessable_rescues','GT_losses','GT_unassessable_losses','kept_ordinary_rescues','total_ordinary_rescues')}
                d.update(arm=arm,control=control,scope=scope)
                for r in rs:
                    key=r['id'],r['condition'];q=keys[key+(control,)];o=keys[key+('ordinary_top',)];b=keys[key+('official',)]
                    if r['label']==1 and o['alarm'] and not b['alarm']:d['total_ordinary_rescues']+=1;d['kept_ordinary_rescues']+=int(r['alarm'])
                    if r['alarm']==q['alarm']:continue
                    if r['label']==0:kind='new_FP' if r['alarm'] else 'removed_FP'
                    else:kind='rescued_FN' if r['alarm'] else 'new_FN'
                    d[kind]+=1
                    if kind=='rescued_FN':
                        if not r['GT_assessable']:d['GT_unassessable_rescues']+=1
                        elif r['support_GT']:d['GT_rescues']+=1
                        else:d['nonGT_rescues']+=1
                    elif kind=='new_FN':
                        d['GT_losses']+=int(q['support_GT']);d['GT_unassessable_losses']+=int(not q['GT_assessable'])
                    if scope=='all':changes.append(dict(**r,control=control,transition=kind,control_score=q['score'],control_threshold=q['threshold'],control_GT=q['support_GT']))
                a.eq(d['rescued_FN'],d['GT_rescues']+d['nonGT_rescues']+d['GT_unassessable_rescues'],'rescue support partition')
                comparisons.append(d)
    main=next(d for d in comparisons if (d['arm'],d['control'],d['scope'])==('local_contraction','ordinary_top','nonclean'))
    clean=next(d for d in comparisons if (d['arm'],d['control'],d['scope'])==('local_contraction','ordinary_top','clean'))
    a.eq(main['total_ordinary_rescues'],41,'all previous rescues')
    gates={'shift_FP_reduced_without_new_FP':main['removed_FP']>0 and main['new_FP']==0,'shift_no_new_FN':main['new_FN']==0,
        'all_41_rescues_retained':main['kept_ordinary_rescues']==41,'clean_no_new_FP_FN':clean['new_FP']==0 and clean['new_FN']==0}
    ids=sorted({r['id'] for r in rows});worst={};common=[]
    for arm in ARMS:
        worst[arm]={name:sum(any(keys[i,cond,arm]['alarm']!=bool(label) for cond in CONDS) for i in ids if sources[i]['label']==label) for name,label in [('FP_sources',0),('FN_sources',1)]}
        good=[i for i in ids if keys[i,'clean',arm]['alarm']==bool(sources[i]['label']) and keys[i,'clean','ordinary_top']['alarm']==bool(sources[i]['label'])]
        for aa in (arm,'ordinary_top'):
            rs=[keys[i,cond,aa] for i in good for cond in CONDS[1:]]
            common.append(dict(candidate=arm,arm=aa,normal_sources=sum(sources[i]['label']==0 for i in good),anomaly_sources=sum(sources[i]['label']==1 for i in good),FP=sum(r['label']==0 and r['alarm'] for r in rs),FN=sum(r['label']==1 and not r['alarm'] for r in rs)))
    result=dict(status='GO_SMALL_EXPOSED_PILOT' if all(gates.values()) else 'NO_GO_FIXED_RECIPE',gates=gates,summary=summaries,comparisons=comparisons,worst=worst,common_clean=common)
    a.tree(result,read(ctx['out']/'evaluation/summary.json'),'all metrics/gates');a.tree(changes,read(ctx['out']/'evaluation/changes.json'),'all paired changes')
    write(a.out/'metrics_recompute.json',result)
    return dict(rows=len(rows),summary_groups=len(summaries),comparisons=len(comparisons),changes=len(changes),scientific_status=result['status'],gates=gates,
        main_vs_ordinary=main,pooled=[r for r in summaries if r['class_name']=='pooled' and r['condition'] in ('clean','nonclean')])

def selftest():
    checks=0
    def ok(v):
        nonlocal checks
        assert v;checks+=1
    rng=np.random.default_rng(42);x=rng.normal(size=(12,6));x/=np.linalg.norm(x,axis=1,keepdims=True)
    state={'down.weight':np.zeros((2,6)),'up.weight':np.zeros((6,2))};ok(np.max(abs(adapt(x,state)-x))<1e-15)
    d=cdist(x,x,'sqeuclidean')*.5;ok(np.all(d.diagonal()==0));ok(np.all(d>=0))
    # D0 minima and Da minima may use different reference indices.
    raw=np.array([[1.,2.,3.]]);after=np.array([[3.,1.,2.]])
    ok(float(np.sort(after/raw,axis=1)[0,1])!=float(np.median(after)/np.median(raw)))
    ok(np.argmin(cdist([[0.]],[[1.],[-1.]],'sqeuclidean'),axis=1)[0]==0)
    # Equal distances can yield radically different field-corrected scores.
    ok(1/.25 != 1/2);ok(ordered_top(np.ones(200))==[0,1]);ok(top(np.arange(200))==198.5)
    ok(top(np.zeros(10))==0);ok(quant(range(20),.95)==18.05)
    for c in (.01,.7,3.,100.):
        cal=np.arange(1,21,dtype=float);t=quant(cal,.95);ok(abs(quant(cal/c,.95)-t/c)<1e-12)
        for q in [0.,1.,18.,19.,20.,21.]:ok((q>t)==(q/c>quant(cal/c,.95)))
    # GT unassessable is a separate cell, never an ordinary nonGT rescue.
    for assessable,hit,expected in [(False,False,'unknown'),(True,False,'nonGT'),(True,True,'GT')]:
        got='unknown' if not assessable else ('GT' if hit else 'nonGT');ok(got==expected)
    # Source exclusion removes both unrotated and rotated duplicates of the original.
    groups=np.repeat(np.arange(4),3)
    for i in range(12):
        allowed=np.flatnonzero(groups!=groups[i]);ok(len(allowed)==9 and not np.any(groups[allowed]==groups[i]))
    ok(np.array_equal(np.random.default_rng(0).permutation(12),np.random.Generator(np.random.PCG64(0)).permutation(12)))
    print(json.dumps(dict(status='PASS_SELFTEST',checks=checks,GPU_calls=0,new_encoder_forwards=0)))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--seconds',type=int,default=1800);parser.add_argument('--selftest',action='store_true');args=parser.parse_args()
    if args.selftest:selftest();return
    if not args.run or not args.output:parser.error('--run and --output required')
    if not 0<args.seconds<=1800:parser.error('CPU budget must be 1..1800 seconds')
    a=Audit(args.output,args.seconds)
    try:
        ctx=setup(args.run,a);fit=fit_audit(ctx,a);maps=map_audit(ctx,a);metrics=metrics_audit(ctx,a)
        a.finish(dict(fit=fit,maps=maps,metrics=metrics))
    except BaseException as e:
        write(a.out/'failure.json',dict(status='FAIL',type=type(e).__name__,error=str(e),traceback=traceback.format_exc(),checks=a.checks,numeric_values=a.values,seconds=time.monotonic()-a.start,auditor_sha256=sha(__file__),input_sha256=a.inputs))
        shutil.copyfile(__file__,a.out/'failed_audit_source.py')
        raise
if __name__=='__main__':main()
