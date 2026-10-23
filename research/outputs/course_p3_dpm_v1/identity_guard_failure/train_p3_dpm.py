"""Exact full-bank batched six-arm metric training and normal-only S0 evaluation."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4');os.environ.setdefault('OMP_NUM_THREADS','4')
import sys,time,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from research.course.common import read,save,sha,key,MANIFEST
from research.course.p3_dpm import ARMS,Metric,objective,readouts
from research.course.p3_af import SEEDS,seed_for,top,combine_grids
from scripts.course.run_p3_dpm_data import OUT,WORK,check,gpu,log,old_feature
from scripts.course import run_p3_af as af

class MultiMetric(nn.Module):
    def __init__(self,seed=0,dimension=384,rank=32,count=6):
        super().__init__();m=Metric(dimension,rank,seed)
        self.U=nn.Parameter(m.U.detach()[None].repeat(count,1,1))
        self.V=nn.Parameter(m.V.detach()[None].repeat(count,1,1))
    def forward(self,x):
        xx=x.unsqueeze(0).expand(len(self.U),-1,-1)
        return F.normalize(xx+torch.bmm(torch.bmm(xx,self.V),self.U.transpose(1,2)),dim=-1)
    @torch.no_grad()
    def constrain(self):
        _,a=torch.linalg.qr(self.U,mode='reduced');_,b=torch.linalg.qr(self.V,mode='reduced')
        s=torch.linalg.svdvals(torch.bmm(a,b.transpose(1,2)))[:,0]
        factor=torch.minimum(torch.ones_like(s),.25/s.clamp_min(1e-30))
        self.V.mul_(factor[:,None,None]);return s

def distances(q,b,chunk=4096):
    indices=[]
    with torch.no_grad():
        for block in q.detach().split(chunk,dim=1):indices.append(torch.bmm(block,b.detach().transpose(1,2)).argmax(2))
    idx=torch.cat(indices,dim=1)
    selected=torch.gather(b,1,idx[:,:,None].expand(-1,-1,b.shape[-1]))
    return (1-(q*selected).sum(-1)).clamp_min(0)

def score_maps(model,features,banks,keeps,fit,view_ids,chunk=4096):
    view_ids,inverse=torch.unique(view_ids,sorted=True,return_inverse=True)
    grids=[];count=len(view_ids);n_models=len(model.U)
    for j,size in enumerate([32,48]):
        q=model(features[j][view_ids].reshape(-1,384));b=model(banks[j])
        d=distances(q,b,chunk).reshape(n_models,count,size,size)*keeps[j][view_ids][None]
        if j==0:d=F.interpolate(d.reshape(n_models*count,1,32,32),(48,48),mode='bilinear',align_corners=False).reshape(n_models,count,48,48)
        grids.append((d-fit[j][0])/fit[j][1])
    return ((grids[0]+grids[1])/2)[:,inverse]

def scale(a):
    q=np.quantile(np.asarray(a,dtype=float),[.25,.5,.75]);s=q[2]-q[0]
    if s<=1e-6*max(1.,abs(np.asarray(a)).max()):raise ValueError('DEGENERATE_TRAINING_IQR')
    return [float(q[1]),float(s)]

def load_class(cls):
    groups=check()['splits'][cls];features=[[],[]];keeps=[[],[]];records=[];sources=[];offset=0
    for image in groups['train']+groups['holdout']:
        path=WORK/'synthetic'/cls/key(image);meta=read(path/'metadata.json');counts=[]
        for j,size in enumerate([448,672]):
            a=np.load(path/f'features_{size}.npy');counts.append(len(a))
            features[j].append(torch.from_numpy(a).cuda());k=np.load(path/f'keep_{size}.npy')
            keeps[j].append(torch.from_numpy(k).cuda()[None].expand(len(a),-1,-1))
        assert counts[0]==counts[1]
        masks=np.load(path/'masks.npy')
        for row in meta['records']:
            r=dict(row,views=[offset,offset+1,offset+row['view_index'],offset+row['view_index']+1],
                   mask=torch.from_numpy(masks[row['mask_index']]).cuda().bool())
            records.append(r)
        sources.append(dict(image=image,heldout=image in groups['holdout'],views=[offset,offset+1]))
        offset+=counts[0]
    features=[torch.cat(x) for x in features];keeps=[torch.cat(x) for x in keeps]
    return features,keeps,records,sources

def bank(cls,seed):
    p=af.WORK/'banks'/cls/f'{seed}.npz';assert sha(p)==read(p.with_suffix('.json'))['sha256']
    with np.load(p) as z:return [torch.from_numpy(z[k]).cuda() for k in ['bank','high']]

@torch.no_grad()
def all_maps(model,features,banks,keeps,fit):
    result=[]
    for start in range(0,len(features[0]),16):
        ids=torch.arange(start,min(start+16,len(features[0])),device='cuda')
        result.append(score_maps(model,features,banks,keeps,fit,ids).cpu())
    return torch.cat(result,dim=1)

def freeze_training():
    check();assert read(OUT/'data_receipt.json')['status']=='COMPLETE'
    assert read(OUT/'normal_input_audit.json')['status']=='PASS'
    assert read(OUT/'synthetic_input_audit.json')['status']=='PASS'
    names=['scripts/course/train_p3_dpm.py','tests/test_p3_dpm_training.py','research/course/p3_af.py','research/course/common.py','research/course/models.py']
    if (OUT/'training_protocol.json').exists():
        p=read(OUT/'training_protocol.json')
        for n,h in p['source_sha256'].items():assert sha(ROOT/n)==h,n
        return
    save(OUT/'training_protocol.json',dict(status='FROZEN_BEFORE_FIRST_GRADIENT',
        source_sha256={n:sha(ROOT/n) for n in names},data_protocol_sha256=sha(OUT/'data_protocol.json'),
        steps=1000,batch_groups=8,independent_sources_per_batch=4,arms=list(ARMS),
        rank=32,lr=.001,weight_decay=.01,checkpoint='final1000',chunk=4096,
        scale='40 training originals only; no heldout source in training statistics',
        S0_primary='M5; class results averaged across all three seeds',created_unix=time.time()))

def train():
    freeze_training();gpu();m=read(MANIFEST)
    for cls in m['classes']:
        if all((OUT/'training'/f'{cls}_{s}.json').exists() for s in SEEDS):continue
        features,keeps,records,sources=load_class(cls)
        training=[r for r in records if not r['heldout']]
        lookup={bin_id:{x['image']:[i for i,r in enumerate(training) if r['image']==x['image'] and r['bin']==bin_id] for x in sources if not x['heldout']} for bin_id in range(3)}
        eligible={b:[x for x,ids in lookup[b].items() if len(ids)>=2] for b in range(3)}
        assert min(map(len,eligible.values()))>=4,('INSUFFICIENT_VALID_TRAINING_SOURCES',cls)
        for seed in SEEDS:
            dest=WORK/'models'/f'{cls}_{seed}.pt';receipt=OUT/'training'/f'{cls}_{seed}.json'
            if receipt.exists():assert sha(dest)==read(receipt)['checkpoint_sha256'];continue
            banks=bank(cls,seed);fit=[]
            for name in ['AD','A672']:
                values=[]
                for source in sources:
                    if source['heldout']:continue
                    with np.load(af.raw_path(seed,cls,source['image'],'clean')) as z:values.append(top(z[name]))
                fit.append(scale(values))
            model=MultiMetric(seed_for('dpm-init',cls,seed)).cuda()
            t=time.time();teacher=all_maps(MultiMetric(count=1).cuda(),features,banks,keeps,fit)[0]
            # Identity maps must equal old A under original50 statistics on clean sources.
            oldfit=read(af.OUT/'normal_fits.json')[cls][str(seed)];identity_errors=[]
            with torch.no_grad():
                originalfit=[[oldfit[n]['median'],oldfit[n]['scale']] for n in ['AD','A672']]
                ids=torch.tensor([s['views'][0] for s in sources],device='cuda')
                fresh=score_maps(model,features,banks,keeps,originalfit,ids)[0].cpu().numpy()
                for source,actual in zip(sources,fresh):
                    with np.load(af.raw_path(seed,cls,source['image'],'clean')) as z:expected=combine_grids(z['AD'],z['A672'],oldfit['AD'],oldfit['A672'],48)
                    error=float(abs(actual-expected).max());assert error<2e-4,(cls,seed,error);identity_errors.append(error)
            teacher_values=torch.stack([readouts(teacher[r['views']],r['mask'].cpu()[None].expand(4,-1,-1)) for r in training]).cuda()
            normal_local=[];normal_global=[]
            for source in sources:
                if source['heldout']:continue
                rr=[i for i,r in enumerate(training) if r['image']==source['image']]
                if rr:normal_local.append(float(teacher_values[rr,0,0].median()))
                normal_global.append(float(teacher[source['views'][0]].flatten().topk(23).values.mean()))
            iqr=torch.tensor([scale(normal_local)[1],scale(normal_global)[1]],device='cuda')
            q90=torch.tensor([np.quantile([float(teacher[s['views'][j]].flatten().topk(23).values.mean()) for s in sources if not s['heldout']],.9) for j in [0,1]],device='cuda')
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
            rng=np.random.default_rng(seed_for('dpm-sampling',cls,seed));trace=[];permutation=torch.arange(8,device='cuda').reshape(4,2).flip(1).ravel()
            log('TRAIN_START',class_name=cls,seed=seed,teacher_seconds=time.time()-t,views=len(features[0]),eligible_sources={str(k):len(v) for k,v in eligible.items()})
            begin=time.time()
            for step in range(1000):
                bin_id=step%3;selected=rng.choice(eligible[bin_id],4,replace=False)
                indices=[int(i) for x in selected for i in rng.choice(lookup[bin_id][x],2,replace=False)]
                rr=[training[i] for i in indices]
                view_ids=torch.tensor([v for r in rr for v in r['views']],device='cuda')
                masks=torch.stack([r['mask'] for r in rr])[:,None].expand(-1,4,-1,-1).reshape(32,48,48)
                maps=score_maps(model,features,banks,keeps,fit,view_ids)
                values=torch.stack([readouts(x,masks).reshape(8,4,2) for x in maps])
                losses=[];parts=[]
                for ai,arm in enumerate(ARMS):
                    loss,part=objective(values[ai],teacher_values[indices],arm,iqr,q90,permutation)
                    losses.append(loss);parts.append(part)
                total=torch.stack(losses).sum();assert torch.isfinite(total)
                optimizer.zero_grad(set_to_none=True);total.backward();optimizer.step();spectral=model.constrain()
                if step%50==0 or step==999:
                    row=dict(step=step+1,seconds=time.time()-begin,losses={a:float(x) for a,x in zip(ARMS,losses)},spectral_before_projection=spectral.detach().cpu().tolist(),peak_bytes=torch.cuda.max_memory_allocated())
                    trace.append(row);log('TRAIN',class_name=cls,seed=seed,**row)
            dest.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(state=model.cpu().state_dict(),fit=fit,iqr=iqr.cpu(),q90=q90.cpu(),seed=seed,class_name=cls),dest)
            save(receipt,dict(status='TRAINED_FINAL1000',class_name=cls,seed=seed,steps_per_arm=1000,arms=list(ARMS),
                checkpoint_sha256=sha(dest),fit=fit,loss_iqr=iqr.cpu().tolist(),q90=q90.cpu().tolist(),
                identity_max_error=max(identity_errors),training_sources_eligible={str(k):len(v) for k,v in eligible.items()},
                teacher_seconds=begin-t,training_seconds=time.time()-begin,trace=trace,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                real_GT_access=False,training_protocol_sha256=sha(OUT/'training_protocol.json')))
            del teacher,teacher_values,model,optimizer,banks;torch.cuda.empty_cache()
        del features,keeps,records;torch.cuda.empty_cache()

def evaluate_s0():
    freeze_training();gpu();m=read(MANIFEST);rows=[];details=[];normal_rows=[]
    for cls in m['classes']:
        features,keeps,records,sources=load_class(cls)
        for seed in SEEDS:
            receipt=read(OUT/'training'/f'{cls}_{seed}.json');path=WORK/'models'/f'{cls}_{seed}.pt';assert sha(path)==receipt['checkpoint_sha256']
            state=torch.load(path,map_location='cpu',weights_only=False);model=MultiMetric().cuda();model.load_state_dict(state['state']);banks=bank(cls,seed)
            learned=all_maps(model,features,banks,keeps,state['fit']);identity=MultiMetric(count=1).cuda();teacher=all_maps(identity,features,banks,keeps,state['fit'])[0]
            maps=torch.cat([teacher[None],learned]);names=['M1']+list(ARMS)
            for ai,arm in enumerate(names):
                mm=maps[ai];scores=mm.flatten(1).topk(23,dim=1).values.mean(1).numpy()
                clean_train=[scores[s['views'][0]] for s in sources if not s['heldout']]
                tau=float(np.sort(clean_train)[38]) # ceil((40+1)*.95)=39, strict >.
                holdnormal=[float(scores[v]) for s in sources if s['heldout'] for v in s['views']]
                normal_rows.extend(dict(class_name=cls,seed=seed,arm=arm,image=s['image'],heldout=s['heldout'],view=j,score=float(scores[v]),threshold=tau) for s in sources for j,v in enumerate(s['views']))
                dr=[]
                for r in records:
                    if not r['heldout']:continue
                    value=readouts(mm[r['views']],r['mask'].cpu()[None].expand(4,-1,-1)).numpy()
                    delta=np.stack([value[2]-value[0],value[3]-value[1]])
                    d=dict(class_name=cls,seed=seed,arm=arm,image=r['image'],family=r['family'],bin=r['bin'],index=r['index'],
                        delta_local_clean=float(delta[0,0]),delta_global_clean=float(delta[0,1]),delta_local_transformed=float(delta[1,0]),delta_global_transformed=float(delta[1,1]),
                        clean_detected=bool(value[2,1]>tau),transformed_detected=bool(value[3,1]>tau),threshold=tau)
                    d.update({f'{view}_{level}':float(value[vi,li]) for vi,view in enumerate(['normal','transformed_normal','edited','transformed_edited']) for li,level in enumerate(['local','global'])})
                    dr.append(d);details.append(d)
                novel=[d for d in dr if d['family']=='copy'];assert novel,('NO_UNSEEN_EDITS',cls)
                row=dict(class_name=cls,seed=seed,arm=arm,normal_q90=float(np.quantile(holdnormal,.9)),normal_FP=sum(s>tau for s in holdnormal),normal_N=len(holdnormal),
                    unseen_detection=float(np.mean([d[k] for d in novel for k in ['clean_detected','transformed_detected']])),unseen_count=len(novel),sham_added_FPR=0.,threshold=tau)
                for bin_id in range(3):
                    subset=[d for d in novel if d['bin']==bin_id];assert subset,('NO_UNSEEN_AREA_BIN',cls,bin_id)
                    for level in ['local','global']:
                        row[f'bin{bin_id}_{level}_delta_median']=float(np.median([d[f'delta_{level}_{c}'] for d in subset for c in ['clean','transformed']]))
                rows.append(row)
            log('S0_EVALUATION',class_name=cls,seed=seed)
            del learned,teacher,maps,model,identity,banks;torch.cuda.empty_cache()
        del features,keeps,records;torch.cuda.empty_cache()
    def csvsave(path,values):
        with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    csvsave(OUT/'S0_metrics.csv',rows);csvsave(OUT/'S0_paired_synthetic.csv',details);csvsave(OUT/'S0_normal_scores.csv',normal_rows)
    classes=[]
    for cls in m['classes']:
        old=[r for r in rows if r['class_name']==cls and r['arm']=='M1'];new=[r for r in rows if r['class_name']==cls and r['arm']=='M5']
        oq=np.mean([r['normal_q90'] for r in old]);nq=np.mean([r['normal_q90'] for r in new]);ratio=float(nq/oq) if oq>0 else None
        retained={}
        for bin_id in range(3):
            for level in ['local','global']:
                k=f'bin{bin_id}_{level}_delta_median';o=np.mean([r[k] for r in old]);n=np.mean([r[k] for r in new]);retained[k]=float(n/o) if o>0 else None
        change=float(np.mean([r['unseen_detection'] for r in new])-np.mean([r['unseen_detection'] for r in old]))
        passed=ratio is not None and ratio<=.9 and all(v is not None and v>=.8 for v in retained.values())
        classes.append(dict(class_name=cls,normal_q90_ratio=ratio,retention=retained,unseen_detection_change=change,sham_added_FPR=0.,passed=passed))
    go=sum(c['passed'] for c in classes)>=5 and min(c['unseen_detection_change'] for c in classes)>=-.05
    save(OUT/'S0_gate.json',dict(status='GO' if go else 'NO_GO',classes=classes,passed_classes=sum(c['passed'] for c in classes),
        metric_rows=len(rows),synthetic_rows=len(details),S1='AUTHORIZED_BY_S0' if go else 'NOT_RUN_S0_GATE_FAILED',
        S2='PENDING_S1' if go else 'NOT_RUN_S0_GATE_FAILED',S3='PENDING_S1' if go else 'NOT_RUN_S0_GATE_FAILED',
        real_GT_decodes=0,warning='normal-source/synthetic qualification only, not real anomaly performance'))

if __name__=='__main__':globals()[sys.argv[1]]()
