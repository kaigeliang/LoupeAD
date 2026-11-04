"""One bounded normal-only adapter experiment; query GT is never decoded here."""
import argparse, hashlib, json, os, sys, time, traceback
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
os.environ['XFORMERS_DISABLED']='1'
import numpy as np
import torch
from core import Adapter, TRAIN_ARMS, ARMS, losses, nearest, edit, inverse_grid, top1
from acquisition_state import transform, MEAN, STD, CONDITIONS


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''): h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def require(v,m):
    if not v:raise ValueError(m)


def run(root):
    p=read(root/'protocol.json');contract=read(root/'contract.json')
    require(p['status']=='FROZEN' and p['arms']==list(ARMS),'protocol state/arms')
    for rel,h in contract['files'].items():require(sha(root/rel)==h,'source '+rel)
    out=root/'attempt01';out.mkdir();start=time.monotonic();forwards=0;bindings={};files=[]
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    def guard():
        require(time.monotonic()-start<p['wall_seconds'],'global wall cap')
        require(torch.cuda.max_memory_allocated()<p['gpu_bytes'],'GPU allocation cap')
    def bind(path,h):
        path=Path(path)
        if str(path) not in bindings: require(sha(path)==h,'input '+str(path));bindings[str(path)]=h
    def save_np(rel,**arrays):
        f=out/rel;f.parent.mkdir(parents=True,exist_ok=True);require(not f.exists(),'fresh array')
        np.savez_compressed(f,**arrays);files.append(dict(file=rel,sha256=sha(f)));return rel
    def encode(t,why):
        nonlocal forwards
        guard();require(forwards<p['forward_cap'],'forward cap');forwards+=1
        with (out/'forwards.jsonl').open('a') as f:f.write(json.dumps(dict(n=forwards,reason=why))+'\n')
        with torch.inference_mode():a=model.model.get_intermediate_layers(t[None].cuda(),n=[5,11],norm=True)
        mid=a[0][0].cpu().numpy();raw=a[1][0].cpu().numpy();deep=raw.copy()
        faiss.normalize_L2(mid);faiss.normalize_L2(deep);return mid,deep,raw
    def tensor(rgb):return torch.from_numpy(np.ascontiguousarray((rgb.transpose(2,0,1)-MEAN)/STD))
    parent=Path(p['parent']);old=Path(p['acquisition']);data=Path(p['data_root'])
    for rel,h in p['parent_sha256'].items():bind(parent/rel,h)
    for rel,h in p['acquisition_sha256'].items():bind(old/rel,h)
    pp=read(parent/'protocol.json');asset=Path(pp['asset_root'])
    for rel,h in pp['asset_sha256'].items():bind(asset/rel,h)
    co=read(parent/'cohort.json');meta=[r for r in read(parent/'predictions/manifest.json') if r['seed']==0]
    fm={r['file']:r['sha256'] for r in read(parent/'feature_manifest.json')}
    bm={r['class_name']:r for r in read(parent/'bank_manifest.json') if r['seed']==0}
    old_records={(r['id'],r['condition']):r for r in read(old/'predictions.json')}
    old_tau=read(old/'thresholds.json');raw_control=read(root/'raw_control.json')
    refs={c:co['references'][c]['0'] for c in p['classes']}
    require(len(meta)==168 and len({r['id'] for r in meta})==168,'meta')
    require({x for v in refs.values() for x in v}.isdisjoint(r['id'] for r in meta),'source isolation')
    require(all(r['label']==0 for r in meta if r['role']=='cal'),'normal calibration')
    sys.path.insert(0,str(asset/'scripts/p1'))
    from run_rotref_minimal import load_frozen_model
    import cv2,faiss
    faiss.omp_set_num_threads(2);model=load_frozen_model('cuda:0',dict(smaller_edge=448))
    require(not model.model.training and not any(v.requires_grad for v in model.model.parameters()),'frozen encoder')
    def cache(file):
        bind(parent/file,fm[file])
        with np.load(parent/file) as z:return {k:z[k].copy() for k in z.files}
    def prep(name):
        bind(data/name,co['identities'][name]['sha256'])
        return model.prepare_image(cv2.cvtColor(cv2.imread(str(data/name)),cv2.COLOR_BGR2RGB))
    qualification=[]
    for cls in p['classes']:
        for r in sorted([r for r in meta if r['role']=='cal' and r['class_name']==cls],key=lambda r:r['id'])[:2]:
            t,hw=prep(r['id']);m,d,raw=encode(t,'qualification|'+r['id']);z=cache(r['feature_file'])
            err=max(float(abs(a-z[k]).max()) for a,k in ((m,'mid'),(d,'deep'),(raw,'raw_deep')))
            require(err<=2e-5,'encoder parity');qualification.append(dict(id=r['id'],error=err))
    write(out/'qualification.json',dict(status='PASS',checks=qualification))
    # Prepare only K4-derived fitting/validation arrays, before accessing any query values.
    proxies={};banks={};proxy_meta=[]
    for ci,cls in enumerate(p['classes']):
        br=bm[cls];bind(parent/br['file'],br['sha256'])
        with np.load(parent/br['file']) as z:banks[cls]={k:torch.from_numpy(z[k].copy()).cuda() for k in ('mid','deep')}
        small=[];owner=[];clean={}
        for ri,name in enumerate(refs[cls]):
            parts=[]
            for block in br['blocks']:
                if block['image']!=name:continue
                f=cache(block['feature_file']);parts.append(f['deep'])
                if block['angle']==0:clean[name]=f['deep']
            full=np.concatenate(parts);ix=np.linspace(0,len(full)-1,p['train_bank_per_source'],dtype=int)
            small.append(full[ix]);owner.extend([ri]*len(ix))
        bank=torch.from_numpy(np.concatenate(small)).cuda();owner=np.array(owner)
        proxies[cls]=dict(bank=bank,owner=owner,train=[],validation=[],heldout=[],sham=[])
        for ri,name in enumerate(refs[cls]):
            t,hw=prep(name);hw=tuple(hw);rgb=(t.numpy()*STD+MEAN).transpose(1,2,0)
            for split,count in [('train',8),('validation',4),('heldout',4),('sham',1)]:
                for j in range(count):
                    seed=20261104+ci*100000+ri*1000+{'train':0,'validation':100,'heldout':200,'sham':300}[split]+j
                    rng=np.random.default_rng(seed);kind=('copy' if j%2==0 else 'line') if split in ('train','validation') else ('smooth' if split=='heldout' else 'sham')
                    e,region,center,desc=edit(rgb,kind,rng)
                    gamma,blur,k=p['train_transforms'][j%len(p['train_transforms'])]
                    if split=='sham': fe=clean[name]
                    else:_,fe,_=encode(tensor(e),cls+'|'+name+'|'+split+'|'+str(j)+'|edit')
                    tx=torch.rot90(tensor(transform(rgb,gamma,blur)),k,(-2,-1)).contiguous()
                    te=torch.rot90(tensor(transform(e,gamma,blur)),k,(-2,-1)).contiguous()
                    _,ft,_=encode(tx,name+'|'+split+'|'+str(j)+'|normalT')
                    if split=='sham': fte=ft.copy()
                    else:_,fte,_=encode(te,name+'|'+split+'|'+str(j)+'|editT')
                    ft=inverse_grid(ft,hw,k);fte=inverse_grid(fte,hw,k)
                    arrays=np.stack((clean[name],fe,ft,fte))
                    rel='proxies/'+cls+'_'+str(ri)+'_'+split+'_'+str(j)+'.npz'
                    save_np(rel,data=arrays,region=region,center=center,grid_hw=hw)
                    info=dict(class_name=cls,source=name,source_index=ri,split=split,j=j,seed=seed,transform=[gamma,blur,k],edit=desc,file=rel)
                    proxy_meta.append(info)
                    proxies[cls][split].append(dict(data=torch.from_numpy(arrays).cuda(),region=torch.from_numpy(region).cuda(),center=torch.from_numpy(center).cuda(),source_index=ri,file=rel))
    write(out/'proxy_manifest.json',proxy_meta)
    trained={};histories=[];proxy_results=[];collapse=False
    def proxy_metrics(adapter,entry,bank):
        with torch.no_grad():
            x,e,t,te=entry['data'];gx,ge,gt,gte=[adapter(z) for z in (x,e,t,te)]
            r=entry['region'];delta=e-x;pred=gte-gt
            energy=float((delta[r]**2).sum(-1).mean());einv=float(((t-x)**2).sum(-1).mean())
            dist=nearest(gt,adapter(bank));base=nearest(t,bank)
            return dict(inv=float(((gt-gx)**2).sum(-1).mean()),base_inv=einv,delta_energy=energy,
                delta_retained_energy=float((pred[r]**2).sum(-1).mean()),delta_error=float(((pred[r]-delta[r])**2).sum(-1).mean()),
                delta_dot=float((pred[r]*delta[r]).sum(-1).mean()),tail=float(dist.topk(max(1,int(len(dist)*.01))).values.mean()),
                base_tail=float(base.topk(max(1,int(len(base)*.01))).values.mean()))
    for cls in p['classes']:
        pr=proxies[cls];trained[cls]={}
        for arm in TRAIN_ARMS:
            guard();torch.manual_seed(p['seed']);adapter=Adapter(rank=p['rank']).cuda()
            head=torch.nn.Linear(384,1).cuda() if arm=='synthetic' else None
            opt=torch.optim.Adam(list(adapter.parameters())+([] if head is None else list(head.parameters())),lr=p['lr'])
            rng=np.random.default_rng(p['seed']);history=[]
            for step in range(p['updates']):
                guard();idx=int(rng.integers(len(pr['train'])));entry=pr['train'][idx]
                reg=entry['region'];indices=np.unique(np.concatenate((rng.choice(len(reg),p['train_normal_tokens'],replace=False),np.flatnonzero(reg.cpu().numpy()))))
                ix=torch.as_tensor(indices,device='cuda');arr=entry['data'][:,ix];r=reg[ix];c=entry['center'][ix]
                target=None
                if arm=='shuffled':
                    other=pr['train'][(idx+8)%len(pr['train'])];delta=other['data'][1]-other['data'][0]
                    donor=delta[other['region']];di=torch.arange(len(ix),device='cuda')%len(donor)
                    require(bool((donor.norm(dim=-1)>1e-8).all()),'shuffled donor direction nonzero')
                    target=torch.nn.functional.normalize(donor[di],dim=-1)*(arr[1]-arr[0]).norm(dim=-1,keepdim=True)
                bank=pr['bank'][torch.as_tensor(pr['owner']!=entry['source_index'],device='cuda')]
                ls=losses(adapter,arr,bank,r,c,target=target,classifier=head)
                total=ls['inv']+p['tail_weight']*ls['tail']+p['anchor_weight']*ls['anchor']
                if arm in ('protected','shuffled'):total=total+p['preserve_weight']*ls['preserve']
                if arm=='synthetic':total=total+p['classification_weight']*ls['classification']
                require(bool(torch.isfinite(total)),'finite loss');opt.zero_grad();total.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(),10.);opt.step()
                if step%100==0 or step==p['updates']-1:
                    h=dict(step=step,total=float(total),**{k:float(v) for k,v in ls.items()});history.append(h)
                    print(json.dumps(dict(stage='train',class_name=cls,arm=arm,**h)),flush=True)
            adapter.eval();trained[cls][arm]=adapter
            path=out/'checkpoints'/f'{cls}_{arm}.pt';path.parent.mkdir(exist_ok=True)
            torch.save(dict(adapter=adapter.state_dict(),head=None if head is None else head.state_dict(),updates=p['updates']),path)
            histories.append(dict(class_name=cls,arm=arm,history=history,checkpoint=str(path.relative_to(out)),sha256=sha(path)))
            for split in ('validation','heldout','sham'):
                values=[]
                for ent in pr[split]:
                    bank=pr['bank'][torch.as_tensor(pr['owner']!=ent['source_index'],device='cuda')]
                    values.append(proxy_metrics(adapter,ent,bank))
                agg={k:float(np.mean([v[k] for v in values])) for k in values[0]}
                agg['energy_ratio']=agg['delta_retained_energy']/max(agg['delta_energy'],1e-12)
                agg['relative_error']=agg['delta_error']/max(agg['delta_energy'],1e-12)
                agg['directional_retention']=agg['delta_dot']/max(agg['delta_energy'],1e-12)
                proxy_results.append(dict(class_name=cls,arm=arm,split=split,**agg,per_proxy=values))
                if arm=='protected' and split!='sham' and agg['inv']<agg['base_inv'] and agg['energy_ratio']<.5:collapse=True
    write(out/'training.json',histories);write(out/'proxy_metrics.json',proxy_results)
    write(out/'training_seal.json',dict(status='PROXY_COLLAPSE_STOP' if collapse else 'FROZEN_BEFORE_QUERY',
        training_sha256=sha(out/'training.json'),proxy_metrics_sha256=sha(out/'proxy_metrics.json'),
        proxy_manifest_sha256=sha(out/'proxy_manifest.json'),forwards=forwards,seconds=time.monotonic()-start))
    require(not collapse,'protected proxy collapse; stop before queries')
    records=[];parity=[];costs=[]
    for cls in p['classes']:
        adapted={}
        with torch.no_grad():
            for arm in TRAIN_ARMS:adapted[arm]=trained[cls][arm](banks[cls]['deep'])
        for r in sorted([r for r in meta if r['class_name']==cls],key=lambda r:(r['role']!='cal',r['id'])):
            guard();t,hw=prep(r['id']);hw=tuple(hw);rgb=(t.numpy()*STD+MEAN).transpose(1,2,0);cached=cache(r['feature_file'])
            bind(parent/'predictions'/r['file'],r['sha256'])
            with np.load(parent/'predictions'/r['file']) as z:oldmean=z['grid_scores'][1].copy()
            for cond,g,b,ang in CONDITIONS[:1] if r['role']=='cal' else CONDITIONS:
                oldrow=old_records[r['id'],cond];bind(old/oldrow['file'],oldrow['sha256'])
                with np.load(old/oldrow['file']) as z:views=z['views'].copy();keep=z['keep'].copy().ravel()
                oldd=views[0,0].copy().reshape(-1);oldd[~keep]=0
                tic=time.monotonic()
                if cond=='clean':mid,deep,raw=cached['mid'],cached['deep'],cached['raw_deep']
                else:mid,deep,raw=encode(tensor(transform(rgb,g,b,ang)),r['id']+'|'+cond)
                np.random.seed(0);freshkeep=np.asarray(model.compute_background_mask(raw,hw,threshold=10,masking_type=True),bool).ravel()
                require(np.array_equal(freshkeep,keep),'observed PCA keep parity')
                with torch.no_grad():
                    q=torch.from_numpy(deep).cuda();qm=torch.from_numpy(mid).cuda()
                    fresh=nearest(q,banks[cls]['deep']).cpu().numpy();dm=nearest(qm,banks[cls]['mid']).cpu().numpy()
                    err=float(abs(fresh[keep]-oldd[keep]).max());require(err<=2e-5,'baseline distance parity')
                    parity.append(dict(id=r['id'],condition=cond,error=err))
                    # Preserve old float32 independent mean -> FP64 middle recovery on clean.
                    if cond=='clean':midrecover=np.maximum(2*oldmean.ravel().astype(np.float64)-oldd,0)
                    else:midrecover=np.maximum(2*((fresh.astype(np.float32)+dm.astype(np.float32))*.5).astype(np.float64)-fresh,0)
                    dual=np.sqrt(oldd.astype(np.float64)*midrecover);dual[~keep]=0
                    if cond=='clean':require(abs(float(dual.max())-raw_control['scores'][r['id']])<1e-12,'historical rawdual exact')
                    rawmax=float(oldd.max());scores=[oldrow['scores'][0],rawmax,float(dual.max()),oldrow['scores'][1],oldrow['scores'][8]]
                    rotmap=views[:,0].astype(np.float64).mean(0).ravel();rotmap[~keep]=0
                    maps=[oldd,oldd,dual,rotmap,rotmap]
                    for arm in TRAIN_ARMS:
                        amap=nearest(trained[cls][arm](q),adapted[arm]).cpu().numpy().astype(np.float64);amap[~keep]=0
                        maps.extend([amap,amap]);scores.extend([top1(amap),float(amap.max())])
                torch.cuda.synchronize();costs.append(dict(id=r['id'],condition=cond,seconds=time.monotonic()-tic,fresh_encoder=cond!='clean'))
                name=hashlib.sha256((r['id']+'|'+cond).encode()).hexdigest()[:24]+'.npz'
                ff=save_np('features/'+name,deep=deep,mid=mid,raw_deep=raw,grid_hw=hw)
                mf=save_np('maps/'+name,maps=np.stack(maps),keep=keep,grid_hw=hw)
                records.append(dict(id=r['id'],class_name=cls,role=r['role'],condition=cond,scores=scores,
                    file=mf,sha256=sha(out/mf),feature_file=ff,feature_sha256=sha(out/ff),grid_hw=list(hw)))
            print(json.dumps(dict(stage='predict',id=r['id'],records=len(records),forwards=forwards,seconds=time.monotonic()-start)),flush=True)
    thresholds={}
    for cls in p['classes']:
        cal=[r for r in records if r['class_name']==cls and r['role']=='cal'];require(len(cal)==20,'cal20')
        thresholds[cls]={arm:float(np.quantile([r['scores'][j] for r in cal],.95,method='linear')) for j,arm in enumerate(ARMS)}
        thresholds[cls]['raw_two_layer']=max(r['scores'][2] for r in cal)
        require(abs(thresholds[cls]['raw_two_layer']-raw_control['thresholds'][cls])<1e-12,'historical rawdual threshold')
        for a,oa in [('official','official'),('rotation_map_mean','rotation4'),('rotation_score_mean','rotation_score_mean')]:
            require(abs(thresholds[cls][a]-old_tau[cls][oa])<1e-12,'old threshold exact')
    require(len(records)==936,'full observations')
    require(forwards==p['expected_forwards'],'exact forward ledger count')
    write(out/'predictions.json',records);write(out/'thresholds.json',thresholds);write(out/'parity.json',parity);write(out/'costs.json',costs)
    for f,h in bindings.items():require(sha(f)==h,'input mutation')
    guard();write(out/'array_manifest.json',files)
    write(out/'prediction_seal.json',dict(status='SEALED_PRE_GT',GT_decodes=0,records=len(records),forwards=forwards,
        updates=p['updates']*len(TRAIN_ARMS)*len(p['classes']),seconds=time.monotonic()-start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),bindings=bindings,
        files={f:sha(out/f) for f in ('predictions.json','thresholds.json','parity.json','costs.json','array_manifest.json','training_seal.json','forwards.jsonl')},
        contract_sha256=sha(root/'contract.json'),protocol_sha256=sha(root/'protocol.json')))
    print(json.dumps(dict(status='SEALED_PRE_GT',forwards=forwards,seconds=time.monotonic()-start)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args()
    try:run(args.root.resolve())
    except Exception as e:
        write(args.root/'failure.json',dict(status='STOPPED',error=repr(e),traceback=traceback.format_exc()));raise
