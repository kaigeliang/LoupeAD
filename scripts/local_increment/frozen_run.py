"""Inference-only continuation of frozen adapters after an explicitly authorized proxy stop."""
import argparse, hashlib, json, os, sys, time, traceback
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='2'
os.environ['XFORMERS_DISABLED']='1'
import numpy as np
import torch
from core import Adapter, TRAIN_ARMS, ARMS, nearest, top1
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
    training_root=Path(p['training_root']);oldtrain=training_root/'attempt01'
    require(p['stage']=='FROZEN_CHECKPOINT_DIAGNOSTIC' and p['new_optimizer_updates']==0,'inference-only authorization')
    for rel,h in p['training_bindings'].items():bind(training_root/rel,h)
    for rel,h in read(training_root/'contract.json')['files'].items():bind(training_root/rel,h)
    trseal=read(oldtrain/'training_seal.json')
    require(trseal['status']=='PROXY_COLLAPSE_STOP','original stop preserved')
    require(sha(oldtrain/'training.json')==trseal['training_sha256'],'old training metadata')
    training=read(oldtrain/'training.json')
    require(len(training)==8 and {(r['class_name'],r['arm']) for r in training}=={(c,a) for c in p['classes'] for a in TRAIN_ARMS},'all frozen checkpoints')
    trained={c:{} for c in p['classes']};checkpoint_records=[];banks={}
    for row in training:
        file=oldtrain/row['checkpoint'];bind(file,row['sha256'])
        require(row['sha256']==p['checkpoint_sha256'][row['class_name']+'/'+row['arm']],'explicit selected checkpoint')
        ck=torch.load(file,map_location='cpu',weights_only=True)
        require(ck['updates']==p['updates'] and row['history'][-1]['step']==p['updates']-1,'unchanged last checkpoint')
        adapter=Adapter(rank=p['rank']).cuda();adapter.load_state_dict(ck['adapter'],strict=True)
        adapter.eval().requires_grad_(False)
        require(not adapter.training and not any(v.requires_grad for v in adapter.parameters()),'frozen adapter')
        trained[row['class_name']][row['arm']]=adapter
        checkpoint_records.append(dict(class_name=row['class_name'],arm=row['arm'],file=str(file),sha256=row['sha256'],original_updates=ck['updates']))
    for cls in p['classes']:
        br=bm[cls];bind(parent/br['file'],br['sha256'])
        with np.load(parent/br['file']) as z:banks[cls]={k:torch.from_numpy(z[k].copy()).cuda() for k in ('mid','deep')}
    write(out/'checkpoint_receipt.json',dict(status='FROZEN_CHECKPOINTS_LOADED_BEFORE_QUERY',
        training_root=str(training_root),original_training_status=trseal['status'],
        training_seal_sha256=sha(oldtrain/'training_seal.json'),training_sha256=sha(oldtrain/'training.json'),
        checkpoints=checkpoint_records,new_optimizer_updates=0,
        authorization='User explicitly authorized diagnostic evaluation after the proxy stop; no retraining or tuning'))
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
        updates=0,original_training_updates=4800,seconds=time.monotonic()-start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),bindings=bindings,
        files={f:sha(out/f) for f in ('predictions.json','thresholds.json','parity.json','costs.json','array_manifest.json','checkpoint_receipt.json','qualification.json','forwards.jsonl')},
        contract_sha256=sha(root/'contract.json'),protocol_sha256=sha(root/'protocol.json')))
    print(json.dumps(dict(status='SEALED_PRE_GT',forwards=forwards,seconds=time.monotonic()-start)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args()
    try:run(args.root.resolve())
    except Exception as e:
        write(args.root/'failure.json',dict(status='STOPPED',error=repr(e),traceback=traceback.format_exc()));raise
