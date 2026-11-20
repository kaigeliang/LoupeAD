"""Frozen reference-only local contraction fit and sealed cache prediction.

No encoder, optimizer, query labels, GT, or calibration fitting of local fields.
Usage: run.py --root <new run containing protocol.json and source/run.py>.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

NEW=('local_contraction','local_density','shuffle_contraction','global_contraction')
CONTROL=('official','ordinary_top','raw_two_layer')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def top(x):
    k=max(1,len(x)//100);return float(np.sort(np.asarray(x,np.float64))[-k:].mean())
def adapt(x,state):
    v=F.gelu(x@state['down.weight'].T,approximate='none')
    return F.normalize(x+v@state['up.weight'].T,dim=-1)
@torch.inference_mode()
def nearest(q,b,guard=lambda:None):
    ds=[];ix=[];bn=(b*b).sum(1)[None,:]
    for i in range(0,len(q),256):
        guard();v=q[i:i+256];d=((v*v).sum(1)[:,None]+bn-2*(v@b.T)).clamp_min_(0)*.5
        val,idx=d.min(1);ds.append(val.cpu().numpy());ix.append(idx.cpu().numpy())
    return np.concatenate(ds),np.concatenate(ix)

def run(root):
    p=read(root/'protocol.json');assert p['status']=='FROZEN';assert list(NEW)==p['new_arms']
    contract=read(root/'contract.json')
    for f,h in contract['files'].items():assert sha(root/f)==h
    out=root/'attempt01';out.mkdir();(out/'maps').mkdir();(out/'fit').mkdir();start=time.monotonic();bound={};arrays={}
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats();device='cuda:0'
    def guard():
        assert time.monotonic()-start<p['wall_seconds'],'time cap'
        assert torch.cuda.max_memory_allocated()<p['gpu_bytes'],'memory cap'
    def bind(f,h):
        f=Path(f)
        if str(f) not in bound:assert sha(f)==h,str(f);bound[str(f)]=h
    def array(rel,**values):
        f=out/rel;assert not f.exists();np.savez_compressed(f,**values);arrays[rel]=sha(f);return rel
    oldroot=Path(p['frozen_root']);old=oldroot/'attempt01'
    bind(oldroot/'protocol.json',p['frozen_protocol_sha256']);op=read(oldroot/'protocol.json')
    bind(old/'prediction_seal.json',p['frozen_seal_sha256']);oldseal=read(old/'prediction_seal.json')
    assert oldseal['status']=='SEALED_PRE_GT'
    for f,h in oldseal['files'].items():bind(old/f,h)
    records=read(old/'predictions.json');oldtau=read(old/'thresholds.json');oi=op['arms'].index('ordinary_top')
    parent=Path(op['parent'])
    for f in ('bank_manifest.json','feature_manifest.json'):bind(parent/f,op['parent_sha256'][f])
    bm=read(parent/'bank_manifest.json');fm={r['file']:r['sha256'] for r in read(parent/'feature_manifest.json')}
    cps=read(old/'checkpoint_receipt.json')['checkpoints'];fits={};models={};fitstats=[];parities=[]
    # Finish every field using reference sources ONLY, before processing calibration/query features.
    for cls in p['classes']:
        cp=next(r for r in cps if r['class_name']==cls and r['arm']=='ordinary');bind(cp['file'],op['checkpoint_sha256'][cls+'/ordinary'])
        ck=torch.load(cp['file'],map_location='cpu',weights_only=True);assert ck['updates']==600
        state={k:v.to(device=device,dtype=torch.float64) for k,v in ck['adapter'].items()}
        bmeta=next(r for r in bm if r['class_name']==cls and r['seed']==0);bind(parent/bmeta['file'],bmeta['sha256'])
        bank=load(parent/bmeta['file'])['deep'];groups=[];parts=[]
        for block in bmeta['blocks']:
            bind(parent/block['feature_file'],fm[block['feature_file']]);v=load(parent/block['feature_file'])['deep'];parts.append(v);groups.extend([block['image']]*len(v))
        assert np.array_equal(bank,np.concatenate(parts));del parts
        names=sorted(set(groups));assert len(names)==4
        assert set(names).isdisjoint(r['id'] for r in records)
        g=np.array([names.index(n) for n in groups],np.int64);b=torch.from_numpy(bank).to(device=device,dtype=torch.float64);a=adapt(b,state)
        raw=np.full((len(bank),4),np.nan,np.float64);ad=raw.copy()
        for target in range(4):
            targetidx=np.flatnonzero(g==target);otheridx=np.flatnonzero(g!=target)
            # Every query token excludes its own source and every rotation of it.
            raw[otheridx,target]=nearest(b[otheridx],b[targetidx],guard)[0]
            ad[otheridx,target]=nearest(a[otheridx],a[targetidx],guard)[0]
        valid=~np.isnan(raw);assert valid.sum()==3*len(bank);eps=p['epsilon']
        assert np.all(raw[valid]>eps) and np.all(ad[valid]>eps),'degenerate cross-source distances'
        c=np.nanmedian(ad/np.maximum(raw,eps),axis=1);density=np.nanmedian(ad,axis=1)
        assert np.all(c>eps) and np.all(density>eps) and np.isfinite(c).all()
        perm=np.random.Generator(np.random.PCG64(p['shuffle_seed'])).permutation(len(c));globalc=float(np.median(c))
        file=array('fit/'+cls+'.npz',raw=raw,adapted=ad,source_index=g,contraction=c,density=density,permutation=perm)
        fits[cls]=(c,density,c[perm],globalc);models[cls]=(b,a,state)
        fitstats.append(dict(class_name=cls,reference_sources=names,tokens=len(bank),file=file,sha256=arrays[file],global_contraction=globalc,
            contraction_quantiles=np.quantile(c,[0,.01,.5,.99,1]).tolist(),density_quantiles=np.quantile(density,[0,.01,.5,.99,1]).tolist()))
        print('FIT '+cls,flush=True)
    save(out/'fit_seal.json',dict(status='REFERENCE_ONLY_FIT_SEALED',protocol_sha256=sha(root/'protocol.json'),contract_sha256=sha(root/'contract.json'),fits=fitstats,inputs=dict(bound)))
    predictions=[];tau={c:{a:oldtau[c][a] for a in CONTROL} for c in p['classes']};maxerr=0.;processed=0
    # Calibration gets its own threshold seal before any query feature processing.
    for role in ('cal','query'):
        for r in records:
            if r['role']!=role:continue
            guard();bind(old/r['feature_file'],r['feature_sha256']);bind(old/r['file'],r['sha256'])
            z=load(old/r['feature_file']);m=load(old/r['file']);keep=m['keep'].astype(bool);c,den,shuf,gc=fits[r['class_name']];b,a,state=models[r['class_name']]
            with torch.inference_mode():
                q=adapt(torch.from_numpy(z['deep']).to(device=device,dtype=torch.float64),state);d,idx=nearest(q,a,guard)
            err=float(np.max(np.abs(d[keep]-m['maps'][oi,keep])));assert err<2e-5,'old map parity';maxerr=max(maxerr,err)
            # Fixed saved distances keep ordinary baseline exact; fresh NN only supplies local field identity.
            base=m['maps'][oi].astype(np.float64);maps=np.stack([base/c[idx],base/den[idx],base/shuf[idx],base/gc]);maps[:,~keep]=0
            scores={a0:r['scores'][op['arms'].index(a0)] for a0 in CONTROL};scores.update({arm:top(maps[j]) for j,arm in enumerate(NEW)})
            assert abs(scores['global_contraction']-scores['ordinary_top']/gc)<1e-12
            rel=array('maps/'+Path(r['file']).name,maps=maps,nn=idx,keep=keep,grid_hw=z['grid_hw'])
            predictions.append(dict(id=r['id'],class_name=r['class_name'],role=role,condition=r['condition'],scores=scores,file=rel,sha256=arrays[rel]))
            processed+=1
            if processed%100==0:print('PREDICT '+str(processed),flush=True)
        if role=='cal':
            for cls in p['classes']:
                cal=[r for r in predictions if r['class_name']==cls];assert len(cal)==20
                for arm in NEW:tau[cls][arm]=float(np.quantile([r['scores'][arm] for r in cal],.95,method='linear'))
                assert abs(tau[cls]['global_contraction']-tau[cls]['ordinary_top']/fits[cls][3])<1e-12
            save(out/'thresholds.json',tau)
            save(out/'threshold_seal.json',dict(status='CAL_ONLY_SEALED_BEFORE_QUERY',fit_seal_sha256=sha(out/'fit_seal.json'),thresholds_sha256=sha(out/'thresholds.json'),cal_predictions=predictions.copy()))
    assert len(predictions)==936 and len({(r['id'],r['condition']) for r in predictions})==936
    for r in predictions:
        cls=r['class_name'];assert (r['scores']['ordinary_top']>tau[cls]['ordinary_top'])==(r['scores']['global_contraction']>tau[cls]['global_contraction'])
    for f,h in bound.items():assert sha(f)==h
    guard();save(out/'predictions.json',predictions);save(out/'array_manifest.json',arrays)
    save(out/'costs.json',dict(encoder_forwards=0,optimizer_updates=0,cached_feature_GPU_retrieval=True,seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),max_ordinary_map_error=maxerr,inputs_rehashed=len(bound),device=torch.cuda.get_device_name()))
    files={f.name:sha(f) for f in out.glob('*.json')}
    save(out/'prediction_seal.json',dict(status='SEALED_PRE_EVALUATION',protocol_sha256=sha(root/'protocol.json'),contract_sha256=sha(root/'contract.json'),files=files,bindings=bound,GT_decodes=0,encoder_forwards=0,optimizer_updates=0))
    print('SEALED',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);args=parser.parse_args();run(args.root)
