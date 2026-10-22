"""Frozen RHPM distance operators: no labels, model loading or cohort fitting."""
import hashlib
import numpy as np
STATES=np.array([.5,.7,.8,.9,1.,1.1,1.2,1.3,1.5])
CORE=np.arange(1,8)
IDENTITY=4
ARMS=tuple('C'+str(i) for i in range(9))

def choose(d,pool,states,trim):
    if len(pool)<64:return np.full(4,IDENTITY),None
    loss=np.sort(d[pool][:,:,states].astype(np.float64),axis=0)[:max(1,int(len(pool)*trim))].mean(0)
    selected=[]
    for row in loss:
        tied=states[row<=row.min()+1e-12]
        selected.append(min(tied,key=lambda a:(abs(STATES[a]-1),STATES[a])))
    return np.array(selected),loss

def maps(distances,keep,seed,category,image,retain=True):
    d=np.asarray(distances)
    if d.shape!=(1024,4,9) or not np.isfinite(d).all():raise ValueError('finite [1024,4,9] required')
    mask=np.asarray(keep,dtype=bool).reshape(1024)
    yy,xx=np.indices((32,32));blocks=((yy>=16)*2+(xx>=16)).ravel()
    valid=np.flatnonzero(mask)
    output={'C0':d[:,:,IDENTITY].min(1),'C1':d[:,:,CORE].min((1,2))}
    audit={};retained={}
    shared,loss=choose(d,valid,CORE,.75)
    output['C2']=d[:,np.arange(4),shared].min(1)
    audit['C2']=dict(states=shared.tolist(),loss=None if loss is None else loss.tolist(),pool=valid.tolist())
    if retain:retained['shared_order']=valid[np.argsort(d[valid],axis=0,kind='stable')].astype(np.int16)
    for arm,states,trim in [('C3',CORE,.75),('C4',CORE,1.),('C5',np.arange(9),.75),('C6',CORE,.75)]:
        result=np.empty(1024,np.float32);audit[arm]=[]
        for block in range(4):
            target=np.flatnonzero(blocks==block);pool=np.flatnonzero(mask&(blocks!=block))
            if arm=='C6':
                pool=np.array(sorted(valid,key=lambda p:hashlib.sha256(f'rhpm-random-v1|{seed}|{category}|{image}|{block}|{p}'.encode()).digest())[:len(pool)],dtype=int)
            chosen,loss=choose(d,pool,states,trim)
            result[target]=d[target[:,None],np.arange(4)[None,:],chosen[None,:]].min(1)
            audit[arm].append(dict(states=chosen.tolist(),pool=pool.tolist(),retained_count=max(1,int(len(pool)*trim)),loss=None if loss is None else loss.tolist(),fallback=len(pool)<64))
            if retain and arm in ('C3','C6'):
                retained[f'{arm}_{block}_order']=pool[np.argsort(d[pool],axis=0,kind='stable')].astype(np.int16)
        output[arm]=result
    # Full sorted IDs store every state's retained prefix; C3/C4/C5 share pools.
    return {k:np.where(mask,v,0).reshape(32,32).astype(np.float32) for k,v in output.items()},audit,retained

def projection_basis(second_moment):
    a=np.asarray(second_moment,dtype=np.float64)
    if a.shape!=(384,384) or not np.isfinite(a).all():raise ValueError('invalid second moment')
    val,vec=np.linalg.eigh((a+a.T)/2)
    ix=np.flatnonzero(val>max(0.,val[-1]*1e-10))[-8:][::-1]
    return vec[:,ix].copy(),val[ix]

def random_basis(rank,category,seed):
    number=int(hashlib.sha256(f'20261023|{category}|{seed}'.encode()).hexdigest()[:16],16)
    return np.linalg.qr(np.random.default_rng(number).normal(size=(384,rank)),mode='reduced')[0]
