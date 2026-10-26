"""Independent-formula CPU metric/split audit of the frozen labeled probe."""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rank_auc(y,z):
    a=z[y==1,None];b=z[y==0][None,:]
    return float(np.mean((a>b)+.5*(a==b)))
def partial_auc(y,z):
    order=np.argsort(-z,kind='stable');zz=z[order];yy=y[order];end=np.r_[np.flatnonzero(np.diff(zz)),len(zz)-1]
    tp=np.r_[0,np.cumsum(yy)[end]]/sum(y);fp=np.r_[0,np.cumsum(1-yy)[end]]/sum(1-y)
    stop=int(np.searchsorted(fp,.05,side='right'));f=np.r_[fp[:stop],.05];t=np.r_[tp[:stop],np.interp(.05,fp[stop-1:stop+1],tp[stop-1:stop+1])]
    area=float(np.sum(np.diff(f)*(t[1:]+t[:-1])/2));return .5*(1+(area-.5*.05**2)/(.05-.5*.05**2))

def audit(stage,out):
    assert not out.exists();p=read(stage/'protocol.json');rec=read(stage/'run/receipt.json')
    for base,art in [(stage,p['artifacts']),(stage/'run',rec['artifacts'])]:
        for n,h in art.items():assert sha(base/n)==h
    assert sha(stage/'protocol.json')==rec['protocol_sha256'];rows=read(stage/'rows.json');X=np.load(stage/'matrix.npz')['X'];arms=p['arms'];scores=np.load(stage/'run/scores.npz')
    assert X.shape==(11520,42);y=np.array([r['label'] for r in rows]);small=np.array([r['has_small'] for r in rows]);hits=np.array([r['small_hits'] for r in rows])
    partitions=read(stage/'run/split_audit.json');seen={}
    for split in partitions:
        a,b=set(split['train_originals']),set(split['test_originals']);assert not a&b and len(a|b)==960
        if split['regime']=='LOCO':assert not set(split['train_classes'])&set(split['test_classes'])
        for image in b:
            k=split['regime'],image;assert k not in seen;seen[k]=split['group']
    assert len(seen)==1920
    for regime in ('GROUP5','LOCO'):
        for r in rows:assert seen[regime,r['image']]==str(r['fold'] if regime=='GROUP5' else r['class_name'])
    with (stage/'run/metrics.csv').open() as f:metrics=list(csv.DictReader(f))
    maximum=0.;checks=0
    for m in metrics:
        ii=np.array([i for i,r in enumerate(rows) if (r['class_name'],r['seed'],r['condition'])==(m['class_name'],int(m['seed']),m['condition'])]);yy=y[ii];ss=small[ii];z=scores[m['regime']][ii,arms.index(m['arm'])];selected=(yy==0)|ss
        for name,value in [('AUROC',rank_auc(yy,z)),('small_AUROC',rank_auc(yy[selected],z[selected])),('pAUROC05',partial_auc(yy,z))]:
            maximum=max(maximum,abs(value-float(m[name])));checks+=1
        neg=sorted(z[yy==0]);tau=neg[(95*len(neg)+99)//100-1];dd=z>tau;assert tau==float(m['oracle_threshold'])
        for name,value in [('FP',sum(dd&(yy==0))),('FN',sum(~dd&(yy==1))),('small_FN',sum(~dd&ss)),('gated_small_hits',sum(dd*hits[ii]))]:assert int(value)==int(m[name]);checks+=1
    assert maximum<1e-12 and len(metrics)==1152
    assert np.array_equal(scores['GROUP5'][:,0],X[:,0]) and np.array_equal(scores['LOCO'][:,0],X[:,0])
    # Numerical edge cases: ties count half; diagonal perfect and reversed rankings.
    sy=np.array([0,0,1,1]);assert rank_auc(sy,np.ones(4))==.5
    assert abs(partial_auc(sy,np.ones(4))-.5)<1e-12
    assert rank_auc(sy,np.array([0.,0.,1.,1.]))==1
    assert rank_auc(sy,np.array([1.,1.,0.,0.]))==0
    result=dict(status='PASS_SAME_AUTHOR_SECOND_FORMULA_AUDIT',source_sha256=sha(__file__),protocol_sha256=sha(stage/'protocol.json'),result_receipt_sha256=sha(stage/'run/receipt.json'),
        split_partitions=len(partitions),original_test_assignments=1920,metric_cells=len(metrics),scalar_metric_checks=checks,maximum_rank_metric_error=maximum,
        original_group_disjoint=True,LOCO_class_disjoint=True,HF_raw_replay_exact=True,CPU_only=True,GPU_calls=0,
        limitation='Recomputed metrics and checked saved split memberships; does not certify no near-duplicates, retrain all models, or establish independent confirmation.')
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.stage,a.output)
