"""Source-class-only ridge diagnostic. TRANSFER_PROTOCOL BASE_PROTOCOL CACHE OUT."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,time,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
tp,bp,data,out=map(Path,sys.argv[1:])
assert not out.exists()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
t=json.loads(tp.read_text());p=json.loads(bp.read_text())
assert sha(bp)==t['base_protocol_sha256']
assert sha(data/'receipt.json')==t['encoding_receipt_sha256']
files={r['image']:r for r in json.loads((data/'receipt.json').read_text())['records']}
categories=sorted({r['category'] for r in p['cases']})
start=time.monotonic();stats={};rows=[];checks=[];models=[]
def load(r,arm):
    with np.load(data/files[r['image']]['file']) as z:
        x=z['features'].astype(np.float64);y=(z['gt_fraction'].ravel()>0).astype(float)
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    if arm=='unit_local_minus_image_mean':x-=x.mean(0)
    return x,y
for r in p['cases']:assert sha(data/files[r['image']]['file'])==files[r['image']]['sha256']
for arm in t['arms']:
    for cat in categories:
        cases=[r for r in p['cases'] if r['category']==cat]
        second=np.zeros((384,384));mean=np.zeros(384);cross=np.zeros(384);ym=0.
        for r in cases:
            x,y=load(r,arm);w=np.full(1024,1/1024)
            if y.any():w[y>0]=.5/y.sum();w[y==0]=.5/(1024-y.sum())
            second+=x.T@(w[:,None]*x);mean+=w@x;cross+=x.T@(w*y);ym+=w@y
        stats[arm,cat]=(second/len(cases),mean/len(cases),cross/len(cases),ym/len(cases))
        print(json.dumps(dict(stage='stats',arm=arm,category=cat,elapsed=time.monotonic()-start)),flush=True)
    for group in t['groups']:
        source=[c for c in categories if c not in group];assert source and not set(source)&set(group)
        second,mean,cross,ym=[sum(stats[arm,c][j] for c in source)/len(source) for j in range(4)]
        scale=np.sqrt(np.maximum(np.diag(second)-mean*mean,0));scale[scale<1e-12]=1
        matrix=(second-np.outer(mean,mean))/np.outer(scale,scale)+.01*np.eye(384)
        rhs=(cross-mean*ym)/scale;coef=np.linalg.solve(matrix,rhs)
        err=float(np.max(np.abs(matrix@coef-rhs)));assert err<1e-8
        key='+'.join(group)
        models.append(dict(group=key,arm=arm,source=source,mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=float(ym)))
        checks.append(dict(group=key,arm=arm,residual=err))
        for cat in group:
            current=[]
            for r in p['cases']:
                if r['category']!=cat:continue
                x,y=load(r,arm);v=((x-mean)/scale)@coef+ym;assert np.isfinite(v).all()
                current.append(dict(group=key,arm=arm,category=cat,image=r['image'],label=r['label'],persistent_miss=r['persistent_miss'],token_auc=float(roc_auc_score(y,v)) if y.any() else None,token_ap=float(average_precision_score(y,v)) if y.any() else None,score=float(np.sort(v)[-10:].mean()),maximum=float(v.max()),gt_maximum=float(v[y>0].max()) if y.any() else None))
            ns=[r for r in current if not r['label']]
            for r in current:
                if r['label']:
                    r['normal_count']=len(ns);r['normal_at_or_above_score']=sum(n['score']>=r['score'] for n in ns)
                    r['normal_max_at_or_above_gt_max']=sum(n['maximum']>=r['gt_maximum'] for n in ns)
            rows.extend(current)
        assert time.monotonic()-start<t['budget']['max_seconds']
        print(json.dumps(dict(stage='group',group=key,arm=arm,elapsed=time.monotonic()-start)),flush=True)
summaries=[]
for group,arm,cat in sorted({(r['group'],r['arm'],r['category']) for r in rows}):
    for subset in ['all_anomalies','persistent_misses']:
        rs=[r for r in rows if (r['group'],r['arm'],r['category'])==(group,arm,cat) and r['label'] and (subset=='all_anomalies' or r['persistent_miss'])]
        summaries.append(dict(group=group,arm=arm,category=cat,subset=subset,n=len(rs),median_token_auc=float(np.median([r['token_auc'] for r in rs])),mean_token_ap=float(np.mean([r['token_ap'] for r in rs])),image_cost_at_most_10pct=sum(r['normal_at_or_above_score']*10<=r['normal_count'] for r in rs),gt_max_cost_at_most_10pct=sum(r['normal_max_at_or_above_gt_max']*10<=r['normal_count'] for r in rs)))
result=dict(status='SOURCE_SUPERVISED_DEVELOPMENT_TRANSFER_DIAGNOSIS',protocol_sha256=sha(tp),script_sha256=sha(__file__),elapsed_seconds=time.monotonic()-start,checks=checks,models=models,rows=rows,summaries=summaries)
with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(summaries),flush=True)
