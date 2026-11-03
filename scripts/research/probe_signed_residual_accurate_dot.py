"""Frozen four-arm residual diagnostic. MODE PROTOCOL BASE REFS QUERY_CACHE REF_CACHE OUT.

match: new output directory; fit: existing matching directory, new result.json.
No encoder calls. GT read only by fit after frozen nearest-neighbor production.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='6'
import sys,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
mode=sys.argv[1];pp,bp,rp,qroot,rroot,out=map(Path,sys.argv[2:])
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
p=json.loads(pp.read_text());b=json.loads(bp.read_text());refs=json.loads(rp.read_text())
assert sha(bp)==p['base_protocol_sha256'] and sha(rp)==p['reference_qualification_sha256']
assert sha(qroot/'receipt.json')==p['encoding_receipt_sha256']
files={r['image']:r for r in json.loads((qroot/'receipt.json').read_text())['records']}
torch.set_num_threads(6)
torch.backends.cuda.matmul.allow_tf32=False
categories=sorted({r['category'] for r in b['cases']})
assert not {r['image'] for r in b['cases']}&{r['image'] for r in refs['records']}
def bank(cat):
    parts=[]
    for r in refs['records']:
        if r['category']!=cat:continue
        path=rroot/(r['stem']+'.npz');assert sha(path)==r['sha256']
        with np.load(path) as z:parts.append(z['features'])
    arr=normalize(torch.from_numpy(np.concatenate(parts)),dim=1)
    assert arr.shape==(32768,384)
    return arr
def query(r):
    path=qroot/files[r['image']]['file'];assert sha(path)==files[r['image']]['sha256']
    with np.load(path) as z:return normalize(torch.from_numpy(z['features']),dim=1),z['gt_fraction'].ravel()>0
start=time.monotonic()
if mode=='match':
    out.mkdir(exist_ok=False,parents=True);records=[];size=0;maxerr=0.
    with torch.inference_mode():
        for cat in categories:
            bank_cpu=bank(cat);bank_gpu=bank_cpu.cuda()
            for r in b['cases']:
                if r['category']!=cat:continue
                # Do not access targets during matching.
                path=qroot/files[r['image']]['file'];assert sha(path)==files[r['image']]['sha256']
                with np.load(path) as z:q=normalize(torch.from_numpy(z['features']),dim=1)
                vals=[];indices=[]
                for chunk in q.cuda().split(128):
                    v,i=(chunk@bank_gpu.T).max(1);vals.append(v.cpu());indices.append(i.cpu())
                idx=torch.cat(indices);d=1-(q*bank_cpu[idx]).sum(1)
                residual=q-bank_cpu[idx]
                error=float(torch.abs((residual*residual).sum(1)-2*d).max())
                assert error<=2e-6;maxerr=max(maxerr,error)
                dest=out/files[r['image']]['file']
                np.savez(dest,residual=residual.numpy(),index=idx.numpy().astype(np.int32),distance=d.numpy())
                size+=dest.stat().st_size
                assert size<=p['budget']['max_residual_output_bytes']
                assert torch.cuda.max_memory_allocated()<=p['budget']['max_allocated_bytes']
                assert time.monotonic()-start<=min(300,p['budget']['gpu_matching_seconds'])
                records.append(dict(image=r['image'],file=dest.name,sha256=sha(dest)))
            del bank_gpu
            print(json.dumps(dict(category=cat,completed=len(records),elapsed=time.monotonic()-start)),flush=True)
    receipt=dict(status='MATCHED_NOT_FITTED',records=records,protocol_sha256=sha(pp),script_sha256=sha(__file__),elapsed_seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),output_bytes=size,norm_identity_max_error=maxerr,encoder_forwards=0)
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k!='records'}),flush=True)
elif mode=='fit':
    from sklearn.metrics import roc_auc_score,average_precision_score
    dest=out/'result.json';assert not dest.exists()
    receipt=json.loads((out/'receipt.json').read_text());assert receipt['protocol_sha256']==sha(pp)
    matches={r['image']:r for r in receipt['records']};stats={};rows=[];models=[]
    def load(r,bank_array):
        q,y=query(r);m=out/matches[r['image']]['file'];assert sha(m)==matches[r['image']]['sha256']
        with np.load(m) as z:
            residual=z['residual'].astype(np.float64);v=bank_array[z['index']].numpy().astype(np.float64);d=z['distance'].astype(np.float64)[:,None]
        q=q.numpy().astype(np.float64)
        assert np.max(np.abs(q-v-residual))<1e-7
        return dict(query_unit_vector=q,matched_reference_unit_vector=v,signed_residual_vector=residual,cosine_distance_scalar=d),y
    for cat in categories:
        bank_array=bank(cat);cases=[r for r in b['cases'] if r['category']==cat]
        accum={}
        for r in cases:
            xs,y=load(r,bank_array);w=np.full(1024,1/1024)
            if y.any():w[y]=.5/y.sum();w[~y]=.5/(1024-y.sum())
            for arm,x in xs.items():
                values=[x.T@(w[:,None]*x),w@x,x.T@(w*y),float(w@y)]
                if arm not in accum:accum[arm]=values
                else:accum[arm]=[a+v for a,v in zip(accum[arm],values)]
        for arm in p['arms']:stats[arm,cat]=[v/len(cases) for v in accum[arm]]
        print('stats',cat,flush=True)
    groups=[['macaroni1','macaroni2'],['pcb1','pcb2','pcb3','pcb4']]
    for group in groups:
        source=[c for c in categories if c not in group];key='+'.join(group);parameters={}
        for arm in p['arms']:
            second,mean,cross,ym=[sum(stats[arm,c][j] for c in source)/len(source) for j in range(4)]
            scale=np.sqrt(np.maximum(np.diag(second)-mean*mean,0));scale[scale<1e-12]=1
            matrix=(second-np.outer(mean,mean))/np.outer(scale,scale)+.01*np.eye(len(mean));rhs=(cross-mean*ym)/scale
            coef=np.linalg.solve(matrix,rhs);assert np.max(np.abs(matrix@coef-rhs))<1e-8
            parameters[arm]=(mean,scale,coef,ym)
            models.append(dict(group=key,arm=arm,source=source,mean=mean.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=float(ym)))
        for cat in group:
            bank_array=bank(cat);current=[]
            for r in b['cases']:
                if r['category']!=cat:continue
                xs,y=load(r,bank_array)
                for arm,x in xs.items():
                    mean,scale,coef,ym=parameters[arm];v=((x-mean)/scale)@coef+ym;assert np.isfinite(v).all()
                    current.append(dict(group=key,arm=arm,category=cat,image=r['image'],label=r['label'],persistent_miss=r['persistent_miss'],token_auc=float(roc_auc_score(y,v)) if y.any() else None,token_ap=float(average_precision_score(y,v)) if y.any() else None,score=float(np.sort(v)[-10:].mean()),maximum=float(v.max()),gt_maximum=float(v[y].max()) if y.any() else None))
            for r in current:
                if r['label']:
                    ns=[n for n in current if not n['label'] and n['arm']==r['arm']]
                    r['normal_count']=len(ns);r['normal_at_or_above_score']=sum(n['score']>=r['score'] for n in ns);r['normal_max_at_or_above_gt_max']=sum(n['maximum']>=r['gt_maximum'] for n in ns)
            rows.extend(current)
            assert time.monotonic()-start<p['budget']['cpu_fit_seconds']
            print('evaluated',cat,flush=True)
    summaries=[]
    for cat in categories:
        for arm in p['arms']:
            for subset in ('all_anomalies','persistent_misses'):
                rs=[r for r in rows if r['category']==cat and r['arm']==arm and r['label'] and (subset=='all_anomalies' or r['persistent_miss'])]
                summaries.append(dict(category=cat,arm=arm,subset=subset,n=len(rs),mean_token_ap=float(np.mean([r['token_ap'] for r in rs])),median_token_auc=float(np.median([r['token_auc'] for r in rs])),image_cost_at_most_10pct=sum(r['normal_at_or_above_score']*10<=r['normal_count'] for r in rs),gt_max_cost_at_most_10pct=sum(r['normal_max_at_or_above_gt_max']*10<=r['normal_count'] for r in rs)))
    cells={(r['category'],r['arm']):r for r in summaries if r['subset']=='persistent_misses'};res='signed_residual_vector';controls=[a for a in p['arms'] if a!=res]
    wins=sum(all(cells[c,res]['mean_token_ap']>=cells[c,a]['mean_token_ap']+.05 for a in controls) for c in categories)
    protected=all(cells[c,res]['mean_token_ap']>=cells[c,'query_unit_vector']['mean_token_ap']-.02 for c in categories)
    totals={a:sum(cells[c,a]['gt_max_cost_at_most_10pct'] for c in categories) for a in p['arms']}
    covered=sum(cells[c,res]['gt_max_cost_at_most_10pct']>0 for c in categories)
    passed=wins>=4 and protected and totals[res]>=20 and all(totals[res]>=totals[a]+10 for a in controls) and covered>=3
    result=dict(status='DIAGNOSTIC_FOLLOWUP_ELIGIBLE' if passed else 'FIXED_RECIPE_STOP',protocol_sha256=sha(pp),script_sha256=sha(__file__),matching_receipt_sha256=sha(out/'receipt.json'),elapsed_seconds=time.monotonic()-start,gate=dict(localization_winning_classes=wins,query_ap_protected=protected,gt_max_low_cost_totals=totals,covered_classes=covered,passed=passed),models=models,rows=rows,summaries=summaries)
    dest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['gate']),flush=True)
else:raise ValueError(mode)
