"""Frozen normal-only weak-band HF/RGB fusion, using CPU cached scores only.

All complete-image decisions are sealed before a separate evaluator uses GT.
Missing positive HF blobs explicitly fall back to HF's normalized score.
"""
import argparse,collections,gzip,hashlib,json,math
from pathlib import Path
import numpy as np

ARMS=('HF','WEAK_FULL','GLOBAL_FULL','WEAK_CTX','WEAK_SHUFFLED','WEAK_ZERO')

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']
def save(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
def gzsave(p,rows):
    with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:
        for r in rows:f.write((json.dumps(r,separators=(',',':'))+'\n').encode())

def robust(values):
    a=np.asarray(values,dtype=np.float64);assert len(a)==50 and np.isfinite(a).all()
    q=np.quantile(a,[.25,.5,.75],method='linear');iqr=float(q[2]-q[0])
    assert iqr>1e-6*max(1,float(np.max(np.abs(a)))), 'Degenerate normal IQR: stop'
    return dict(median=float(q[1]),iqr=iqr)

def transform(h,rgb,support,params):
    u=(h-params['anchor'])/params['HF']['iqr']
    scores=dict.fromkeys(ARMS,u);scores['HF']=h
    if not support:return scores,u,False
    assert rgb is not None
    z={name:(rgb[name]-p['median'])/p['iqr'] for name,p in params['RGB'].items()}
    scores['GLOBAL_FULL']=(u+math.tanh(z['FULL_RESID']))/2
    weak=abs(u)<=1
    if weak:
        for arm,name in [('WEAK_FULL','FULL_RESID'),('WEAK_CTX','CTX_RESID'),('WEAK_SHUFFLED','SHUFFLED_RESID')]:
            scores[arm]=(u+math.tanh(z[name]))/2
            assert -1<=scores[arm]<=1
        scores['WEAK_ZERO']=u/2
    return scores,u,weak

def selfcheck():
    params=dict(anchor=0.,HF=dict(iqr=1.),RGB={n:dict(median=0.,iqr=1.) for n in ['FULL_RESID','CTX_RESID','SHUFFLED_RESID']})
    rgb=dict.fromkeys(params['RGB'],100.)
    for h in [-4,-1.1,-1.,0,1.,1.1,4]:
        s,u,w=transform(h,rgb,True,params)
        if abs(h)>1:assert all(s[a]==h for a in ARMS if a.startswith('WEAK'))
        else:assert all(-1<=s[a]<=1 for a in ARMS if a.startswith('WEAK'))
        s,u,w=transform(h,None,False,params);assert all(s[a]==h for a in ARMS)
    # Bounded reordering cannot move a rank threshold across outside-band scores.
    x=np.linspace(-3,3,50);y=x.copy();inside=np.abs(x)<=1;y[inside]=np.linspace(1,-1,int(inside.sum()))
    for rank in range(50):
        tx,ty=np.sort(x)[rank],np.sort(y)[rank]
        for q in [-4.,-1.01,1.01,4.]:assert (q>tx)==(q>ty)
    return ['bounded_weak_score','outside_band_unchanged','missing_RGB_fallback','outside_band_rank_decision_preservation']

def run(repo,stage,out):
    assert not out.exists();p=read(stage/'protocol.json');assert sha(__file__)==p['source_sha256']['run_rgb_hf_aux.py']
    for n,h in p['input_sha256'].items():assert sha(repo/n)==h,n
    nr=read(stage/'normal_extension/receipt.json')
    for n,h in nr['artifacts'].items():assert sha(stage/'normal_extension'/n)==h
    assert nr['request_sha256']==sha(stage/'normal_request.json.gz')
    normal=read(stage/'normal_extension/normal_peaks.json.gz');assert len(normal)==1800
    parent=repo/'research/outputs/rgb_context_probe_v1';pr=read(parent/'scores/receipt.json')
    rgbrows=[]
    for file in sorted((parent/'scores').glob('*_scores.json')):
        assert sha(file)==pr['artifacts'][file.name]
        rgbrows.extend(read(file))
    lookup={key(r)+(r['blob_id'],):r['scores'] for r in rgbrows}
    blobs=collections.defaultdict(list)
    for b in read(repo/'research/outputs/local_response_diagnosis_v1/map_extract/blobs.json.gz'):blobs[key(b)].append(b)
    oldcal=read(repo/'research/outputs/multiscale_region_v1/cpu_preflight/normal_calibration.json')
    groups={};calibration=[]
    for group in sorted(oldcal):
        cls,seed=group.rsplit('_s',1);seed=int(seed)
        rr=[r for r in normal if r['class_name']==cls and r['seed']==seed]
        fit=sorted((r for r in rr if r['role']=='normal_fit'),key=lambda r:r['image'])
        cal=sorted((r for r in rr if r['role']=='normal_threshold'),key=lambda r:r['image'])
        assert len(fit)==len(cal)==50 and not {r['image'] for r in fit}&{r['image'] for r in cal}
        params=dict(HF=robust([r['hf_score'] for r in fit]),anchor=float(np.quantile([r['hf_score'] for r in fit],.98,method='linear')),
                    RGB={name:robust([r['rgb'][name] for r in fit]) for name in ('FULL_RESID','CTX_RESID','SHUFFLED_RESID')})
        scored=[]
        for r in cal:
            scores,u,eligible=transform(r['hf_score'],r['rgb'],r['has_pixel_support'],params)
            scored.append(dict(image=r['image'],scores=scores,u=u,eligible=eligible))
        thresholds={a:sorted(r['scores'][a] for r in scored)[48] for a in ARMS}
        assert math.isclose(thresholds['HF'],oldcal[group]['thresholds']['HF'],rel_tol=2e-5,abs_tol=2e-5)
        groups[group]=dict(fit=params,thresholds=thresholds,normal_fit_images=[r['image'] for r in fit],
            normal_threshold_images=[r['image'] for r in cal],calibration_scores=scored,
            normal_positive_support=sum(r['has_pixel_support'] for r in cal),weak_calibration_rows=sum(r['eligible'] for r in scored))
        calibration.extend(dict(group=group,**r) for r in scored)
    out.mkdir(parents=True);save(out/'normal_fit_calibration.json',groups)
    save(out/'preflight.json',dict(status='PASS_NORMAL_ONLY_FUSION_PREFLIGHT',groups=18,fit_rows=900,calibration_rows=900,
        checks=selfcheck(),GT_read=False,GPU_calls=0,degenerate_IQR_groups=0,
        per_group={g:{k:x[k] for k in ('normal_positive_support','weak_calibration_rows')} for g,x in groups.items()}))
    records=[];outside_checks=0;support_count=0;weak_count=0
    with gzip.open(repo/'research/outputs/multiscale_region_v1/prediction/predictions.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line);k=key(r);g=groups[f'{k[0]}_s{k[1]}'];bs=blobs.get(k,[]);rgb=None;blob_id=None
            if bs:
                top=max(bs,key=lambda b:(b['features']['peak_over_pixel_threshold'],-b['blob_id']));blob_id=top['blob_id'];rgb=lookup[k+(blob_id,)]
            scores,u,eligible=transform(r['scores']['HF'],rgb,bool(bs),g['fit'])
            dec={a:scores[a]>g['thresholds'][a] for a in ARMS};assert dec['HF']==r['decisions']['HF']
            if abs(u)>1:
                for a in ARMS:
                    if a.startswith('WEAK'):assert dec[a]==dec['HF'];outside_checks+=1
            pv={a:(1+sum(c['scores'][a]>=scores[a] for c in g['calibration_scores']))/51 for a in ARMS}
            assert all((pv[a]<=.05)==dec[a] for a in ARMS)
            records.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],scores=scores,decisions=dec,p_values=pv,
                HF_u=u,has_pixel_support=bool(bs),weak_eligible=eligible,blob_id=blob_id))
            support_count+=bool(bs);weak_count+=eligible
    assert len(records)==11520 and support_count==6469
    gzsave(out/'predictions.jsonl.gz',records)
    save(out/'receipt.json',dict(status='SEALED_FULL_CPU_FUSION_PREDICTIONS_NOT_EVALUATED',source_sha256=sha(__file__),protocol_sha256=sha(stage/'protocol.json'),
        normal_extension_receipt_sha256=sha(stage/'normal_extension/receipt.json'),rows=len(records),arms=list(ARMS),
        RGB_supported_test_observations=support_count,explicit_HF_fallback_without_blob=len(records)-support_count,weak_eligible=weak_count,
        outside_band_decision_checks=outside_checks,HF_replay_exact=True,GT_read=False,GPU_calls=0,encoder_calls=0,
        formal_risk_guarantee=False,artifacts={x.name:sha(x) for x in out.iterdir()}))
    print(json.dumps(dict(rows=len(records),weak_eligible=weak_count,outside_band_checks=outside_checks),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','stage','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.repo,a.stage,a.output)
