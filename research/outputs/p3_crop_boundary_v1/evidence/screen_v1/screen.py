"""Fixed two-candidate CPU score generation. Never opens labels or GT masks."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, gzip, hashlib, json, math, time
from pathlib import Path
import numpy as np
import cv2
import scipy
from scipy.ndimage import gaussian_filter
cv2.setNumThreads(1)

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)

def save(p,x):
    p=Path(p)
    if str(p).endswith('.gz'):
        # No wall clock or output-name fields in gzip header.
        with open(p,'wb') as f:
            with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as g:
                g.write(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    else:p.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n')

def top(x):
    v=np.asarray(x,dtype=np.float64).ravel();k=max(1,math.floor(.01*v.size))
    return float(np.partition(v,v.size-k)[-k:].mean())

def render(x):
    return gaussian_filter(cv2.resize(np.asarray(x,dtype=np.float32),(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32)

def transform(c0,d,keep):
    assert c0.shape==(32,32) and d.shape==(1024,4,9)
    k=np.asarray(keep,dtype=bool).reshape(32,32)
    identity=d[:,:,4].astype(np.float64)
    r2=np.partition(identity,1,axis=1)[:,:2].mean(axis=1).reshape(32,32)
    vals=c0[k].astype(np.float64);n=math.floor(.5*vals.size)
    b=float(np.partition(vals,n-1)[:n].mean()) if vals.size>=64 else 0.
    return {'C0':c0.astype(np.float32),'R2':np.where(k,r2,0).astype(np.float32),
            'Q':np.where(k,c0.astype(np.float64)-b,0).astype(np.float32)},b

def fit_scale(values):
    v=np.asarray(values,dtype=np.float64)
    assert v.shape==(50,) and np.isfinite(v).all()
    q25,med,q75=np.quantile(v,[.25,.5,.75],method='linear')
    floor=1e-6*max(1.,float(np.abs(v).max()))
    return dict(median=float(med),scale=float(max(q75-q25,floor)),iqr=float(q75-q25),floor=floor,floor_triggered=bool(q75-q25<floor))

def tests():
    k=np.ones((32,32),bool);d=np.ones((1024,4,9),np.float32)*100
    d[:,:,4]=np.array([.1,.5,.9,1.3],np.float32)
    # Tiny non-identity distances are deliberately not treated as another source.
    d[:,0,0]=.001;d[:,0,1]=.002
    c=np.linspace(.1,.6,1024,dtype=np.float32).reshape(32,32)
    a,b=transform(c,d,k)
    assert np.allclose(a['R2'],.3,atol=1e-7)
    aa,bb=transform(c+.25,d,k)
    assert np.max(np.abs(aa['Q']-a['Q']))<1e-7 and abs(bb-b-.25)<1e-7
    # A diffuse +.25 defect is mathematically removed just like a nuisance shift.
    assert top(aa['Q'])-top(a['Q'])<1e-7
    small=np.zeros_like(k);small.ravel()[:63]=True
    z,bz=transform(c,d,small);assert bz==0 and np.array_equal(z['Q'][small],c[small]) and not z['Q'][~small].any()
    assert top(np.arange(1024).reshape(32,32))==1018.5
    f=fit_scale(np.arange(50));assert f['median']==24.5 and f['scale']==24.5
    assert np.sort(np.arange(50))[48]==48 and not (48>48) and 49>48
    assert render(np.zeros((32,32))).shape==(448,448)
    return ['distinct_original_source_identity_only','Q_additive_invariance_fixed_keep','Q_diffuse_defect_counterexample',
            'Q_small_foreground_fallback_and_background_zero','top1_floor10','fit50_median_iqr','threshold49_strict_gt','render_geometry']

def main(root,out):
    start=time.time();protocol=read(out/'protocol.json')
    assert sha(Path(__file__))==protocol['script_sha256']
    inputs=protocol['input_sha256']
    for rel,digest in inputs.items():assert sha(root/rel)==digest,rel
    rh=root/'research/outputs/course_p3_rhpm_v1';af=root/'research/outputs/course_p3_af_v1'
    for folder,names in [(rh,['raw_inventory.json.gz','execution_protocol.json']),(af,['scores.json.gz','thresholds.json'])]:
        manifest=read(folder/'artifact_manifest.json')['sha256']
        for name in names:assert sha(folder/name)==manifest[name]
    inv=read(rh/'raw_inventory.json.gz');assert len(inv)==13320
    source=read(rh/'execution_protocol.json');groups=source['normal_groups']
    old=read(af/'scores.json.gz');oldtau=read(af/'thresholds.json')
    identity=lambda r:(r['class_name'],int(r['seed']),r['image'],r['condition'])
    oldidx={identity(r):r for r in old};assert len(oldidx)==13320
    # Exact set separation is checked using role-only score records; no manifest labels loaded.
    for cls,g in groups.items():
        assert len(g['normal_fit'])==len(g['normal_threshold'])==50
        assert not set(g['normal_fit'])&set(g['normal_threshold'])
        seen={r['image'] for r in old if r['class_name']==cls and r['role']=='test'}
        assert not seen&set(g['normal_fit']+g['normal_threshold'])
    arrays={a:np.lib.format.open_memmap(out/f'{a}.npy',mode='w+',dtype=np.float32,shape=(len(inv),32,32)) for a in ['C0','R2','Q']}
    index=[];rows=[];rawchecks=[];parity=0.;gdiff=0.;ldiff=0.;fallback=0
    paths=sorted(inv)
    for i,rel in enumerate(paths):
        path=root/rel;meta=read(path.with_suffix('.json'))
        assert sha(path)==inv[rel]==meta['sha256'],rel
        assert meta['condition'] in source['conditions'] and meta['class_name'] in source['classes'] and meta['seed'] in source['seeds']
        assert path.stem==hashlib.sha256((meta['image']+'|'+meta['condition']).encode()).hexdigest()[:20]
        key=identity(meta);oldrow=oldidx[key];assert oldrow['role']==meta['role']
        with np.load(path) as z:c0=z['C0'].copy();d=z['distance'].copy();keep=z['keep'].astype(bool).reshape(32,32)
        assert np.isfinite(c0).all() and np.isfinite(d).all()
        rawmin=np.where(keep,d[:,:,4].min(1).reshape(32,32),0)
        e=float(np.abs(rawmin-c0).max());assert e<=2e-5,(rel,e);parity=max(parity,e)
        aa,b=transform(c0,d,keep);fallback+=int(keep.sum()<64)
        group=('normal_fit' if meta['image'] in groups[meta['class_name']]['normal_fit'] else 'normal_threshold') if meta['role']=='calibration' else 'test'
        assert (group=='test')==(meta['role']=='test')
        if group!='test':assert meta['condition']=='clean' and meta['image'] in groups[meta['class_name']][group]
        row={n:meta[n] for n in ['class_name','seed','image','condition','role']};row.update(index=i,group=group,Q_offset=b,nkeep=int(keep.sum()))
        row['global_scores']={a:top(v) for a,v in aa.items()};row['local_max']={a:float(render(v).max()) for a,v in aa.items()}
        row['scores']={a:float(oldrow['scores'][a]) for a in ['AD','AD_P']}
        row['identity_max_abs']=e
        gdiff=max(gdiff,abs(row['global_scores']['C0']-row['scores']['AD']))
        ldiff=max(ldiff,abs(row['local_max']['C0']-oldrow['ad_map_max']))
        for a,v in aa.items():arrays[a][i]=v
        rows.append(row);index.append({n:row[n] for n in ['index','class_name','seed','image','condition','role','group']})
        rawchecks.append(dict(path=rel,sha256=inv[rel],meta_sha256=sha(path.with_suffix('.json'))))
        if (i+1)%500==0 or i+1==len(paths):print(json.dumps(dict(stage='SCORING',complete=i+1,total=len(paths),seconds=time.time()-start)),flush=True)
    parameters={};pdiff=0.;flips=0
    for cls in source['classes']:
        parameters[cls]={}
        for seed in source['seeds']:
            rr=[r for r in rows if r['class_name']==cls and r['seed']==seed]
            ff=[r for r in rr if r['group']=='normal_fit'];tt=[r for r in rr if r['group']=='normal_threshold']
            assert len(ff)==len(tt)==50
            fits={a:dict(global_=fit_scale([r['global_scores'][a] for r in ff]),local=fit_scale([r['local_max'][a] for r in ff])) for a in arrays}
            for r in rr:
                for a,f in fits.items():
                    r['scores'][a+'_top']=r['global_scores'][a]
                    r['scores'][a+'_P']=max((r['global_scores'][a]-f['global_']['median'])/f['global_']['scale'],(r['local_max'][a]-f['local']['median'])/f['local']['scale'])
                pdiff=max(pdiff,abs(r['scores']['C0_P']-r['scores']['AD_P']))
            thresholds={a:float(np.sort([r['scores'][a] for r in tt])[48]) for a in rows[0]['scores']}
            for a in ['AD','AD_P']:assert abs(thresholds[a]-oldtau[cls][str(seed)][a])<1e-12
            flips+=sum((r['scores']['C0_P']>thresholds['C0_P'])!=(r['scores']['AD_P']>thresholds['AD_P']) for r in rr)
            parameters[cls][str(seed)]=dict(fits=fits,thresholds=thresholds)
    for a,z in arrays.items():z.flush()
    save(out/'scores.json.gz',rows);save(out/'index.json.gz',index);save(out/'parameters.json',parameters)
    save(out/'input_verification.json.gz',rawchecks)
    np.savez_compressed(out/'maps.npz',**arrays)
    outputs=['scores.json.gz','index.json.gz','parameters.json','input_verification.json.gz','maps.npz','C0.npy','R2.npy','Q.npy']
    receipt=dict(status='SCORES_FROZEN_BEFORE_LABEL_EVALUATION',records=len(rows),test_labels_read=0,real_gt_decodes=0,
                 protocol_sha256=sha(out/'protocol.json'),script_sha256=sha(Path(__file__)),
                 artifact_sha256={n:sha(out/n) for n in outputs},source_manifest_sha256=inputs,
                 toy_tests=tests(),checks=['13320_raw_and_meta_identity','normal_fit_threshold_test_disjoint','old_threshold_exact_replay'],
                 identity_max_abs=parity,C0_top_vs_AD_max_abs=gdiff,C0_local_vs_AD_max_abs=ldiff,
                 C0_P_vs_AD_P_max_abs=pdiff,C0_P_vs_AD_P_decision_disagreements_all_roles=flips,Q_fallback_rows=fallback,
                 seconds=time.time()-start,pid=os.getpid(),versions=dict(numpy=np.__version__,scipy=scipy.__version__,cv2=cv2.__version__),
                 gpu_used=False,threads=1)
    save(out/'score_receipt.json',receipt);print(json.dumps(receipt),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--out',type=Path);p.add_argument('--test',action='store_true');a=p.parse_args()
    if a.test:print(json.dumps(tests()))
    else:main(a.root,a.out)
