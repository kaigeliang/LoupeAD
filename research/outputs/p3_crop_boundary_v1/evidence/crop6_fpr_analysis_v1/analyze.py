#!/usr/bin/env python3
"""CPU-only, sealed-score post-hoc diagnostic. No model or GPU libraries."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse, csv, hashlib, json, math, platform, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'crop6_v1'
CLASSES = ('candle','capsules','cashew','chewinggum','fryum','pipe_fryum')
SEEDS = (17,29,43)
CONDITIONS = ('clean','dim_070','bright_130','shift_12_m8')
METHODS = ('AD_P','W_same_readout','HiFusion','LoFusion')
ALPHAS = (.01,.02,.05,.1)
SOURCE_SHA = 'ca6eceb8e73732195e75773d5579cfcb0cf26a1c790f2d324331a10be29cb235'

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def save(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def csvwrite(p, rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def counts(y,s,t):
    pred=s>t
    tp,fp=int(np.sum(pred & (y==1))),int(np.sum(pred & (y==0)))
    return dict(tp=tp,fp=fp,recall=tp/int(np.sum(y)),fpr=fp/int(np.sum(y==0)))
def calibration(s,a):
    r=math.ceil((len(s)+1)*(1-a))
    return (float(np.sort(s)[r-1]) if r<=len(s) else np.inf),r

def vertices(y,s):
    order=np.argsort(-s,kind='stable'); ss=s[order]
    ends=np.r_[np.flatnonzero(ss[:-1]!=ss[1:]),len(ss)-1]
    tp=np.r_[0,np.cumsum(y[order])[ends]]
    fp=np.r_[0,np.cumsum(1-y[order])[ends]]
    thresholds=np.r_[np.inf,np.nextafter(ss[ends],-np.inf)]
    return tp,fp,thresholds,order,ends

def roc_at(y,s,a):
    tp,fp,tt,_,_=vertices(y,s); n1=int(y.sum()); n0=len(y)-n1
    cap=math.floor(a*n0+1e-10)
    eligible=np.flatnonzero(fp<=cap)
    j=eligible[np.argmax(tp[eligible])]
    # Upper endpoint of every vertical ROC segment, then ordinary linear interpolation.
    last=np.r_[np.flatnonzero(fp[:-1]!=fp[1:]),len(fp)-1]
    interp=float(np.interp(a,fp[last]/n0,tp[last]/n1))
    c=counts(y,s,tt[j]); assert c['tp']==tp[j] and c['fp']==fp[j]
    return dict(alpha=a,permitted_fp=cap,n_normal=n0,n_anomaly=n1,**c,interpolated_recall=interp)

def tightened(y,s,original,cap):
    neg=np.sort(s[y==0])[::-1]
    boundary=neg[cap] if cap<len(neg) else -np.inf
    threshold=max(original,float(boundary))
    result=counts(y,s,threshold)
    assert result['fp']<=cap and np.all(~(s>threshold)|(s>original))
    return result,threshold>original

def weighted_roc(y,s,weights,a):
    tp0,fp0,thresholds,order,ends=vertices(y,s)
    tp=np.concatenate([np.zeros((len(weights),1),dtype=int),np.cumsum(weights[:,order]*y[order],axis=1)[:,ends]],axis=1)
    fp=np.concatenate([np.zeros((len(weights),1),dtype=int),np.cumsum(weights[:,order]*(1-y[order]),axis=1)[:,ends]],axis=1)
    n1=int(y.sum()); n0=len(y)-n1; rr=np.arange(len(weights))
    j=np.sum(fp<=math.floor(a*n0+1e-10),axis=1)-1
    det=tp[rr,j]/n1
    # Duplicate FPR coordinates created by zero bootstrap weights also collapse upward.
    right0=np.minimum(j+1,fp.shape[1]-1)
    x1=fp[rr,j]/n0; x2=fp[rr,right0]/n0
    right=np.sum(fp<=fp[rr,right0,None],axis=1)-1
    y1=tp[rr,j]/n1; y2=tp[rr,right]/n1
    fraction=np.divide(a-x1,x2-x1,out=np.zeros_like(x1),where=x2>x1)
    interp=y1+fraction*(y2-y1)
    return det,interp,tp,fp,thresholds

def selftest():
    rng=np.random.default_rng(7631); checks=0
    for n0,n1 in [(2,2),(10,13),(50,20)]:
        for _ in range(12):
            y=np.r_[np.zeros(n0,dtype=int),np.ones(n1,dtype=int)]
            s=rng.integers(0,8,len(y)).astype(float)
            for a in [0,.01,.02,.05,.1,.5,1]:
                got=roc_at(y,s,a); choices=[]
                for t in np.r_[-np.inf,np.unique(s),np.inf]:
                    c=counts(y,s,t)
                    if c['fp']<=got['permitted_fp']: choices.append(c)
                best=max(c['tp'] for c in choices)
                assert got['tp']==best
                assert got['fp']==min(c['fp'] for c in choices if c['tp']==best)
                assert got['recall']<=got['interpolated_recall']+1e-12
                checks+=1
            t=float(np.median(s))
            for cap in [0,1,n0//2,n0]:
                got,raised=tightened(y,s,t,cap)
                opts=[counts(y,s,x) for x in np.r_[t,np.unique(s[s>=t]),np.inf]]
                assert got['tp']==max(c['tp'] for c in opts if c['fp']<=cap)
                if counts(y,s,t)['fp']<=cap: assert not raised
                checks+=1
            w=np.zeros((8,len(y)),dtype=int)
            for b in range(8):
                w[b,:n0]=rng.multinomial(n0,np.ones(n0)/n0)
                w[b,n0:]=rng.multinomial(n1,np.ones(n1)/n1)
            for a in [.02,.05,.1]:
                det,it,_,_,_=weighted_roc(y,s,w,a)
                for b in range(8):
                    ix=np.repeat(np.arange(len(y)),w[b]); c=roc_at(y[ix],s[ix],a)
                    assert abs(det[b]-c['recall'])<1e-12
                    assert abs(it[b]-c['interpolated_recall'])<1e-12
                    checks+=1
    assert [calibration(np.arange(50),a)[1] for a in ALPHAS]==[51,50,49,46]
    assert math.isinf(calibration(np.arange(50),.01)[0])
    return {'status':'PASS','brute_force_and_explicit_bootstrap_checks':checks}

def load_inputs():
    hashes={}
    def verify(rel,expected=None):
        digest=sha(SOURCE/rel)
        if expected: assert digest==expected,(rel,digest,expected)
        hashes[rel]=digest
    verify('score_receipt.json',SOURCE_SHA)
    receipt=read(SOURCE/'score_receipt.json'); completion=read(SOURCE/'completion_receipt.json')
    verify('completion_receipt.json')
    for rel,hs in completion['artifacts'].items(): verify(rel,hs)
    for rel in ('protocol.json','evaluationinput_seal.json','assets/manifest.json'): verify(rel,receipt['artifacts'][rel])
    seal=read(SOURCE/'evaluationinput_seal.json')
    verify('evaluation/index.json',seal['artifacts']['evaluation/index.json'])
    prior=read(SOURCE/'evaluation/results/evaluation_receipt.json')
    # Prior CSV is checked by exact replay of all four arms below.
    verify('evaluation/results/image_metrics.csv')
    old={ (r['class_name'],int(r['seed']),r['condition'],r['arm']):r for r in csv.DictReader((SOURCE/'evaluation/results/image_metrics.csv').open()) }
    labels={}; image_labels={}
    for r in read(SOURCE/'evaluation/index.json'):
        k=(r['class_name'],r['image'],r['condition']); assert k not in labels
        labels[k]=int(r['label']); ik=(r['class_name'],r['image'])
        if ik in image_labels: assert image_labels[ik]==int(r['label'])
        image_labels[ik]=int(r['label'])
    assert len(labels)==3840 and len(image_labels)==960
    cells=[]; reproduced=0
    for cls in CLASSES:
        for seed in SEEDS:
            group=f'{cls}_s{seed}'; gr=receipt['groups'][group]
            verify(gr['receipt'],gr['sha256']); sealed=read(SOURCE/gr['receipt'])
            for f in ('index.json','scores.json','parameters.json'): verify(f'groups/{group}/{f}',sealed['artifacts'][f])
            records=read(SOURCE/f'groups/{group}/scores.json'); index=read(SOURCE/f'groups/{group}/index.json'); params=read(SOURCE/f'groups/{group}/parameters.json')
            assert len(records)==len(index)==sealed['records']
            for i,(r,ix) in enumerate(zip(records,index)):
                assert r['index']==i and all(r[k]==v for k,v in ix.items())
            fit={r['image'] for r in records if r['group']=='normal_fit'}
            cal=[r for r in records if r['group']=='normal_threshold']; cal_ids={r['image'] for r in cal}
            test_ids={r['image'] for r in records if r['group']=='test'}
            assert len(fit)==50 and len(cal)==len(cal_ids)==50 and not(fit&cal_ids or fit&test_ids or cal_ids&test_ids)
            thresholds={m:params['arms'][m]['threshold'] for m in METHODS}
            cal_scores={m:np.array([r['scores'][m] for r in cal]) for m in METHODS}
            for m in METHODS: assert calibration(cal_scores[m],.05)[0]==thresholds[m]
            for condition in CONDITIONS:
                rr=sorted([r for r in records if r['group']=='test' and r['condition']==condition],key=lambda r:r['image'])
                ids=[r['image'] for r in rr]; y=np.array([labels[(cls,r['image'],condition)] for r in rr],dtype=int)
                arrays={m:np.array([r['scores'][m] for r in rr]) for m in METHODS}
                assert y.sum()==100 and int((y==0).sum())==({'candle':100,'capsules':60}.get(cls,50))
                for m in METHODS:
                    assert np.isfinite(arrays[m]).all()
                    c=counts(y,arrays[m],thresholds[m]); o=old[(cls,seed,condition,m)]
                    assert c['tp']==int(o['TP']) and c['fp']==int(o['FP'])
                    assert abs(c['recall']-float(o['recall']))<1e-14 and abs(c['fpr']-float(o['fpr']))<1e-14
                    reproduced+=1
                cells.append(dict(cls=cls,seed=seed,condition=condition,ids=ids,y=y,s=arrays,thresholds=thresholds,cal_scores=cal_scores))
    return cells,hashes,reproduced

def aggregate(rows,keys,fields):
    groups={}
    for r in rows: groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    out=[]
    for vals,rr in groups.items():
        d=dict(zip(keys,vals)); d['cells']=len(rr)
        for f in fields:
            a=np.array([r[f] for r in rr],float)
            d[f+'_mean']=float(a.mean());d[f+'_std']=float(a.std(ddof=1)) if len(a)>1 else 0.0
            d[f+'_min']=float(a.min());d[f+'_max']=float(a.max())
        out.append(d)
    return out

def run(plan):
    begin=time.perf_counter(); test=selftest(); cells,hashes,reproduced=load_inputs()
    fixed=[]; tightening=[]; calibrated=[]; original=[]; practical=[]; curve=[]
    for cell in cells:
        cls,seed,condition,y=cell['cls'],cell['seed'],cell['condition'],cell['y']
        base=dict(class_name=cls,seed=seed,condition=condition)
        originals={m:counts(y,cell['s'][m],cell['thresholds'][m]) for m in METHODS}
        for m in METHODS:
            original.append(dict(**base,method=m,**originals[m]))
            for a in ALPHAS:
                fixed.append(dict(**base,method=m,**roc_at(y,cell['s'][m],a)))
                threshold,rank=calibration(cell['cal_scores'][m],a)
                calibrated.append(dict(**base,method=m,alpha=a,rank=rank,**counts(y,cell['s'][m],threshold)))
            for a in np.linspace(0,.10,101):
                c=roc_at(y,cell['s'][m],float(a));curve.append(dict(**base,method=m,alpha=float(a),recall=c['recall'],interpolated_recall=c['interpolated_recall']))
        h=originals['HiFusion']
        for b in ['AD_P','W_same_readout']:
            c,raised=tightened(y,cell['s']['HiFusion'],cell['thresholds']['HiFusion'],originals[b]['fp'])
            og=h['recall']-originals[b]['recall'];gain=c['recall']-originals[b]['recall']
            tightening.append(dict(**base,baseline=b,baseline_recall=originals[b]['recall'],baseline_fpr=originals[b]['fpr'],baseline_fp=originals[b]['fp'],original_candidate_recall=h['recall'],original_candidate_fpr=h['fpr'],candidate_recall=c['recall'],candidate_fpr=c['fpr'],candidate_fp=c['fp'],threshold_raised=raised,original_gain=og,retained_gain=gain,recall_lost=h['recall']-c['recall'],retained_fraction=gain/og if og>1e-12 else None))
            t,_=calibration(cell['cal_scores']['HiFusion'],.02); practical_c=counts(y,cell['s']['HiFusion'],t)
            practical.append(dict(**base,baseline=b,baseline_recall=originals[b]['recall'],baseline_fpr=originals[b]['fpr'],candidate_recall=practical_c['recall'],candidate_fpr=practical_c['fpr'],gain=practical_c['recall']-originals[b]['recall'],fpr_delta=practical_c['fpr']-originals[b]['fpr'],fpr_not_worse=practical_c['fp']<=originals[b]['fp']))
    fixed_lookup={(r['class_name'],r['seed'],r['condition'],r['method'],r['alpha']):r for r in fixed}
    deltas=[]
    for r in fixed:
        if r['method']!='HiFusion': continue
        for b in ['AD_P','W_same_readout','LoFusion']:
            br=fixed_lookup[(r['class_name'],r['seed'],r['condition'],b,r['alpha'])]
            deltas.append(dict(class_name=r['class_name'],seed=r['seed'],condition=r['condition'],alpha=r['alpha'],baseline=b,recall_delta=r['recall']-br['recall'],interpolated_recall_delta=r['interpolated_recall']-br['interpolated_recall']))
    result=ROOT/'results'
    tables={'fixed_fpr_cells.csv':fixed,'tightening_cells.csv':tightening,'normal_only_cells.csv':calibrated,'original_cells.csv':original,'practical_2_vs_5_cells.csv':practical,'fixed_fpr_deltas.csv':deltas}
    for name,rows in tables.items(): csvwrite(result/name,rows)
    csvwrite(result/'roc_curve_condition_macro.csv',aggregate(curve,['condition','method','alpha'],['recall','interpolated_recall']))
    csvwrite(result/'fixed_fpr_class_condition.csv',aggregate(fixed,['class_name','condition','method','alpha'],['recall','fpr','interpolated_recall']))
    csvwrite(result/'deltas_class_condition.csv',aggregate(deltas,['class_name','condition','baseline','alpha'],['recall_delta','interpolated_recall_delta']))
    csvwrite(result/'deltas_seed.csv',aggregate(deltas,['seed','baseline','alpha'],['recall_delta','interpolated_recall_delta']))
    csvwrite(result/'deltas_condition.csv',aggregate(deltas,['condition','baseline','alpha'],['recall_delta','interpolated_recall_delta']))
    csvwrite(result/'tightening_class_condition.csv',aggregate(tightening,['class_name','condition','baseline'],['baseline_recall','baseline_fpr','original_candidate_recall','original_candidate_fpr','candidate_recall','candidate_fpr','original_gain','retained_gain','recall_lost']))
    csvwrite(result/'normal_only_class_condition.csv',aggregate(calibrated,['class_name','condition','method','alpha'],['recall','fpr']))
    summary={}
    for scope in ['all']+list(CONDITIONS):
        keep=lambda rr:[r for r in rr if scope=='all' or r['condition']==scope]
        summary[scope]={
          'fixed_fpr':aggregate(keep(fixed),['method','alpha'],['recall','fpr','interpolated_recall']),
          'deltas':aggregate(keep(deltas),['baseline','alpha'],['recall_delta','interpolated_recall_delta']),
          'tightening':aggregate(keep(tightening),['baseline'],['baseline_recall','baseline_fpr','original_candidate_recall','original_candidate_fpr','candidate_recall','candidate_fpr','original_gain','retained_gain','recall_lost']),
          'normal_only':aggregate(keep(calibrated),['method','alpha'],['recall','fpr']),
          'practical_2_vs_5':aggregate(keep(practical),['baseline'],['baseline_recall','baseline_fpr','candidate_recall','candidate_fpr','gain','fpr_delta','fpr_not_worse'])}
        wins=[]
        for b in ['AD_P','W_same_readout','LoFusion']:
            for a in ALPHAS:
                rr=[r for r in keep(deltas) if r['baseline']==b and r['alpha']==a]
                for f in ['recall_delta','interpolated_recall_delta']:
                    v=np.array([r[f] for r in rr]);wins.append(dict(baseline=b,alpha=a,metric=f,win=int(np.sum(v>1e-12)),tie=int(np.sum(abs(v)<=1e-12)),loss=int(np.sum(v< -1e-12))))
        summary[scope]['win_tie_loss']=wins
    save(result/'summary.json',summary)
    # Stratified original-ID bootstrap; one shared weight table per class.
    B=plan['bootstrap']['draws']; rng=np.random.default_rng(plan['bootstrap']['seed']); weights={}
    for cls in CLASSES:
        c=next(c for c in cells if c['cls']==cls); yy=c['y']; w=np.zeros((B,len(yy)),np.int64)
        for lab in [0,1]:
            idx=np.flatnonzero(yy==lab);w[:,idx]=rng.multinomial(len(idx),np.ones(len(idx))/len(idx),size=B)
        weights[cls]=(c['ids'],yy,w)
    boots={}; points={}
    def add(scope,metric,baseline,values,point):
        k=(scope,metric,baseline);boots.setdefault(k,[]).append(values);points.setdefault(k,[]).append(point)
    for c in cells:
        y=c['y']; ids,yy,w=weights[c['cls']];assert ids==c['ids'] and np.array_equal(y,yy)
        nn=int((y==0).sum());np_=int(y.sum()); vr={};orig={}
        for m in METHODS:
            vr[m]=weighted_roc(y,c['s'][m],w,.05)
            pred=c['s'][m]>c['thresholds'][m]
            orig[m]=(w[:,pred & (y==1)].sum(axis=1)/np_,w[:,pred & (y==0)].sum(axis=1))
        hf=vr['HiFusion']; scopes=['all',c['condition']]
        for b in ['AD_P','W_same_readout','LoFusion']:
            for metric,which in [('fixed5_recall_delta',0),('interpolated5_recall_delta',1)]:
                point=roc_at(y,c['s']['HiFusion'],.05)['recall' if which==0 else 'interpolated_recall']-roc_at(y,c['s'][b],.05)['recall' if which==0 else 'interpolated_recall']
                for scope in scopes: add(scope,metric,b,hf[which]-vr[b][which],point)
        for b in ['AD_P','W_same_readout']:
            # Count-based budget is re-estimated on every resampled original test set.
            allowed=(hf[3]<=orig[b][1][:,None]) & (hf[4][None,:]>=c['thresholds']['HiFusion'])
            recalled=np.max(np.where(allowed,hf[2],0),axis=1)/np_
            oc=counts(y,c['s'][b],c['thresholds'][b]); tight,_=tightened(y,c['s']['HiFusion'],c['thresholds']['HiFusion'],oc['fp'])
            t,_=calibration(c['cal_scores']['HiFusion'],.02);pred=c['s']['HiFusion']>t
            pr=w[:,pred & (y==1)].sum(axis=1)/np_;pf=w[:,pred & (y==0)].sum(axis=1)/nn
            pc=counts(y,c['s']['HiFusion'],t)
            for scope in scopes:
                add(scope,'tightened_retained_gain',b,recalled-orig[b][0],tight['recall']-oc['recall'])
                add(scope,'normal2_vs_original5_recall_delta',b,pr-orig[b][0],pc['recall']-oc['recall'])
                add(scope,'normal2_vs_original5_fpr_delta',b,pf-orig[b][1]/nn,pc['fpr']-oc['fpr'])
    ci=[]
    for (scope,metric,b),values in boots.items():
        arr=np.mean(values,axis=0);lo,hi=np.quantile(arr,[.025,.975])
        ci.append(dict(scope=scope,metric=metric,baseline=b,estimate=float(np.mean(points[(scope,metric,b)])),lo95=float(lo),hi95=float(hi),draws=B))
    csvwrite(result/'paired_bootstrap_ci.csv',ci)
    # Immutable source evidence checked again after all computation.
    for rel,digest in hashes.items(): assert sha(SOURCE/rel)==digest
    output_hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted(result.glob('*')) if p.is_file()}
    receipt=dict(status='COMPLETE_CPU_ANALYSIS',analysis_plan_sha256=sha(ROOT/'analysis_plan.json'),source_sha256=sha(__file__),source_inputs=hashes,outputs=output_hashes,self_test=test,original_operating_points_reproduced=reproduced,unique_test_images=960,cells=72,fixed_fpr_rows=len(fixed),normal_only_rows=len(calibrated),tightening_rows=len(tightening),CPU_seconds=time.perf_counter()-begin,GPU_used=False,commit_push=False,runtime=dict(python=platform.python_version(),executable=os.sys.executable,numpy=np.__version__),bootstrap=dict(draws=B,stratification='class,label',unit='original image ID, shared across seed/condition/method',fixed_calibration=True,ROC_thresholds_reselected_per_draw=True))
    save(ROOT/'analysis_receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ['status','CPU_seconds','unique_test_images','fixed_fpr_rows','tightening_rows','original_operating_points_reproduced']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test: print(json.dumps(selftest(),indent=2))
    else:
        plan=read(ROOT/'analysis_plan.json');seal=read(ROOT/'plan_seal.json')
        assert sha(ROOT/'analysis_plan.json')==seal['analysis_plan_sha256']
        assert sha(__file__)==seal['analyzer_sha256']
        run(plan)
