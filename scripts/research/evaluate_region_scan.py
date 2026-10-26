"""Evaluate all sealed region-scan arms; never import predictor or core.

CPU-only. Uses authenticated historical GT components, unchanged pixel hits,
and original masks only after prediction seal verification. No threshold fitting.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import resource
import shutil
import signal
import sys
import tempfile
import time
import zipfile
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
import analyze_pixel_supported_gate as old

ARMS=('HF','MAX','TOP2007','BOX7','BOX14','BOX28','BOX56','MULTITOP','REGION','SHUFFLED_REGION')
WIDTHS=(1,7,14,28,56)
require=old.require
sha=old.sha
read=old.read_json


def rank_statistics(labels,scores,weights=None):
    """Tied empirical ROC, raw partial area / .05 (not sklearn McClish)."""
    y=np.asarray(labels,dtype=float);s=np.asarray(scores,dtype=float)
    w=np.ones((1,len(y))) if weights is None else np.atleast_2d(weights).astype(float)
    require(len(y)==len(s)==w.shape[1] and np.isfinite(s).all() and np.all(w>=0),'rank inputs')
    order=np.argsort(-s,kind='stable'); y=y[order];s=s[order];w=w[:,order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp=np.cumsum(w*y,axis=1)[:,ends];fp=np.cumsum(w*(1-y),axis=1)[:,ends]
    require(np.all(tp[:,-1]>0) and np.all(fp[:,-1]>0),'undefined rank metric / bootstrap replicate')
    t=np.c_[np.zeros(len(w)),tp/tp[:,-1,None]];f=np.c_[np.zeros(len(w)),fp/fp[:,-1,None]]
    dx=np.diff(f);dy=np.diff(t)
    auroc=np.sum(dx*(t[:,1:]+t[:,:-1])*.5,axis=1)
    ap=np.sum(np.diff(np.c_[np.zeros(len(w)),tp],axis=1)/tp[:,-1,None]*np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0),axis=1)
    clipped=np.clip(.05-f[:,:-1],0,dx)
    fraction=np.divide(clipped,dx,out=np.zeros_like(dx),where=dx>0)
    pauc=np.sum(clipped*(t[:,:-1]+.5*dy*fraction),axis=1)/.05
    return auroc,ap,pauc


def audit_scores(row,group):
    def z(field):
        f=group['fit'][field]
        if isinstance(row[field],list):return [(v-m)/q for v,m,q in zip(row[field],f['median'],f['iqr'])]
        return (row[field]-f['median'])/f['iqr']
    rz,sz,tz=z('region'),z('shuffled'),z('multitop')
    expected=dict(HF=row['scores']['HF'],MAX=rz[0],TOP2007=z('top2007'),REGION=max(rz),SHUFFLED_REGION=max(sz),MULTITOP=max(tz))
    expected.update({f'BOX{w}':rz[j] for j,w in enumerate(WIDTHS) if j})
    require(set(row['scores'])==set(ARMS),'arm coverage')
    for a in ARMS:
        require(np.isfinite(row['scores'][a]) and abs(row['scores'][a]-expected[a])<1e-12,'second formula score '+a)
        pv=(1+sum(c[a]>=row['scores'][a] for c in group['calibration_scores']))/51
        require(pv==row['p_values'][a] and (pv<=.05)==row['decisions'][a],'p-value audit')
    j=rz.index(max(rz))
    require(row['witness']==dict(width=WIDTHS[j],box=row['boxes'][j],score=rz[j]),'winning witness')
    for boxes in (row['boxes'],row['shuffled_boxes']):
        for w,(y,x,y1,x1) in zip(WIDTHS,boxes):
            require(y1-y==x1-x==w and 0<=y<y1<=448 and 0<=x<x1<=448,'witness geometry')


def summarize(cells,arms=ARMS):
    result=[]
    for scope in ('all','clean','dim_070','bright_130','shift_12_m8'):
        for arm in arms:
            rr=[c for c in cells if c['arm']==arm and (scope=='all' or c['condition']==scope)]
            if not rr:continue
            d=dict(scope=scope,arm=arm,cells=len(rr))
            for name in ('fpr','recall','auroc','ap','small_pauc','small_recall','only_small_recall'):
                vals=[x[name] for x in rr if x[name] is not None]
                d['macro_'+name]=float(np.mean(vals)) if vals else None
            for name in ('TP','FP','FN','TN','small_images','small_image_TP','only_small_images','only_small_TP','small_components','gated_small_hits','gated_small_coverage_sum'):
                d[name]=sum(x[name] for x in rr)
            d['pooled_small_recall']=d['small_image_TP']/d['small_images'] if d['small_images'] else None
            d['gated_small_hit_rate']=d['gated_small_hits']/d['small_components'] if d['small_components'] else None
            d['gated_small_mean_coverage']=d['gated_small_coverage_sum']/d['small_components'] if d['small_components'] else None
            result.append(d)
    return result


def bootstrap(obs,pred,scope):
    """2000 stratified image-ID replicates, shared across all 12 observations."""
    rng=np.random.Generator(np.random.PCG64(20261026));B=2000;weights={};ids_by={}
    for cls in scope['classes']:
        ids=sorted({k[3] for k in obs if k[0]==cls});ids_by[cls]=ids
        w=np.zeros((B,len(ids)),dtype=np.int64)
        for stratum in (0,1,2):
            ii=[]
            for i,image in enumerate(ids):
                x=obs[cls,17,'clean',image]
                z=0 if not x['label'] else (1 if x['stats']['has_small'] else 2)
                if z==stratum:ii.append(i)
            if ii:w[:,ii]=rng.multinomial(len(ii),np.full(len(ii),1/len(ii)),size=B)
        weights[cls]=w
    fpr=[];pauc={a:[] for a in ('REGION','MULTITOP','SHUFFLED_REGION')}
    for cls in scope['classes']:
        ids=ids_by[cls];w=weights[cls]
        for seed in scope['seeds']:
            for cond in scope['conditions']:
                keys=[(cls,seed,cond,image) for image in ids];rr=[obs[k] for k in keys]
                normal=np.array([not r['label'] for r in rr]);eligible=np.array([not r['label'] or r['stats']['has_small'] for r in rr])
                delta=np.array([int(pred[k]['decisions']['REGION'])-int(pred[k]['decisions']['HF']) for k in keys])
                fpr.append((w[:,normal]@delta[normal])/w[:,normal].sum(axis=1))
                y=np.array([r['label'] for r in rr])[eligible]
                for arm in pauc:
                    s=np.array([pred[k]['scores'][arm] for k in keys])[eligible]
                    pauc[arm].append(rank_statistics(y,s,w[:,eligible])[2])
    samples={'REGION_minus_HF_macro_fpr':np.mean(fpr,axis=0)}
    for arm in ('MULTITOP','SHUFFLED_REGION'):
        samples['REGION_minus_'+arm+'_macro_small_pauc']=np.mean(pauc['REGION'],axis=0)-np.mean(pauc[arm],axis=0)
    return {k:dict(lower=float(np.quantile(v,.025)),upper=float(np.quantile(v,.975)),replicates=B) for k,v in samples.items()},samples


def run(root,bundle,prediction,masks,out):
    t=time.monotonic();e=read(bundle/'execution.json');p=read(bundle/'protocol.json');receipt=read(prediction/'receipt.json')
    require(not out.exists(),'new evaluation directory')
    def budget_guard(*unused):
        require(time.monotonic()-t<e['evaluation_max_wall_seconds'],'evaluation CPU wall budget')
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
        require(rss<=e['max_rss_bytes'],'evaluation RSS budget')
    signal.signal(signal.SIGALRM,budget_guard)
    signal.setitimer(signal.ITIMER_REAL,1,1)
    require(receipt['status']=='ALL_TEST_SCORES_SEALED' and receipt['observations']==11520 and receipt['arm_scores']==115200,'full seal first')
    require(receipt['execution_sha256']==sha(bundle/'execution.json') and receipt['protocol_sha256']==sha(bundle/'protocol.json')==e['protocol_sha256'],'execution pin')
    for name,h in e['source_sha256'].items():require(sha(Path(__file__).with_name(name))==h,'source pin '+name)
    for name,h in e['preflight_sha256'].items():require(sha(bundle/name)==h,'normal pin '+name)
    for name,h in receipt['artifacts'].items():require(sha(prediction/name)==h,'prediction seal '+name)
    pred={};cal=read(bundle/'normal_calibration.json')
    with gzip.open(prediction/'predictions.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line);k=old.key(r);require(k not in pred,'duplicate prediction');audit_scores(r,cal[f'{k[0]}_s{k[1]}']);pred[k]=r
    require(len(pred)==11520,'prediction completeness')
    # GT and historical label-dependent sidecars may be opened only below here.
    for name,h in e['evaluation_input_sha256'].items():require(sha(root/name)==h,'evaluation input '+name)
    require(sha(masks)==e['masks_sha256'],'mask binding')
    legacy_protocol,checked,ext=old.verify_inputs(root)
    obs=old.load_observations(root,legacy_protocol,ext);old_parity=old.verify_old_metrics(root,obs)
    require(set(obs)==set(pred),'full GT/prediction identities')
    prior=old.read_csv(root/'research/outputs/local_response_diagnosis_v1/gate_results/prior_failure_observations.csv')
    prior_ids={(r['class_name'],r['image']) for r in prior}
    require(len(prior_ids)==64,'old64 cohort')
    cells=[];cohort_cells=[];changes=[];component_changes=[];witnesses=[];paired=[];metric_checks=0
    for cls in p['scope']['classes']:
        for seed in p['scope']['seeds']:
            for cond in p['scope']['conditions']:
                keys=sorted(k for k in obs if k[:3]==(cls,seed,cond));rr=[obs[k] for k in keys]
                for k,r in zip(keys,rr):
                    q=pred[k];g=cal[f'{cls}_s{seed}'];require(q['decisions']['HF']==r['baseline'],'HF baseline parity')
                    require(q['decisions']['TOP2007']==(r['scores']['HF_top']>r['thresholds']['HF_top']),'TOP2007 baseline parity')
                    old.close(q['region'][0],r['raw_max'],'map max',2e-10);old.close(q['top2007'],r['raw_top'],'map top',2e-10)
                    row=dict(class_name=cls,seed=seed,condition=cond,image=k[3],label=r['label'],has_small=r['stats']['has_small'],only_small=r['stats']['only_small'],old64=(cls,k[3]) in prior_ids)
                    paired.append(dict(**row,scores=q['scores'],decisions=q['decisions'],small_local_hits=r['stats']['small_hits']))
                    for a in ARMS:
                        base=r['baseline'];candidate=q['decisions'][a]
                        if base!=candidate:
                            transition=('new_FP' if candidate else 'corrected_FP') if not r['label'] else ('corrected_FN' if candidate else 'new_FN')
                            changes.append(dict(**row,arm=a,transition=transition,HF_score=q['scores']['HF'],score=q['scores'][a]))
                            for c in r['components']:
                                if c['small'] and c['hits']['HF']>0:
                                    component_changes.append(dict(**row,arm=a,component_id=c['component_id'],area=c['area'],hit_pixels=c['hits']['HF'],change='gained' if candidate else 'lost'))
                for arm in ARMS:
                    scores=[pred[k]['scores'][arm] for k in keys];decisions=[pred[k]['decisions'][arm] for k in keys]
                    d=old.binary_metrics(rr,decisions,'HF',scores)
                    eligible=[i for i,r in enumerate(rr) if not r['label'] or r['stats']['has_small']]
                    yy=[rr[i]['label'] for i in eligible];ss=[scores[i] for i in eligible]
                    d['small_pauc']=float(rank_statistics(yy,ss)[2][0])
                    fx,ty,_=roc_curve(yy,ss,drop_intermediate=False);stop=np.searchsorted(fx,.05,side='right')
                    oracle=float(np.trapezoid(np.r_[ty[:stop],np.interp(.05,fx[stop-1:stop+1],ty[stop-1:stop+1])],np.r_[fx[:stop],.05])/.05)
                    old.close(d['small_pauc'],oracle,'sklearn ROC partial area',1e-12)
                    old.close(d['auroc'],roc_auc_score([r['label'] for r in rr],scores),'sklearn AUROC',1e-12)
                    old.close(d['ap'],average_precision_score([r['label'] for r in rr],scores),'sklearn AP',1e-12);metric_checks+=3
                    cells.append(dict(class_name=cls,seed=seed,condition=cond,arm=arm,**d))
                    ii=[i for i,k in enumerate(keys) if (cls,k[3]) in prior_ids]
                    if ii:
                        dd=old.binary_metrics([rr[i] for i in ii],[decisions[i] for i in ii],'HF')
                        dd.update(auroc=None,ap=None,small_pauc=None)
                        cohort_cells.append(dict(class_name=cls,seed=seed,condition=cond,arm=arm,**dd))
    # Rectangles are diagnostics, never segmentation outputs or decision inputs.
    index=read(root/old.SOURCE/'evaluation/index.json')
    with tempfile.TemporaryDirectory(prefix='region-eval-mask-') as tmp:
        with zipfile.ZipFile(masks) as z:
            require(z.namelist()==['masks.npy'],'mask archive member')
            with z.open('masks.npy') as src,open(Path(tmp)/'masks.npy','wb') as dst:shutil.copyfileobj(src,dst)
        mm=np.load(Path(tmp)/'masks.npy',mmap_mode='r',allow_pickle=False)
        require(mm.shape==(3840,448,448) and mm.dtype==np.uint8,'mask shape/type')
        for i,r in enumerate(index):
            mask=mm[i];require(int(mask.sum())==r['mask448_pixels'],'GT mask/index area')
            for seed in p['scope']['seeds']:
                k=(r['class_name'],seed,r['condition'],r['image']);q=pred[k];y,x,y1,x1=q['witness']['box'];hit=int(mask[y:y1,x:x1].sum())
                witnesses.append(dict(class_name=k[0],seed=seed,condition=k[2],image=k[3],label=r['label'],alarm=q['decisions']['REGION'],width=q['witness']['width'],GT_pixels=hit,rectangle_area=(y1-y)*(x1-x),GT_total=int(r['mask448_pixels']),any_GT_overlap=hit>0))
        del mask;mm._mmap.close();del mm
    summary=summarize(cells);overall={r['arm']:r for r in summary if r['scope']=='all'}
    require(overall['HF']['FP']==407 and overall['HF']['FN']==908,'known HF counts')
    require(overall['TOP2007']['FP']==604 and overall['TOP2007']['FN']==970,'known top-only counts')
    intervals,samples=bootstrap(obs,pred,p['scope'])
    base,main=overall['HF'],overall['REGION']
    fpr_delta=main['macro_fpr']-base['macro_fpr'];recall_delta=main['macro_recall']-base['macro_recall']
    new_small=sum(r['arm']=='REGION' and r['transition']=='new_FN' and r['has_small'] for r in changes)
    lost_small=sum(r['arm']=='REGION' and r['change']=='lost' for r in component_changes)
    subgroup=[]
    for cls in p['scope']['classes']:
        for cond in p['scope']['conditions']:
            d={a:{m:float(np.mean([r[m] for r in cells if r['class_name']==cls and r['condition']==cond and r['arm']==a])) for m in ('fpr','recall')} for a in ('HF','REGION')}
            fd=d['REGION']['fpr']-d['HF']['fpr'];rd=d['REGION']['recall']-d['HF']['recall']
            subgroup.append(dict(class_name=cls,condition=cond,fpr_delta=fd,recall_delta=rd,passed=fd<=.02+1e-12 and rd>=-.02-1e-12))
    operational=dict(FPR_drop_at_least_1pp_and_CI_below_zero=fpr_delta<=-.01 and intervals['REGION_minus_HF_macro_fpr']['upper']<0,
        macro_recall_not_lower=recall_delta>=-1e-12,zero_new_small_FN=new_small==0,zero_lost_small_hits=lost_small==0,all_class_condition_bounds=all(r['passed'] for r in subgroup))
    mechanism={}
    for a in ('MULTITOP','SHUFFLED_REGION'):
        delta=main['macro_small_pauc']-overall[a]['macro_small_pauc'];ci=intervals['REGION_minus_'+a+'_macro_small_pauc']
        mechanism['beats_'+a]=dict(delta=delta,passed=delta>=.01 and ci['lower']>0,**ci)
    simple={a:main['macro_small_pauc']-overall[a]['macro_small_pauc'] for a in ('MAX','TOP2007','BOX7','BOX14','BOX28','BOX56')}
    # Equality fails added-value qualification (strict positive within numerical tolerance).
    mechanism['simple_control_deltas']=simple;mechanism['simple_controls_not_match_or_dominate']=all(v>1e-12 for v in simple.values())
    mp=all(mechanism['beats_'+a]['passed'] for a in ('MULTITOP','SHUFFLED_REGION')) and mechanism['simple_controls_not_match_or_dominate']
    op=all(operational.values())
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    require(rss<=e['max_rss_bytes'],'evaluation RSS budget')
    require(not any(k in sys.modules for k in ('torch','cupy')),'GPU libraries imported')
    out.mkdir(parents=True)
    for name,rows in [('cells.csv',cells),('summary.csv',summary),('old64_cells.csv',cohort_cells),('old64_summary.csv',summarize(cohort_cells)),('error_changes.csv.gz',changes),('small_component_changes.csv.gz',component_changes),('witness_overlap.csv.gz',witnesses),('paired_images.csv.gz',paired),('class_condition_protection.csv',subgroup)]:old.write_csv(out/name,rows)
    np.savez_compressed(out/'bootstrap_samples.npz',**samples)
    gates=dict(status='QUALIFIED_DEVELOPMENT_ONLY' if op and mp else 'NO_GO',operational_pass=op,mechanism_pass=mp,operational=operational,mechanism=mechanism,
        REGION_minus_HF_macro_fpr=fpr_delta,REGION_minus_HF_macro_recall=recall_delta,new_small_FN=new_small,lost_small_component_hits=lost_small,intervals=intervals)
    old.write_json(out/'gates.json',gates)
    old.write_json(out/'receipt.json',dict(status='COMPLETE_EVALUATED_POST_SEAL',qualification=gates['status'],prediction_receipt_sha256=sha(prediction/'receipt.json'),
        execution_sha256=sha(bundle/'execution.json'),protocol_sha256=e['protocol_sha256'],source_sha256=e['source_sha256'],
        verified_GT_inputs=checked,masks_sha256=sha(masks),observations=11520,arm_scores=115200,cells=len(cells),old64_unique_images=len(prior_ids),
        second_formula_scores_checked=115200,p_value_decisions_checked=115200,independent_library_metric_checks=metric_checks,old_metrics_replay=old_parity,
        raw_HF_pixel_metrics='UNCHANGED_BY_CONSTRUCTION: same maps/pixel thresholds, historical metrics reused, not recomputed',
        pixel_metric_source_sha256=sha(root/old.SOURCE/'evaluation/results/pixel_metrics.csv'),
        GPU_calls=0,encoder_calls=0,threads=1,seconds=time.monotonic()-t,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
        review='same-author formula/library audit; not independent personnel review',
        artifacts={x.name:sha(x) for x in out.iterdir() if x.is_file()}))
    signal.setitimer(signal.ITIMER_REAL,0)
    print(json.dumps(gates,indent=2),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('root','bundle','prediction','masks','output'):a.add_argument('--'+name,type=Path,required=True)
    x=a.parse_args();run(x.root,x.bundle,x.prediction,x.masks,x.output)
