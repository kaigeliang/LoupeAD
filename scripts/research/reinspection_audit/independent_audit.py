"""Independent archived-score audit. No producer code import or inference.

Run only after the authorized produce/evaluate pass has been sealed. Reconstructs
routes, thresholds, each stochastic joint outcome, metrics and conditional CIs.
"""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from independent_primitives import linear_quantile, robust_fit, standardized, threshold49, quota_mask


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else path.open()) as handle:
        return json.load(handle)
def csv_rows(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else path.open()) as handle:
        return list(csv.DictReader(handle))
def save(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def policy_definitions(p):
    result=[('none','none',0.,-1),('full','full',1.,-1)]
    for q in (p['primary_fraction'],*p['diagnostic_fractions']):
        for method in ('discrepancy','margin','random'):
            for repeat in range(p['random_repeats'] if method=='random' else 1):
                result.append((f'{method}_{int(100*q)}',method,q,repeat))
    return result


def select(method,q,repeat,ids,signals,p):
    if method in ('none','full'): return np.full(len(ids),method=='full',dtype=bool)
    salt=p['random_salt']+':'+str(repeat) if method=='random' else p['tie_salt']
    keys=[hashlib.sha256((salt+'\0'+image).encode()).hexdigest() for image in ids]
    priority=np.zeros(len(ids)) if method=='random' else signals[method]
    count=(Fraction(str(q))*len(ids)).numerator//(Fraction(str(q))*len(ids)).denominator
    return quota_mask(priority,keys,count)


def measures(events,y,small):
    is_small=small>0
    assert y.any() and (~y).any() and is_small.any()
    result=dict(recall=float(events[y,0].mean()),fpr=float(events[~y,0].mean()),
                small_image_recall=float(events[is_small,0].mean()),
                joint_small_hit_rate=float(events[:,1].sum()/small.sum()),
                joint_image_hit_rate=float(events[y,2].mean()),route_fraction=float(events[:,3].mean()))
    for name,column in [('new_FN',4),('rescued_FN',5),('new_FP',6),('small_hit_count_decrease_images',7),
                        ('selected_rescued_FN',8),('unselected_rescued_FN',9),('selected_new_FN',10),('unselected_new_FN',11),
                        ('second_measurement_rescued_FN',14),('second_measurement_new_FN',15)]:
        result[name]=float(events[:,column].sum())
    result.update(threshold_only_recall=float(events[y,12].mean()),threshold_only_fpr=float(events[~y,12].mean()),
                  threshold_only_joint_small_hit_rate=float(events[:,13].sum()/small.sum()))
    return result


def classify(summary,ci,oracle,support,p):
    g=p['gates'];name='discrepancy_25';c=summary['clean'][name]
    risk={condition:summary[condition][name]['fpr']<=summary[condition]['none']['fpr']+g['max_fpr_excess_vs_base']+1e-12 for condition in p['conditions']}
    risk.update(clean_cap=c['fpr']<=g['max_clean_macro_fpr']+1e-12,
                clean_class_cap=max(c['class_fpr'])<=g['max_clean_class_fpr']+1e-12,
                controls=all(abs(c['fpr']-summary['clean'][other]['fpr'])<=g['max_fpr_excess_vs_control']+1e-12 for other in ('random_25','margin_25')))
    protect={}
    for condition in p['conditions']:
        x,b=summary[condition][name],summary[condition]['none']
        protect[condition]=(x['recall']-b['recall']>=g['min_condition_recall_delta']-1e-12
                            and x['joint_small_hit_rate']-b['joint_small_hit_rate']>=g['min_condition_small_joint_delta']-1e-12
                            and all(xx-bb>=g['min_class_recall_delta']-1e-12 for xx,bb in zip(x['class_recall'],b['class_recall'])))
    benefit={}
    for entry in p['primary_contrasts']:
        metric,other=entry['metric'],entry['comparator'];key=f'{metric}:vs:{other}'
        okay=ci[key][0]>entry['lower_ci_above']
        if entry['minimum_point_gain'] is not None:
            okay=okay and c[metric]-summary['clean'][other][metric]>=entry['minimum_point_gain']-1e-12
        benefit[key]=bool(okay)
    base=summary['clean']['none']
    benefit['class_support']=sum(x>b for x,b in zip(c['class_recall'],base['class_recall']))>=g['min_supporting_classes']
    benefit['seed_support']=sum(x>b for x,b in zip(c['seed_recall'],base['seed_recall']))>=g['min_supporting_seeds']
    chance=oracle['mean_recall_gain']>=g['min_oracle_macro_recall_gain'] and oracle['pooled_baseFN_secondTP']>=g['min_pooled_baseFN_secondTP']
    if not all(support.values()):status='INCONCLUSIVE_STOP'
    elif not chance:status='NO_FIXED_BRANCH_OPPORTUNITY_STOP'
    elif not all(risk.values()) or not all(protect.values()):status='TRADEOFF_STOP'
    elif not all(benefit.values()):status='NO_ROUTING_VALUE_ESTABLISHED_STOP'
    else:status='ELIGIBLE_FOR_INDEPENDENT_CONFIRMATION_ONLY'
    return dict(status=status,risk_checks=risk,protection_checks=protect,benefit_checks=benefit,
                oracle_opportunity=bool(chance),support=support,next_experiment_authorized=False)


def main(a):
    started=time.monotonic();root=a.repo;af=root/'research/outputs/course_p3_af_v1'
    protocol_path=root/'research/outputs/selective_reinspection_v1/protocol.json'
    p=read(protocol_path);seal=read(a.run/'prepare.json');result=a.run/'results'
    claimed=read(result/'summary.json') if (result/'summary.json').exists() else None
    checks={};comparisons={}
    initial_result_hashes={name:sha(result/name) for name in ('support.json','events.npz','bootstrap.npz','cells.json','oracle.json')}
    def require(name,okay):
        checks[name]=bool(okay)
        if not okay: raise AssertionError(name)
    def compare(name,own,other,tolerance=2e-11):
        failures=[];largest=[0.]
        def walk(x,y,where):
            if isinstance(x,dict):
                if not isinstance(y,dict) or set(x)!=set(y): failures.append(where+':keys');return
                for key in x: walk(x[key],y[key],where+'.'+str(key))
            elif isinstance(x,(list,tuple,np.ndarray)):
                if not isinstance(y,(list,tuple,np.ndarray)) or len(x)!=len(y):failures.append(where+':length');return
                for i,(xx,yy) in enumerate(zip(x,y)):walk(xx,yy,where+f'[{i}]')
            elif isinstance(x,(str,bool)) or x is None:
                if x!=y:failures.append(where+':value')
            else:
                if y is None or not math.isfinite(float(x)) or not math.isfinite(float(y)):failures.append(where+':nonfinite');return
                error=abs(float(x)-float(y));largest[0]=max(largest[0],error)
                if error>tolerance:failures.append(where+f':delta={error}')
        walk(own,other,name)
        comparisons[name]=dict(pass_=not failures,maximum_absolute_error=largest[0],discrepancies=failures[:10])
    def array_compare(name,own,other,tolerance=2e-11):
        same=own.shape==other.shape
        error=float(np.max(np.abs(own-other))) if same and own.size else 0.
        comparisons[name]=dict(pass_=bool(same and np.isfinite(own).all() and np.isfinite(other).all() and error<=tolerance),
                               maximum_absolute_error=error,shapes=[list(own.shape),list(other.shape)])
    require('protocol_seal',sha(protocol_path)==seal['protocol_sha256'])
    require('source_seal',sha(root/'scripts/research/run_selective_reinspection.py')==seal['source_sha256'])
    if claimed is not None:
        require('summary_protocol_seal',claimed['protocol_sha256']==seal['protocol_sha256'])
        require('summary_source_seal',claimed['source_sha256']==seal['source_sha256'])
    old_hashes=read(af/'artifact_manifest.json')['sha256']
    for rel,digest in p['input_sha256'].items():require('input_hash:'+rel,sha(root/rel)==digest)
    for filename in ('scores.json.gz','components.csv.gz','normal_fits.json','thresholds.json','per_class.csv','execution_protocol.json'):
        require('historical_archive_hash:'+filename,sha(af/filename)==old_hashes[filename])
    for filename,digest in seal['artifact_sha256'].items():require('prepared_artifact:'+filename,sha(a.run/filename)==digest)
    if (result/'files.json').exists():
        for filename,digest in read(result/'files.json').items():require('result_artifact:'+filename,sha(result/filename)==digest)
    source=read(af/'scores.json.gz');manifest=read(root/'research/outputs/course_p1p2/manifest.json')
    split=read(root/'research/outputs/p3_design_20261022/normal_split_design.json')['classes']
    labels={r['image']:bool(r['label']) for r in manifest['samples']}
    grouping=defaultdict(list)
    for row in source:grouping[row['class_name'],row['seed'],row['condition'],row['role']].append(row)
    require('unique_score_rows',len(source)==len({(r['class_name'],r['seed'],r['condition'],r['image']) for r in source})==13320)
    components={}
    for row in csv_rows(af/'components.csv.gz'):
        if row['arm'] in ('AD','Amulti'):
            key=(row['class_name'],int(row['seed']),row['condition'],row['image'],row['arm'])
            require('component_unique:'+str(key),key not in components);components[key]=row
    old_thresholds=read(af/'thresholds.json')
    historical={(r['class_name'],int(r['seed']),r['condition'],r['arm']):r for r in csv_rows(af/'per_class.csv')}
    archives={name:np.load(path,allow_pickle=False) for name,path in (
        ('predictions',a.run/'predictions.npz'),('events',result/'events.npz'),('bootstrap',result/'bootstrap.npz'))}
    policies=policy_definitions(p);names=list(dict.fromkeys(t[0] for t in policies))
    fits={};calibration=[];cells=[];details=[];oracles=[];unique=set();supports={}
    bootdata={};bootlabels={};bootsmall={};array_keys=[]
    for cls in p['classes']:
        fitids,calids=split[cls]['normal_fit'],split[cls]['normal_threshold']
        require('fit_threshold_unique:'+cls,len(fitids)==len(set(fitids))==50 and len(calids)==len(set(calids))==50 and not set(fitids)&set(calids))
        for seed in p['seeds']:
            refs=manifest['classes'][cls]['references'][str(seed)]['4']
            require(f'104_normal_identities:{cls}:{seed}',len(refs)==4 and len(set(refs+fitids+calids))==104)
            normal={r['image']:r for r in grouping[cls,seed,'clean','calibration']}
            require(f'normal_pool:{cls}:{seed}',set(normal)==set(fitids+calids) and all(not labels[i] for i in normal))
            fit={arm:robust_fit(np.array([normal[i]['scores'][arm] for i in fitids])) for arm in ('AD_P','Amulti','AD')}
            fit['local']=robust_fit(np.array([normal[i]['ad_map_max'] for i in fitids]))
            anchor=threshold49([normal[i]['scores']['AD_P'] for i in fitids])
            fits[f'{cls}:{seed}']=dict(scalers={arm:[f['median'],f['scale']] for arm,f in fit.items()},margin_anchor_fit_only=anchor)
            def numeric(rr):
                ids=[r['image'] for r in rr]
                base=standardized([r['scores']['AD_P'] for r in rr],fit['AD_P'])
                second=standardized([r['scores']['Amulti'] for r in rr],fit['Amulti'])
                discrepancy=standardized([r['ad_map_max'] for r in rr],fit['local'])-standardized([r['scores']['AD'] for r in rr],fit['AD'])
                margin=-np.abs(base-standardized(anchor,fit['AD_P']))
                require('finite_numeric:'+str((cls,seed,ids[0])),all(np.isfinite(v).all() for v in (base,second,discrepancy,margin)))
                return ids,base,second,dict(discrepancy=discrepancy,margin=margin)
            ci,cb,cs,signals=numeric([normal[i] for i in calids]);cal_policies=[]
            for name,method,q,repeat in policies:
                route=select(method,q,repeat,ci,signals,p)
                mixed=np.where(route,cs,cb);tau=threshold49(mixed)
                cal_policies.append((name,method,q,repeat,tau))
                calibration.append(dict(class_name=cls,seed=seed,policy=name,repeat=repeat,threshold=tau,
                    calibration_routed=[im for im,yes in zip(ci,route) if yes],calibration_exceedances=int((mixed>tau).sum())))
            for condition in p['conditions']:
                rr=sorted(grouping[cls,seed,condition,'test'],key=lambda r:r['image'])
                ids,base,second,signals=numeric(rr);N=len(ids);y=np.array([labels[i] for i in ids])
                require(f'test_identity:{cls}:{seed}:{condition}',set(ids)==set(manifest['classes'][cls]['test']) and not set(ids)&set(refs+fitids+calids))
                key=f'{cls}:{seed}:{condition}';cells.append(dict(key=key,class_name=cls,seed=seed,condition=condition,ids=ids))
                h=np.zeros((N,2));hit=np.zeros((N,2));small=np.zeros(N);regions=np.zeros(N)
                for i,image in enumerate(ids):
                    if not y[i]:continue
                    for j,arm in enumerate(('AD','Amulti')):
                        component=components[cls,seed,condition,image,arm]
                        h[i,j]=int(component['small_hits']);hit[i,j]=int(component['gt_any_hit'])
                        if j:require('component_geometry:'+key+':'+image,small[i]==int(component['small_regions']) and regions[i]==int(component['regions']))
                        small[i]=int(component['small_regions']);regions[i]=int(component['regions'])
                require('valid_component_counts:'+key,np.all(h>=0) and np.all(h<=small[:,None]) and np.isin(hit,[0,1]).all())
                require('nonzero_metric_denominators:'+key,y.any() and (~y).any() and small.sum()>0)
                old=[]
                for j,arm in enumerate(('AD_P','Amulti')):
                    prediction=np.array([r['scores'][arm]>old_thresholds[cls][str(seed)][arm] for r in rr])
                    old.append(prediction);hist=historical[cls,seed,condition,arm]
                    compare('historical_rates:'+key+':'+arm,dict(recall=float(prediction[y].mean()),fpr=float(prediction[~y].mean()),joint_tp=int((prediction*hit[:,j]).sum())),
                            {k:float(hist[k]) for k in ('recall','fpr','joint_tp')},1e-12)
                supports[key]=bool(y.sum()>=p['gates']['min_class_anomalies'] and (~y).sum()>=p['gates']['min_class_normals'] and (small>0).sum()>=p['gates']['min_class_small_images'])
                opportunity=y&~old[0]&old[1];quota=int(Fraction(str(p['primary_fraction']))*N)
                gains=old[1]*h[:,1]-old[0]*h[:,0];best=sorted((v for v in gains if v>0),reverse=True)[:quota]
                oracle=dict(baseFN_secondTP=int(opportunity.sum()),recall_gain=min(quota,int(opportunity.sum()))/int(y.sum()),
                            added_small_hits=float(sum(best)),recall_routes_used=min(quota,int(opportunity.sum())),small_routes_used=len(best),
                            class_name=cls,seed=seed,condition=condition,joint_small_gain=float(sum(best)/small.sum()))
                oracles.append(oracle)
                if condition=='clean':unique.update((cls,image) for image,yes in zip(ids,opportunity) if yes)
                packed=defaultdict(list);events=defaultdict(list)
                for name,method,q,repeat,tau in cal_policies:
                    route=select(method,q,repeat,ids,signals,p);prediction=np.where(route,second,base)>tau
                    at_tau=base>tau
                    packed[name].append(np.stack([route,prediction,route&prediction,~route&prediction,at_tau,
                        route&~at_tau&prediction,route&at_tau&~prediction]).astype(float))
                    selected_hits=np.where(route,h[:,1],h[:,0]);selected_any=np.where(route,hit[:,1],hit[:,0])
                    event=np.stack([prediction,prediction*selected_hits,prediction*selected_any,route,
                                    ~prediction&y&old[0],prediction&y&~old[0],prediction&~y&~old[0],
                                    prediction*selected_hits<old[0]*h[:,0],
                                    route&prediction&y&~old[0],~route&prediction&y&~old[0],
                                    route&~prediction&y&old[0],~route&~prediction&y&old[0],
                                    at_tau,at_tau*h[:,0],route&~at_tau&prediction&y,route&at_tau&~prediction&y],axis=1).astype(float)
                    events[name].append(event)
                per=[]
                for name in names:
                    pred=np.mean(packed[name],axis=0);event=np.mean(events[name],axis=0)
                    archive_key=key+'|'+name;array_keys.append(archive_key)
                    array_compare('prediction:'+archive_key,pred,archives['predictions'][archive_key])
                    array_compare('joint_events:'+archive_key,event,archives['events'][archive_key])
                    if name in ('none','full'):require('endpoint_parity:'+archive_key,np.array_equal(pred[1],old[0 if name=='none' else 1]))
                    per.append(event);details.append(dict(class_name=cls,seed=seed,condition=condition,policy=name,**measures(event,y,small)))
                if condition=='clean':
                    if cls in bootlabels:
                        require('bootstrap_same_sources:'+key,np.array_equal(y,bootlabels[cls]) and np.array_equal(small,bootsmall[cls]))
                    bootdata.setdefault(cls,[]).append(np.stack(per,axis=1));bootlabels[cls]=y;bootsmall[cls]=small
        print('REINSPECTION_AUDITED_CLASS',cls,flush=True)
    require('prediction_inventory',set(array_keys)==set(archives['predictions'].files)==set(archives['events'].files))
    compare('fit_scalers',fits,read(a.run/'fits.json'))
    compare('calibration_routes_and_thresholds',calibration,read(a.run/'calibration.json'))
    compare('prepared_cells',cells,read(a.run/'cells.json'))
    compare('per_cell_metrics',details,read(result/'cells.json'))
    compare('all_fixed_decision_oracles',oracles,read(result/'oracle.json'))
    summary={}
    count_metrics=('new_FN','rescued_FN','new_FP','small_hit_count_decrease_images','selected_rescued_FN','unselected_rescued_FN',
                   'selected_new_FN','unselected_new_FN','second_measurement_rescued_FN','second_measurement_new_FN')
    for condition in p['conditions']:
        summary[condition]={}
        for name in names:
            data=[r for r in details if r['condition']==condition and r['policy']==name]
            require('summary_cell_count:'+condition+':'+name,len(data)==len(p['classes'])*len(p['seeds']))
            values={k:float(sum(r[k] for r in data)/len(data)) for k in data[0] if k not in ('class_name','seed','condition','policy')}
            for k in count_metrics:values[k+'_sum_repeated_seeds']=sum(r[k] for r in data)
            for endpoint in ('recall','fpr','joint_small_hit_rate'):
                values['class_'+endpoint]=[float(np.mean([r[endpoint] for r in data if r['class_name']==cls])) for cls in p['classes']]
                values['seed_'+endpoint]=[float(np.mean([r[endpoint] for r in data if r['seed']==seed])) for seed in p['seeds']]
            summary[condition][name]=values
    if claimed is not None:compare('all_macro_class_seed_metrics',summary,claimed['metrics'])
    rng=np.random.default_rng(p['bootstrap_seed']);B=p['bootstrap_draws'];boot=np.zeros((B,len(names),4))
    for cls in p['classes']:
        y,sm=bootlabels[cls],bootsmall[cls];N=len(y)
        weights=np.zeros((B,N));values=np.mean(bootdata[cls],axis=0)
        for group in (np.flatnonzero(~y),np.flatnonzero(y&(sm>0)),np.flatnonzero(y&(sm==0))):
            if not len(group):continue
            draws=rng.integers(0,len(group),size=(B,len(group)))
            np.add.at(weights,(np.repeat(np.arange(B),len(group)),group[draws].ravel()),1)
        # Shared original-image histogram weights across all seeds and policies.
        anomaly_weights=weights*y[None,:]/y.sum()
        normal_weights=weights*(~y)[None,:]/(~y).sum()
        small_weights=weights*(sm>0)[None,:];small_weights/=small_weights.sum(1)[:,None]
        boot[:,:,0]+=np.einsum('bn,np->bp',anomaly_weights,values[:,:,0])/len(p['classes'])
        boot[:,:,1]+=np.einsum('bn,np->bp',normal_weights,values[:,:,0])/len(p['classes'])
        boot[:,:,2]+=np.einsum('bn,np->bp',weights,values[:,:,1])/(weights@sm)[:,None]/len(p['classes'])
        boot[:,:,3]+=np.einsum('bn,np->bp',small_weights,values[:,:,0])/len(p['classes'])
    array_compare('all_paired_bootstrap_values',boot,archives['bootstrap']['values'])
    ci={};candidate=names.index('discrepancy_25');tail=.05/(2*len(p['primary_contrasts']))
    endpoint_column=dict(recall=0,joint_small_hit_rate=2,small_image_recall=3)
    for contrast in p['primary_contrasts']:
        metric,other=contrast['metric'],contrast['comparator'];column=endpoint_column[metric]
        difference=boot[:,candidate,column]-boot[:,names.index(other),column]
        ci[f'{metric}:vs:{other}']=[linear_quantile(difference,tail),linear_quantile(difference,1-tail)]
    if claimed is not None:compare('eight_simultaneous_intervals',ci,claimed['simultaneous_ci'])
    clean_oracles=[o for o in oracles if o['condition']=='clean']
    oracle=dict(mean_recall_gain=float(np.mean([o['recall_gain'] for o in clean_oracles])),
                mean_joint_small_gain=float(np.mean([o['joint_small_gain'] for o in clean_oracles])),
                pooled_baseFN_secondTP=len(unique),repeated_seed_baseFN_secondTP=sum(o['baseFN_secondTP'] for o in clean_oracles),
                unique_opportunity_ids=sorted(unique),scope=p['oracle']['scope'])
    if claimed is not None:compare('clean_oracle_summary',oracle,claimed['oracle_clean'])
    verdict=classify(summary,ci,oracle,supports,p)
    if claimed is not None:compare('all_gates_and_decision',verdict,claimed['decision'])
    for filename,digest in initial_result_hashes.items():require('existing_results_unchanged:'+filename,sha(result/filename)==digest)
    passed=all(checks.values()) and all(v['pass_'] for v in comparisons.values())
    receipt=dict(audit_status=('PASS' if claimed is not None else 'PENDING_PRODUCER_SUMMARY') if passed else 'FAIL',
                 audit_script_sha256=sha(Path(__file__)),audit_primitives_sha256=sha(Path(__file__).with_name('independent_primitives.py')),
                 producer_imports=False,new_gpu_forwards=0,raw_images_or_pixel_masks_read=False,
                 integrity_checks_passed=sum(checks.values()),comparisons=comparisons,independent_decision=verdict,
                 independent_clean_metrics=summary['clean'],simultaneous_ci=ci,oracle_clean=oracle,
                 protocol_sha256=sha(protocol_path),producer_summary_sha256=sha(result/'summary.json') if claimed is not None else None,run=str(a.run),
                 audited_existing_result_sha256=initial_result_hashes,
                 scope='Independent replay from sealed existing scores and map-only component summaries; fixed-route conditional bootstrap, not model reproduction.',
                 elapsed_seconds=time.monotonic()-started)
    a.output.mkdir(parents=True,exist_ok=True)
    save(a.output/'independent_reconstruction.json',dict(decision=verdict,metrics=summary,simultaneous_ci=ci,oracle_clean=oracle,policies=names))
    receipt['independent_reconstruction_sha256']=sha(a.output/'independent_reconstruction.json')
    save(a.output/'independent_receipt.json',receipt)
    np.savez_compressed(a.output/'independent_bootstrap.npz',values=boot)
    print(json.dumps(dict(audit_status=receipt['audit_status'],decision=verdict['status'],checks=receipt['integrity_checks_passed'],
                         max_error=max(v.get('maximum_absolute_error',0) for v in comparisons.values()),receipt=str(a.output/'independent_receipt.json')),indent=2))
    return 0 if passed else 1


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--output',type=Path,default=Path(__file__).parent)
    sys.exit(main(parser.parse_args()))
