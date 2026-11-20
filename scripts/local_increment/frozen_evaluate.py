"""Post-seal all-normal/all-query evaluation; no fitting or model selection."""
import argparse,csv,gzip,json
from pathlib import Path
import numpy as np
from core import ARMS,CONDITIONS,top1
from frozen_run import read,write,sha,require


def evaluate(root):
    p=read(root/'protocol.json');run=root/'attempt01';seal=read(run/'prediction_seal.json')
    require(p['status']=='FROZEN' and p['arms']==list(ARMS),'frozen protocol/arms')
    require(seal['status']=='SEALED_PRE_GT' and seal['GT_decodes']==0,'pre GT seal')
    require(sha(root/'protocol.json')==seal['protocol_sha256'],'protocol')
    require(sha(root/'contract.json')==seal['contract_sha256'],'contract identity')
    for rel,h in read(root/'contract.json')['files'].items():require(sha(root/rel)==h,'source pin')
    for rel,h in seal['files'].items():require(sha(run/rel)==h,'sealed file')
    for r in read(run/'array_manifest.json'):require(sha(run/r['file'])==r['sha256'],'sealed array')
    for rel,h in seal['bindings'].items():require(sha(rel)==h,'original bound input')
    require(p['stage']=='FROZEN_CHECKPOINT_DIAGNOSTIC' and seal['updates']==0,'no retraining')
    training_root=Path(p['training_root']);oldtrain=training_root/'attempt01'
    for rel,h in p['training_bindings'].items():require(sha(training_root/rel)==h,'old training source')
    cr=read(run/'checkpoint_receipt.json');require(cr['status']=='FROZEN_CHECKPOINTS_LOADED_BEFORE_QUERY' and cr['new_optimizer_updates']==0,'frozen checkpoint receipt')
    require(cr['training_root']==str(training_root),'exact checkpoint source root')
    trseal=read(oldtrain/'training_seal.json');require(trseal['status']=='PROXY_COLLAPSE_STOP','original stop retained')
    require(sha(oldtrain/'training_seal.json')==cr['training_seal_sha256'] and sha(oldtrain/'training.json')==cr['training_sha256']==trseal['training_sha256'],'training source identity')
    training=read(oldtrain/'training.json');require(len(training)==8,'training arm count')
    require({(t['class_name'],t['arm']) for t in training}=={(c,a) for c in p['classes'] for a in ('ordinary','protected','shuffled','synthetic')},'training coverage')
    for t in training:require(sha(oldtrain/t['checkpoint'])==t['sha256']==p['checkpoint_sha256'][t['class_name']+'/'+t['arm']] and t['history'][-1]['step']==p['updates']-1,'checkpoint frozen last step')
    require(len(cr['checkpoints'])==8,'8 loaded checkpoints')
    require({(t['class_name'],t['arm']) for t in cr['checkpoints']}=={(c,a) for c in p['classes'] for a in ('ordinary','protected','shuffled','synthetic')},'exact loaded arm coverage')
    for t in cr['checkpoints']:require(sha(t['file'])==p['checkpoint_sha256'][t['class_name']+'/'+t['arm']]==t['sha256'],'loaded state identity')
    records=read(run/'predictions.json');tau=read(run/'thresholds.json')
    co=read(Path(p['parent'])/'cohort.json');sources={r['id']:r for r in co['samples']}
    expected={(r['id'],c) for r in co['samples'] for c in (('clean',) if r['role']=='cal' else CONDITIONS)}
    require(len(records)==936 and len({(r['id'],r['condition']) for r in records})==936 and {(r['id'],r['condition']) for r in records}==expected,'exact cohort condition coverage')
    arrays={r['file']:r['sha256'] for r in read(run/'array_manifest.json')}
    for r in records:
        require(r['role']==sources[r['id']]['role'] and r['class_name']==sources[r['id']]['class_name'],'role/class')
        require(arrays[r['file']]==r['sha256'] and arrays[r['feature_file']]==r['feature_sha256'],'record array binding')
    raw_control=read(root/'raw_control.json')
    for cls in p['classes']:
        cal=[r for r in records if r['class_name']==cls and r['role']=='cal'];require(len(cal)==20 and all(sources[r['id']]['label']==0 for r in cal),'cal20 normal')
        for j,a in enumerate(ARMS):
            v=[r['scores'][j] for r in cal];expected_tau=max(v) if a=='raw_two_layer' else float(np.quantile(v,.95,method='linear'))
            require(abs(tau[cls][a]-expected_tau)<1e-12,'replay calibration '+a)
        require(abs(tau[cls]['raw_two_layer']-raw_control['thresholds'][cls])<1e-12,'historical rawdual calibration')
    old=Path(p['acquisition']);old_receipt=read(old/'evaluation/receipt.json')
    require(sha(old/'evaluation/receipt.json')==p['acquisition_sha256']['evaluation/receipt.json'],'old evaluation receipt')
    old_records={(r['id'],r['condition']):r for r in read(old/'predictions.json')}
    for r in records:
        if r['role']=='query':
            rel='masks/'+Path(old_records[r['id'],r['condition']]['file']).name
            require(sha(old/'evaluation'/rel)==old_receipt['outputs'][rel],'all GT grids before use')
    out=run/'evaluation';out.mkdir();rows=[];support={}
    for r in records:
        require(len(r['scores'])==len(ARMS),'arm count')
        with np.load(run/r['file']) as z:maps=z['maps'].copy();hw=z['grid_hw'];keep=z['keep']
        for j,a in enumerate(ARMS):
            if a=='rotation_score_mean':continue
            recomputed=top1(maps[j]) if a in ('official','rotation_map_mean') or a.endswith('_top') else float(maps[j].max())
            require(abs(recomputed-r['scores'][j])<1e-12,'all score recompute '+a)
        if r['role']!='query':continue
        source=sources[r['id']];oldrow=old_records[r['id'],r['condition']]
        maskrel='masks/'+Path(oldrow['file']).name
        require(sha(old/'evaluation'/maskrel)==old_receipt['outputs'][maskrel],'old GT grid pin')
        with np.load(old/'evaluation'/maskrel) as z:frac=z['gt_fraction'];valid=z['valid_fraction']
        require(len(frac)==int(np.prod(hw)),'grid geometry')
        k=max(1,int(len(frac)*.01));official_alert=r['scores'][0]>tau[r['class_name']]['official']
        official_top=np.argsort(-maps[0],kind='stable')[:k]
        for j,a in enumerate(ARMS):
            threshold=tau[r['class_name']][a];score=r['scores'][j];alarm=score>threshold
            peak=int(maps[j].argmax())
            if a=='raw_two_layer':
                alarm=bool(alarm or official_alert)
                # OR support includes both actually firing branches.
                contributing=np.flatnonzero(maps[j]>threshold)
                if official_alert:contributing=np.unique(np.concatenate((contributing,official_top)))
                curve_score=max(score/threshold,r['scores'][0]/tau[r['class_name']]['official'])
            elif a=='rotation_score_mean':
                with np.load(old/oldrow['file']) as z:views=z['views'][:,0].copy().reshape(4,-1).astype(np.float64)
                views[:,~keep]=0
                require(abs(np.mean([top1(v) for v in views])-score)<1e-12,'rotation score mean')
                contributing=np.unique(np.concatenate([np.argsort(-v,kind='stable')[:k] for v in views]));curve_score=score
            elif a.endswith('_max') or a=='raw_max':
                contributing=np.flatnonzero(maps[j]>threshold) if alarm else np.array([peak]);curve_score=score
            else:contributing=np.argsort(-maps[j],kind='stable')[:k];curve_score=score
            hit=bool((frac[contributing]>0).any());validhit=bool(((frac[contributing]>0)&(valid[contributing]==1)).any())
            row=dict(id=r['id'],class_name=r['class_name'],condition=r['condition'],arm=a,label=int(source['label']),
                score=score,threshold=threshold,curve_score=curve_score,alarm=bool(alarm),peak=peak,
                GT_assessable=bool(source['label']==0 or (frac>0).any()),
                peak_GT=bool(frac[peak]>0),peak_valid=bool(valid[peak]==1),support_GT=hit,
                valid_support_GT=validhit,any_incomplete_support=bool((valid[contributing]<1).any()),
                contributing_cells=int(len(contributing)))
            rows.append(row);support[r['id'],r['condition'],a]=dict(indices=contributing.tolist(),
                gt_fraction=frac[contributing].tolist(),valid_fraction=valid[contributing].tolist())
    keys={(r['id'],r['condition'],r['arm']):r for r in rows}
    for r in rows:
        clean=keys[r['id'],'clean',r['arm']];oc=keys[r['id'],'clean','official']
        r['new_FP_vs_clean']=bool(r['label']==0 and r['alarm'] and not clean['alarm'])
        r['new_FN_vs_clean']=bool(r['label']==1 and not r['alarm'] and clean['alarm'])
        r['harm_on_official_clean_correct']=bool((oc['alarm']==bool(r['label'])) and r['alarm']!=bool(r['label']))
    with gzip.open(out/'per_image.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summaries=[]
    for cls in p['classes']+['pooled']:
        for cond in list(CONDITIONS)+['nonclean']:
            for arm in ARMS:
                rs=[r for r in rows if r['arm']==arm and (cls=='pooled' or cls==r['class_name']) and (r['condition']!='clean' if cond=='nonclean' else r['condition']==cond)]
                summaries.append(dict(class_name=cls,condition=cond,arm=arm,
                    normal=sum(r['label']==0 for r in rs),anomaly=sum(r['label']==1 for r in rs),
                    FP=sum(r['label']==0 and r['alarm'] for r in rs),FN=sum(r['label']==1 and not r['alarm'] for r in rs),
                    new_FP=sum(r['new_FP_vs_clean'] for r in rs),new_FN=sum(r['new_FN_vs_clean'] for r in rs),
                    harm_official_clean_correct=sum(r['harm_on_official_clean_correct'] for r in rs)))
    summary={(r['class_name'],r['condition'],r['arm']):r for r in summaries};ids=sorted({r['id'] for r in rows})
    worst={}
    for arm in ARMS:
        worst[arm]={key:sum(any(keys[i,c,arm]['alarm']!=bool(sources[i]['label']) for c in CONDITIONS) for i in ids if sources[i]['label']==label) for key,label in [('FP_sources',0),('FN_sources',1)]}
    comparisons=[];changes=[];gates={};intervals={}
    # Each predefined readout reported, main readout max is frozen before training.
    for candidate in ('protected_top','protected_max'):
        controls=['official','raw_max','raw_two_layer','rotation_map_mean','rotation_score_mean',
                  'ordinary_'+candidate.split('_')[-1],'synthetic_'+candidate.split('_')[-1],'shuffled_'+candidate.split('_')[-1]]
        for control in controls:
            for condition in ('clean','nonclean','all'):
                rs=[r for r in rows if r['arm']==candidate and (condition=='all' or (r['condition']!='clean' if condition=='nonclean' else r['condition']=='clean'))]
                d=dict(candidate=candidate,control=control,condition=condition,rescued_FN=0,new_FN=0,new_FP=0,removed_FP=0,GT_supported_rescues=0,GT_supported_losses=0,nonGT_rescues=0,GT_unassessable_rescues=0)
                for r in rs:
                    q=keys[r['id'],r['condition'],control]
                    if r['alarm']==q['alarm']:continue
                    if r['label']:
                        if r['alarm']:
                            d['rescued_FN']+=1;d['GT_supported_rescues']+=int(r['support_GT'])
                            d['nonGT_rescues']+=int(r['GT_assessable'] and not r['support_GT'])
                            d['GT_unassessable_rescues']+=int(not r['GT_assessable'])
                        else:d['new_FN']+=1;d['GT_supported_losses']+=int(q['support_GT'])
                    elif r['alarm']:d['new_FP']+=1
                    else:d['removed_FP']+=1
                    if condition=='all':changes.append(dict(candidate=candidate,control=control,row=r,control_row=q,support=support[r['id'],r['condition'],candidate],control_support=support[r['id'],r['condition'],control]))
                comparisons.append(d)
            cs=summary['pooled','clean',candidate];bs=summary['pooled','clean',control]
            cn=summary['pooled','nonclean',candidate];bn=summary['pooled','nonclean',control]
            d=next(x for x in comparisons if x['candidate']==candidate and x['control']==control and x['condition']=='nonclean')
            gates[candidate+'_vs_'+control]=dict(clean_FP=cs['FP']<=bs['FP'],clean_FN=cs['FN']<=bs['FN'],
                shift_FP=cn['FP']<=bn['FP'],shift_FN_gain=cn['FN']<bn['FN'],
                normal_worst=worst[candidate]['FP_sources']<=worst[control]['FP_sources'],
                GT_net_positive=d['GT_supported_rescues']>d['GT_supported_losses'])
            # Class x label stratified source bootstrap retains all six shifts per source.
            vectors=[]
            for i in ids:
                y=sources[i]['label'];a=[keys[i,c,candidate] for c in CONDITIONS[1:]];b=[keys[i,c,control] for c in CONDITIONS[1:]]
                diff=sum(r['alarm']!=bool(y) for r in a)-sum(r['alarm']!=bool(y) for r in b)
                vectors.append([diff if y==0 else 0,diff if y==1 else 0])
            vec=np.array(vectors);strata=[[n for n,i in enumerate(ids) if sources[i]['class_name']==c and sources[i]['label']==y] for c in p['classes'] for y in (0,1)]
            rng=np.random.default_rng(20261104);boot=[]
            for _ in range(2000):boot.append(vec[np.concatenate([rng.choice(s,len(s),replace=True) for s in strata])].sum(0))
            intervals[candidate+'_vs_'+control]=np.quantile(boot,[.025,.975],axis=0).tolist()
    from sklearn.metrics import roc_curve,roc_auc_score
    curves=[]
    for cls in p['classes']:
        for cond in CONDITIONS:
            for a in ARMS:
                rs=[r for r in rows if r['class_name']==cls and r['condition']==cond and r['arm']==a]
                labels=[r['label'] for r in rs];scores=[r['curve_score'] for r in rs]
                fpr,tpr,thresholds=roc_curve(labels,scores,drop_intermediate=False)
                curves.append(dict(class_name=cls,condition=cond,arm=a,auc=float(roc_auc_score(labels,scores)),
                    fpr=fpr.tolist(),tpr=tpr.tolist(),thresholds=[float(t) if np.isfinite(t) else None for t in thresholds]))
    required=['official','ordinary_max','synthetic_max','raw_max','raw_two_layer','rotation_map_mean','rotation_score_mean']
    passed=all(all(gates['protected_max_vs_'+c].values()) for c in required)
    write(out/'summary.json',dict(status='DEVELOPMENT_SIGNAL' if passed else 'NO_GO_FIXED_RECIPE',
        primary='protected_max; protected_top is prespecified secondary, no posthoc selection',
        by_condition=summaries,worst=worst,gates=gates,comparisons=comparisons,paired_count_ci95=intervals,
        scope='128 historically exposed sources, seed0, paired digital conditions, no independent confirmation',
        support_caveat='GT grid overlap only; nonGT does not automatically mean background; rotation_score_mean uses per-view contributor union'))
    write(out/'changes.json',changes);write(out/'roc_curves.json',curves)
    write(out/'receipt.json',dict(status='COMPLETE',seal_sha256=sha(run/'prediction_seal.json'),rows=len(rows),
        GT_policy='reuse hash-verified post-seal GT grids; zero new GT decoding',
        outputs={str(f.relative_to(out)):sha(f) for f in out.iterdir() if f.is_file()}))
    print(json.dumps(dict(status='DEVELOPMENT_SIGNAL' if passed else 'NO_GO_FIXED_RECIPE',
        pooled=[s for s in summaries if s['class_name']=='pooled' and s['condition'] in ('clean','nonclean')])),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);evaluate(a.parse_args().root.resolve())
