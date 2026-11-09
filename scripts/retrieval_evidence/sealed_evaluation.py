"""Future sealed AB-016 evaluation. Current implementation contract denies entry.

The public entry validates producer sealing before any GT read. The internal
engine is separately testable with synthetic callbacks. No encoder or RGB loader.
"""
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, label as connected_components
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from scripts.context_mixture.evaluate import exact_pixel_metrics
from .core import ARMS as LEARNED
from .evaluation import scoring_support, paired_decisions

# Preserve legacy sealed NPZ keys; these aliases name the frozen design arms.
PROTOCOL_ALIASES = {'AD_official_native':'AD_official','CropFusion_K_Hi':'CropFusion_K'}
BASE = ('AD_official','CropFusion_K','LoFusion_K','simple_independent_mid_deep_mean')
ARMS = BASE + tuple(LEARNED)
NATIVE = (BASE[0],BASE[3]) + tuple(LEARNED)
PIXEL_READOUT = (BASE[1],BASE[2])
CACHED_PIXEL = BASE[:3]
MECHANISM = ('query_only','distance_only','residual_only_nonlinear','shuffled_reference')


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def key(row):return row['dataset'],row['image']
def class_key(row):return row['dataset']+'/'+row['class_name']


def top1(grid):
    a=np.asarray(grid,np.float64).ravel()
    require(len(a)>0 and np.isfinite(a).all(),'Invalid score grid')
    return float(np.sort(a)[-max(1,int(len(a)*.01)):].mean())


def _native(run,entry):
    path=Path(run)/entry['path']
    require(sha(path)==entry['sha256'],'Grid bytes changed')
    with np.load(path,allow_pickle=False) as z:
        require(set(NATIVE).issubset(z.files) and 'keep' in z.files,'Missing native arm/gridkeep')
        grids={a:z[a].copy() for a in NATIVE};keep=z['keep'].copy()
    require(keep.ndim==2 and keep.dtype==bool and min(keep.shape)>0,'Invalid native keep')
    for a,g in grids.items():
        require(g.shape==keep.shape and np.isfinite(g).all(),'Native shape/nonfinite '+a)
        require(not np.any(g[~keep]!=0),'Native score outside query keep '+a)
    return grids,keep


def validate_tables(scope,rows,gridindex,taus):
    """Independent semantic gate after producer SHA gate; no GT callbacks here."""
    expected={};classes=set()
    for sc in scope:
        ck=class_key(sc);require(ck not in classes,'Duplicate scope class');classes.add(ck)
        require(len(sc['calibration'])==20,'Expected exactly20 normalcal')
        require(len(set(sc['reference']))==4,'Expected K4 original references')
        require(not(set(sc['reference'])&set(sc['calibration']+sc['test'])),'Reference/query overlap')
        for role in ('calibration','test'):
            for im in sc[role]:
                k=sc['dataset'],im;require(k not in expected,'Duplicate scope image')
                asset=sc['expected_assets'][im]
                require(asset['label'] in (0,1),'Invalid asset label')
                require(role!='calibration' or asset['label']==0,'Anomalous calibration')
                require(len(asset['size_wh'])==2 and min(asset['size_wh'])>0,'Invalid original size')
                require(asset.get('mask') is None and asset.get('mask_sha256') is None if asset['label']==0 else bool(asset.get('mask') and asset.get('mask_sha256')),'Invalid GT asset role')
                expected[k]=(sc,role,asset)
        testassets=[sc['expected_assets'][im] for im in sc['test']]
        for label,name in ((0,'test_normal_count'),(1,'test_anomaly_count')):
            n=sum(a['label']==label for a in testassets)
            require(n>0 and (name not in sc or n==sc[name]),'Test label/count mismatch')
    require(set(taus)==classes,'Threshold class coverage mismatch')
    lookup={key(r):r for r in rows}
    require(len(lookup)==len(rows) and set(lookup)==set(expected),'Score coverage/duplicate mismatch')
    require(set(gridindex)==set(expected),'Grid coverage mismatch')
    require(len({str(Path(e['path'])) for e in gridindex.values()})==len(gridindex),'Duplicate grid path')
    for k,r in lookup.items():
        sc,role,asset=expected[k]
        require(r['class_name']==sc['class_name'] and r['role']==role,'Score class/role mismatch')
        require(set(r['scores'])==set(ARMS),'12arm score coverage mismatch')
        require(all(np.isfinite(v) for v in r['scores'].values()),'Nonfinite score')
        if 'label' in r:require(r['label']==asset['label'],'Score label mismatch')
    for sc in scope:
        ck=class_key(sc);require(set(taus[ck])==set(ARMS),'12arm threshold coverage mismatch')
        for arm in ARMS:
            tau=taus[ck][arm]
            require(np.isfinite(tau),'Nonfinite threshold')
            values=[lookup[sc['dataset'],im]['scores'][arm] for im in sc['calibration']]
            require(float(np.quantile(values,.95,method='linear'))==tau,'Frozen20cal q95 mismatch '+ck+'/'+arm)
    return expected,lookup


def aupro30(values,labels,region_weights,check=lambda:None):
    """Exact weighted ROC PRO: each4-connected component equal total weight.

    region_weights positive pixels are1/(global_region_count*component_area),
    negatives are1/Nnegative. All normal pixels are negatives. Tie thresholds
    follow sklearn; integrate the full ROC polyline through FPR=.30, normalized.
    """
    v=np.asarray(values);y=np.asarray(labels);w=np.asarray(region_weights)
    require(v.ndim==y.ndim==w.ndim==1 and len(v)==len(y)==len(w),'PRO vector mismatch')
    require(y.dtype==bool and np.isfinite(v).all() and np.isfinite(w).all() and (w>0).all(),'Invalid PRO values/weights')
    require(y.any() and (~y).any(),'PRO requires both labels')
    check();fpr,pro,_=roc_curve(y,v,sample_weight=w,drop_intermediate=False);check()
    stop=np.searchsorted(fpr,.30,side='right')
    x=fpr[:stop];z=pro[:stop]
    if x[-1]<.30:
        require(stop<len(fpr),'ROC does not reach cap')
        t=(.30-x[-1])/(fpr[stop]-x[-1])
        x=np.r_[x,.30];z=np.r_[z,z[-1]+t*(pro[stop]-z[-1])]
    return float(np.trapz(z,x)/.30)


def image_metrics(rows):
    y=np.array([r['label'] for r in rows]);p=np.array([r['pred'] for r in rows],bool)
    score=np.array([r['score'] for r in rows]);normal=int((y==0).sum());anomaly=int((y==1).sum())
    require(normal>0 and anomaly>0,'Image metrics need both classes')
    fp=int(((y==0)&p).sum());fn=int(((y==1)&~p).sum())
    return dict(normal=normal,anomaly=anomaly,fp=fp,fn=fn,fpr=fp/normal,recall=1-fn/anomaly,
        image_auroc=float(roc_auc_score(y,score)),image_ap=float(average_precision_score(y,score)),
        gt_supported_detections=sum(r['label']==1 and r['pred'] and r['gt_supported'] for r in rows))


def aggregate(summary,dataset=None):
    use=[r for r in summary if dataset is None or r['dataset']==dataset]
    output=[]
    for arm in ARMS:
        group=[r for r in use if r['arm']==arm]
        output.append(dict(dataset=dataset or 'all',arm=arm,class_count=len(group),
            **{k:int(sum(r[k] for r in group)) for k in ('normal','anomaly','fp','fn','gt_supported_detections')},
            **{k:float(np.mean([r[k] for r in group])) for k in ('image_auroc','image_ap','pixel_auroc','pixel_ap','aupro30','fpr','recall')}))
    return output


def paired_bootstrap(rows,check=lambda:None,repeats=2000,seed=20261109):
    require(repeats==2000 and seed==20261109,'Frozen bootstrap settings changed')
    comparators=[a for a in ARMS if a!='full'];rng=np.random.default_rng(seed)
    index={(r['dataset'],r['class_name'],r['image'],r['arm']):r for r in rows}
    classes=sorted({(r['dataset'],r['class_name']) for r in rows});stats={}
    for ds,cl in classes:
        stats[ds,cl]={a:{} for a in comparators}
        for label in (0,1):
            group=sorted([r for r in rows if r['dataset']==ds and r['class_name']==cl and r['arm']=='full' and r['label']==label],key=lambda r:r['image'])
            n=len(group);require(n>0,'Empty bootstrap stratum');draw=rng.integers(n,size=(repeats,n))
            for arm in comparators:
                delta=np.array([int(r['pred']!=label)-int(index[ds,cl,r['image'],arm]['pred']!=label) for r in group])
                count=delta[draw].sum(1)
                stats[ds,cl][arm]['fp' if label==0 else 'fn']=count
                stats[ds,cl][arm]['fpr' if label==0 else 'recall']=count/n if label==0 else -count/n
        check()
    result=[]
    for dataset in ['all']+sorted({c[0] for c in classes}):
        subset=[c for c in classes if dataset=='all' or c[0]==dataset]
        for arm in comparators:
            intervals={}
            for metric in ('fp','fn','fpr','recall'):
                stack=np.stack([stats[c][arm][metric] for c in subset])
                values=stack.sum(0) if metric in ('fp','fn') else stack.mean(0)
                intervals[metric]=dict(lower=float(np.quantile(values,.025)),upper=float(np.quantile(values,.975)),mean=float(values.mean()))
            result.append(dict(dataset=dataset,comparator=arm,candidate_minus_comparator=intervals))
    return dict(seed=seed,repeats=repeats,unit='original image, class/label stratified paired arms',
        conditional_on='fixed K4 and fixed20cal; no reference/calibration uncertainty',
        metrics_bootstrapped=['FP','FN','macroFPR','macroRecall'],pixel_bootstrap='NOT_ESTIMATED',
        image_auc_ap_intervals='NOT_ESTIMATED',intervals=result)


def decision_gates(global_macro,paired):
    m={r['arm']:r for r in global_macro};full=m['full']
    original=paired[BASE[0]]
    practical=dict(fp_at_most46=full['fp']<=46,fn_at_most18=full['fn']<=18,
        per_class_fn_not_more_than_official=original['per_class_FN_protection'],
        macro_pixel_ap_at_least_03949131=full['pixel_ap']>=.3949131,
        per_class_gt_rescues_cover_all_losses=original['GT_protection'])
    mechanisms={}
    for arm in (*MECHANISM,'no_pair'):
        c=m[arm]
        terms=dict(fn_not_more=full['fn']<=c['fn'],fp_at_least1less=full['fp']<=c['fp']-1,
                   gt_supported_detections_not_less=full['gt_supported_detections']>=c['gt_supported_detections'])
        mechanisms[arm]=dict(terms=terms,passed=all(terms.values()))
    return dict(practical_terms=practical,practical_pass=all(practical.values()),
        reference_mechanism_pass=all(mechanisms[a]['passed'] for a in MECHANISM),
        pair_regularizer_pass=mechanisms['no_pair']['passed'],mechanism_comparisons=mechanisms,
        main_arm='full',posthoc_ablation_promotion=False,stageB_authorized=False,
        scope='Historically exposed development cohort; not robustness or independent confirmation')


def _evaluate_engine(run,validated,load_gt,load_pixel_map,budget):
    """Internal engine. Tests may supply synthetic sealed fixtures; not a CLI."""
    run=Path(run);scope,rows,gridindex,taus=validated
    expected,index=validate_tables(scope,rows,gridindex,taus)
    # Hash and every native score before any call to the GT loader. Hi/Lo use
    # existing original-pixel readout, never fabricated downsampled native maps.
    official_grid_score_max_error=0.
    for k,r in index.items():
        budget.check();grids,keep=_native(run,gridindex[k])
        for arm in NATIVE:
            error=abs(top1(grids[arm])-r['scores'][arm])
            if arm==BASE[0]:official_grid_score_max_error=max(official_grid_score_max_error,error)
            require(error<=(2e-5 if arm==BASE[0] else 1e-10),'Native score/grid mismatch '+arm)
        if r['role']=='test':
            hw=tuple(expected[k][2]['size_wh'][::-1])
            for arm in CACHED_PIXEL:
                pm=np.asarray(load_pixel_map(r,arm))
                require(pm.shape==hw and np.isfinite(pm).all(),'Cached pixel map shape/nonfinite')
                if arm in PIXEL_READOUT:require(abs(top1(pm)-r['scores'][arm])<=1e-10,'Baseline pixel readout mismatch')
    summary=[];image_rows=[];pixelchecks=[]
    with tempfile.TemporaryDirectory(prefix='_evaluation_work_',dir=run) as tmp:
        for sc in scope:
            ck=class_key(sc);classrows=[index[sc['dataset'],im] for im in sc['test']]
            sizes=[int(np.prod(sc['expected_assets'][r['image']]['size_wh'])) for r in classrows]
            offsets=np.r_[0,np.cumsum(sizes)];n=int(offsets[-1])
            labels=np.memmap(Path(tmp)/'labels.bin',mode='w+',dtype=bool,shape=(n,))
            weights=np.memmap(Path(tmp)/'weights.bin',mode='w+',dtype=np.float64,shape=(n,))
            values=np.memmap(Path(tmp)/'values.bin',mode='w+',dtype=np.float64,shape=(n,))
            ngroups=0
            for j,r in enumerate(classrows):
                budget.check();asset=sc['expected_assets'][r['image']];hw=tuple(asset['size_wh'][::-1])
                if asset['label']==0:gt=np.zeros(hw,bool)
                else:
                    gt=np.asarray(load_gt(sc['dataset'],asset));require(gt.shape==hw and np.isfinite(gt).all(),'GT geometry/nonfinite')
                    require(np.isin(gt,[0,1,255]).all(),'GT mask not binary');gt=gt>0
                    require(gt.any(),'Empty anomaly GT')
                sl=slice(offsets[j],offsets[j+1]);labels[sl]=gt.ravel();weights[sl]=0
                components,count=connected_components(gt,structure=np.array([[0,1,0],[1,1,1],[0,1,0]],np.int8))
                ngroups+=int(count)
                if count:
                    area=np.bincount(components.ravel());area[0]=1
                    w=np.zeros(hw,np.float64);w[gt]=1/area[components[gt]];weights[sl]=w.ravel()
            positive=int(labels.sum());negative=n-positive
            require(ngroups>0 and negative>0,'Pixel metrics require regions and negatives')
            # Chunked normalization avoids a full pixel boolean-index copy.
            for st in range(0,n,2_000_000):
                en=min(n,st+2_000_000);yy=labels[st:en];ww=weights[st:en]
                ww[yy]/=ngroups;ww[~yy]=1/negative
            for arm in ARMS:
                local=[]
                for j,r in enumerate(classrows):
                    budget.check();asset=sc['expected_assets'][r['image']];hw=tuple(asset['size_wh'][::-1]);sl=slice(offsets[j],offsets[j+1]);gt=np.asarray(labels[sl]).reshape(hw)
                    grids,keep=_native(run,gridindex[key(r)])
                    if arm in CACHED_PIXEL:
                        pm=np.asarray(load_pixel_map(r,arm),np.float64)
                    else:pm=gaussian_filter(cv2.resize(grids[arm],(hw[1],hw[0]),interpolation=cv2.INTER_LINEAR),4)
                    require(pm.shape==hw and np.isfinite(pm).all(),'Pixel map changed or invalid')
                    values[sl]=pm.ravel()
                    support=scoring_support(pm,np.ones(hw,bool),gt) if arm in PIXEL_READOUT else scoring_support(grids[arm],keep,gt)
                    score=float(r['scores'][arm]);tau=float(taus[ck][arm]);pred=bool(score>tau)
                    row=dict(dataset=r['dataset'],class_name=r['class_name'],image=r['image'],arm=arm,label=int(asset['label']),
                        score=score,tau=tau,margin=score-tau,pred=int(pred),gt_supported=support['supported'],
                        supported_scoring_cells=support['supported_scoring_cells'],
                        support_readout='original_pixel_map_top1pct' if arm in PIXEL_READOUT else 'native_grid_top1pct',
                        support_claim='coarse_overlap_not_causal; outsideGT_not_automatically_background',
                        GT_peak=float(pm[gt].max()) if gt.any() else None,
                        map_peak_in_GT=bool(gt.ravel()[int(np.argmax(pm))]))
                    local.append(row);image_rows.append(row)
                budget.check();px=exact_pixel_metrics(values,labels,check=budget.check)
                pro=aupro30(values,labels,weights,budget.check)
                summary.append(dict(dataset=sc['dataset'],class_name=sc['class_name'],arm=arm,
                                    **image_metrics(local),**px,aupro30=pro,connected_regions_4conn=ngroups))
            pixelchecks.append(dict(dataset=sc['dataset'],class_name=sc['class_name'],positive_pixels=positive,negative_pixels=negative,regions=ngroups,
                                    all_normal_zero_masks_included=True))
            del values,labels,weights
            for name in ('values.bin','labels.bin','weights.bin'):(Path(tmp)/name).unlink()
    byarm={a:[r for r in image_rows if r['arm']==a] for a in ARMS}
    paired={a:paired_decisions(byarm[a],byarm['full']) for a in ARMS if a!='full'}
    lookup={(r['dataset'],r['image'],r['arm']):r for r in image_rows}
    for comp,record in paired.items():
        for row in record['changed']:
            previous=lookup[row['dataset'],row['image'],comp];current=lookup[row['dataset'],row['image'],'full']
            row['comparator']=comp
            for prefix,rr in (('comparator',previous),('full',current)):
                for field in ('score','tau','margin','gt_supported','map_peak_in_GT'):row[prefix+'_'+field]=rr[field]
            row['semantic_background']='NOT_INFERRED_FROM_GT'
    calibration_summary=[]
    for sc in scope:
        ck=class_key(sc)
        for arm in ARMS:
            ordered=sorted([dict(image=im,score=float(index[sc['dataset'],im]['scores'][arm])) for im in sc['calibration']],key=lambda r:(r['score'],r['image']))
            calibration_summary.append(dict(dataset=sc['dataset'],class_name=sc['class_name'],arm=arm,
                count=20,tau=taus[ck][arm],ascending=ordered,largest_two=ordered[-2:],
                quantile='linear q95: .95*19=18.05, last two weights .95/.05',test_used_for_calibration=False))
    global_macro=aggregate(summary);datasets=sorted({s['dataset'] for s in scope})
    bootstrap=paired_bootstrap(image_rows,budget.check)
    # Immutable producer data checked again; external-map byte guard is supplied
    # by public producer validator, not inferred from Python callback identity.
    for entry in gridindex.values():budget.check();require(sha(run/entry['path'])==entry['sha256'],'Grid changed during evaluation')
    return dict(evaluation=dict(summary=summary,global_macro=global_macro,
                dataset_macro=[r for ds in datasets for r in aggregate(summary,ds)],gates=decision_gates(global_macro,paired),
                pixel_checks=pixelchecks,main_arm='full',protocol_arm_aliases=PROTOCOL_ALIASES,
                official_native_grid_vs_reused_score_max_abs=official_grid_score_max_error,
                official_near_threshold_rows=[dict(dataset=r['dataset'],image=r['image'],margin=r['margin']) for r in image_rows if r['arm']==BASE[0] and abs(r['margin'])<=2e-5],
                normal_GT_policy='all normal original-size masks are zero; GT loader never called for normal',
                aupro_definition='4connected per-image components; equal component mass; all negatives equal; exact weightedROC, linearFPR0.30cut /0.30',
                timing_claim='Evaluation only; not single-arm inference latency',background_semantics='requires separate post-seal visual review'),
                image_evaluation=image_rows,paired_changes=paired,image_bootstrap=bootstrap,calibration_summary=calibration_summary,
                rescues_attribution={a:dict(GT_supported_rescues=[r for r in p['changed'] if r['change']=='rescued' and r['full_gt_supported']],
                    noGT_scoring_support_rescues=[r for r in p['changed'] if r['change']=='rescued' and not r['full_gt_supported']],
                    all_new_FN=[r for r in p['changed'] if r['change']=='lost']) for a,p in paired.items()})


def evaluate_sealed(run,load_gt,load_pixel_map,budget):
    """Production entry. Currently always denied by implementation contract."""
    from . import runtime
    from .runtime import permission,configure_cpu,write_new
    permission('evaluation');limiter=configure_cpu()
    contract_sha=sha(runtime.CONTRACT)
    from .experiment import validate_prediction_seal
    validated=validate_prediction_seal(run)
    producer_seal_sha=sha(Path(run)/'score_seal.json')
    result=_evaluate_engine(run,validated,load_gt,load_pixel_map,budget)
    validate_prediction_seal(run)
    require(sha(Path(run)/'score_seal.json')==producer_seal_sha,'Score seal changed during evaluation')
    permission('evaluation')
    require(sha(runtime.CONTRACT)==contract_sha,'Execution contract changed during evaluation')
    files={}
    for name,value in result.items():
        budget.check();filename=name+'.json';write_new(Path(run)/filename,value);files[filename]=sha(Path(run)/filename)
    budget.check()
    write_new(Path(run)/'evaluation_seal.json',dict(status='SEALED_EVALUATION_COMPLETE',files=files,
        score_seal_sha256=producer_seal_sha,execution_contract_sha256=contract_sha,main_arm='full',stageB_authorized=False))
    return result
