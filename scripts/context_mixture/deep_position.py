"""Frozen stage-A CPU cache control: normalized final-DINO full vs same-cell NN.

No model loader, image encoder, weight reader or GPU path. Inventory is metadata
only; qualification precedes new test scoring; GT is decoded only after seal.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '6'
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import tempfile
import time
import traceback
import cv2
import faiss
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scripts.context_mixture import evaluate as ev
from scripts.crop_fusion import core as cc

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT/'research/outputs/deep_position_control_v1'
OLD = Path('/data/disk1/home/kgliang033/runs/crop_fusion_pilot_v1_20261104/attempt03')
CONTEXT = Path('/data/disk1/home/kgliang033/runs/context_mixture_stageA_v1_20261107/attempt01')
CONTEXT_CONTRACT = '0c8422def0cac6e0f80a462f1f806942b2e1e1ab20663481be696244fb0a9012'
CONTEXT_SCORE = '2a6f9bb68f3a2fc47781dea29406496e7ef5d6a3867ccdb50391ccf4e475fe1e'
CONTEXT_EVAL = '31cf14a07782df11038d1304d55c6db9fe566f73b63e046aa5c382a684ddf9ca'
ARMS = ('Cross_native','Same_native','Cross_rendered','Same_rendered')
PACKAGES = ('torch','torchvision','numpy','Pillow','scipy','scikit-learn','faiss-cpu','opencv-python')

def environment():
    result={}
    for name in PACKAGES:
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]='NOT_INSTALLED_AS_THIS_DISTRIBUTION'
    return result


def feature_key(ds,image,angle=0):
    return hashlib.sha256(f'{ds}|{image}|{angle}|whole'.encode()).hexdigest()[:24]


def parent():
    assert ev.sha(CONTEXT/'contract.json') == CONTEXT_CONTRACT
    c=ev.read(CONTEXT/'contract.json')
    assert ev.scope_identity_sha(c['scope']) == ev.SCOPE_IDENTITY_SHA256
    assert {(s['dataset'],s['class_name']) for s in c['scope']} == set(ev.COHORTS)
    assert sum(len(s['test']) for s in c['scope']) == 379
    assert sum(len(s['calibration']) for s in c['scope']) == 80
    return c


def refs_and_queries(scope):
    for s in scope:
        for image in sorted(s['reference']):
            for angle in range(0,360,45):yield s,image,angle,'reference'
        for role in ('calibration','test'):
            for image in s[role]:yield s,image,0,role


def verify_old():
    for seal,h in [('score_seal.json',CONTEXT_SCORE),('evaluation_seal.json',CONTEXT_EVAL)]:
        assert ev.sha(CONTEXT/seal)==h
        for n,digest in ev.read(CONTEXT/seal)['files'].items():assert ev.sha(CONTEXT/n)==digest,n
    receipts=ev.read(CONTEXT/'baseline_cache_qualification.json')['receipts']
    for name,h in receipts.items():assert ev.sha(OLD/name)==h,name
    for name,h in ev.read(OLD/'score_seal.json')['files'].items():assert ev.sha(OLD/name)==h,name


def writable_destination(destination):
    destination=Path(destination).resolve()
    for protected in (OLD.resolve(),CONTEXT.resolve(),ROOT/'report',ROOT/'research/outputs/writing_20261020'):
        assert destination!=protected and protected not in destination.parents, 'Protected output path'
    return destination


def inventory(destination):
    destination=writable_destination(destination)
    assert not destination.exists()
    scope=parent()['scope'];verify_old();entries=[];grids={}
    assert environment()==ev.read(OLD/'source_receipt.json')['environment']
    assert cv2.__version__==ev.read(OLD/'source_receipt.json')['cv2']
    for sc,image,angle,role in refs_and_queries(scope):
        ds,cl=sc['dataset'],sc['class_name'];key=feature_key(ds,image,angle)
        path=OLD/'features'/f'{key}.npz'
        with np.load(path,allow_pickle=False) as z:
            f,g=z['features'],tuple(map(int,z['grid']))
            assert f.dtype==np.float32 and f.shape==(int(np.prod(g)),384) and np.isfinite(f).all()
            assert (np.linalg.norm(f,axis=1)>0).all()
            ck=ds+'/'+cl
            if ck not in grids:grids[ck]=g
            assert grids[ck]==g
            entries.append(dict(dataset=ds,class_name=cl,image=image,angle=angle,role=role,
                                key=key,path=str(path),sha256=ev.sha(path),grid=list(g),input_sha256=str(z['input_sha256'])))
    assert len(entries)==587 and len({e['key'] for e in entries})==587
    ev.save(destination,dict(status='CACHE_CATALOGUE_NO_SCORES',entries=entries,grids=grids,
        source_sha256=ev.sha(__file__),feature_count=587,encoder_forwards=0,weight_reads=0,
        provenance='Current cache bytes pinned; prior ContextMixture producer fresh-checked all whole features against this cache. No claim these feature files had an original extraction-time seal.',
        environment=environment(),old_source_sha256=ev.sha(OLD/'source_receipt.json'),old_score_seal_sha256=ev.sha(OLD/'score_seal.json')))
    print('INVENTORY_PASS',len(entries),flush=True)


def normalize(f):
    assert f.ndim==2 and f.shape[1]==384 and np.isfinite(f).all()
    f=np.array(f,dtype=np.float32,copy=True,order='C')
    assert (np.linalg.norm(f,axis=1)>0).all()
    faiss.normalize_L2(f)
    return f


def same_cell(query,references,keep):
    """Return all32 same-index distances, min grid and canonical source/angle id."""
    assert references.ndim==3 and references.shape[0]==32
    assert references.shape[1:]==query.shape and query.shape[0]==keep.size
    q=query.astype(np.float64)
    all_d=np.stack([.5*np.square(q-r.astype(np.float64)).sum(axis=1) for r in references])
    assert np.isfinite(all_d).all() and (all_d>=0).all()
    ids=np.argmin(all_d,axis=0).astype(np.int16)
    selected=np.take_along_axis(all_d,ids[None].astype(np.int64),axis=0)[0]
    grid=np.where(keep.ravel(),selected,0.).reshape(keep.shape)
    return all_d,grid,ids.reshape(keep.shape)


def render(grid,hw):
    return gaussian_filter(cv2.resize(grid,(int(hw[1]),int(hw[0])),interpolation=cv2.INTER_LINEAR),4)


class Budget:
    def __init__(self,out,start=None):
        self.out=Path(out);self.start=time.time() if start is None else start;self.last_disk=0.
    def check(self):
        assert time.time()-self.start < 7200, '7200s workflow cap'
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        assert rss*(1 if os.uname().sysname=='Darwin' else 1024)<32*2**30, '32GiB RAM cap'
        if time.time()-self.last_disk>10:
            assert sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file() and not p.is_symlink())<20*2**30
            self.last_disk=time.time()


def contract():
    p=ev.read(RESULT/'protocol.json')
    assert p['status']=='FROZEN_AUTHORIZED_STAGE_A_ONLY'
    assert p['context_contract_sha256']==CONTEXT_CONTRACT
    assert ev.sha(RESULT/'cache_inventory.json')==p['cache_inventory_sha256']
    for name,h in p['source_sha256'].items():assert ev.sha(ROOT/name)==h,name
    for name,h in p['historical_inputs'].items():assert ev.sha(ROOT/name)==h,name
    return p


def load_features(entry):
    path=Path(entry['path']);assert ev.sha(path)==entry['sha256']
    with np.load(path,allow_pickle=False) as z:
        assert list(z['grid'])==entry['grid'] and str(z['input_sha256'])==entry['input_sha256']
        return z['features'].copy(),tuple(map(int,z['grid']))


def run(out):
    out=writable_destination(out)
    assert not out.exists();out.mkdir(parents=True);b=Budget(out)
    torch.set_num_threads(6);faiss.omp_set_num_threads(6);cv2.setNumThreads(1)
    phase='identity';finished=False
    try:
        p=contract();scopes=parent()['scope'];verify_old()
        inv=ev.read(RESULT/'cache_inventory.json');assert environment()==inv['environment']
        lookup={e['key']:e for e in inv['entries']}
        assert len(lookup)==587
        for e in inv['entries']:assert ev.sha(e['path'])==e['sha256'];b.check()
        old_scores={(r['dataset'],r['image']):r for r in ev.read(OLD/'scores.json')}
        old_thresholds=ev.read(OLD/'thresholds.json')
        old_context_maps={ev.record_key(r):r for r in ev.read(CONTEXT/'maps.json')}
        rows=[];thresholds={};maps=[];qualification=[];probes=[]
        ev.save(out/'protocol.json',p);ev.save(out/'scope.json',scopes)
        ev.save(out/'cache_inventory.json',inv)
        (out/'grids').mkdir();(out/'class_thresholds').mkdir()
        all_classes=[]
        for sc in scopes:
            ds,cl=sc['dataset'],sc['class_name'];ck=ds+'/'+cl;refs=[];grid_shape=None
            for image in sorted(sc['reference']):
                for angle in range(0,360,45):
                    f,g=load_features(lookup[feature_key(ds,image,angle)])
                    if grid_shape is None:grid_shape=g
                    assert g==grid_shape
                    refs.append(normalize(f));b.check()
            refs=np.stack(refs)
            assert refs.shape==(32,int(np.prod(grid_shape)),384)
            index=faiss.IndexFlatL2(384);index.add(refs.reshape(-1,384))
            all_classes.append((sc,refs,index,grid_shape))
        # All four normal-only qualifications finish before any new test score.
        phase='normal_qualification'
        for sc,refs,index,g in all_classes:
            ds,cl=sc['dataset'],sc['class_name']
            for image in sc['calibration'][:2]:
                f,qg=load_features(lookup[feature_key(ds,image)]);assert qg==g
                keep=cc.keep_mask(f,g,sc['official_query_masking']);q=normalize(f)
                full=np.zeros(g,np.float64);D,_=index.search(q[keep.ravel()],1)
                full[keep]=D[:,0]/2
                image_score=cc.top1(full);asset=sc['expected_assets'][image]
                rscore=cc.top1(render(full,asset['size_wh'][::-1]))
                old=old_scores[ds,image]['scores']
                err=dict(native=abs(image_score-old['AD_official']),rendered=abs(rscore-old['W_map_top1']))
                assert max(err.values())<=2e-5,(ds,cl,image,err)
                # Independent float64 oracle on eight deterministic retained cells.
                ids=np.flatnonzero(keep.ravel());chosen=ids[np.linspace(0,len(ids)-1,min(8,len(ids)),dtype=int)]
                errors=[];bank=refs.reshape(-1,384).astype(np.float64)
                for j in chosen:
                    exact=float(np.square(bank-q[j].astype(np.float64)).sum(1).min()/2)
                    errors.append(abs(exact-float(full.ravel()[j])))
                assert max(errors,default=0)<=2e-5
                qualification.append(dict(dataset=ds,class_name=cl,image=image,score_errors=err,
                    faiss_float64_distance_max=max(errors,default=0.),normal_only=True))
                b.check()
        ev.save(out/'qualification.json',dict(status='PASS',pairs=len(qualification),rows=qualification,
                   source='Pinned cached final DINO features; full CPU NN vs sealed official/native and W/rendered scores, no encoder'))
        phase='calibration_and_test'
        for sc,refs,index,g in all_classes:
            ds,cl=sc['dataset'],sc['class_name'];ck=ds+'/'+cl;classrows=[];threshold_path=None
            for i,image in enumerate(sc['calibration']+sc['test']):
                b.check();role='calibration' if i<20 else 'test'
                if role=='test':assert ev.sha(threshold_path)==threshold_hash
                f,qg=load_features(lookup[feature_key(ds,image)]);assert qg==g
                keep=cc.keep_mask(f,g,sc['official_query_masking']);q=normalize(f)
                if role=='test':
                    cm=old_context_maps[ds,cl,image]
                    assert ev.sha(CONTEXT/cm['path'])==cm['sha256']
                    with np.load(CONTEXT/cm['path']) as z:assert np.array_equal(keep,z['keep_grid'])
                all_d,same,nearest=same_cell(q,refs,keep)
                ids=np.flatnonzero(keep.ravel());selected=ids[np.linspace(0,len(ids)-1,min(16,len(ids)),dtype=int)]
                full_d,full_id=index.search(q[selected],1)
                assert (same.ravel()[selected]>=full_d[:,0]/2-2e-5).all()
                probes.append(dict(dataset=ds,class_name=cl,image=image,cells=selected.tolist(),
                                   full_distance=(full_d[:,0]/2).tolist(),full_index=full_id[:,0].tolist(),
                                   same_distance=same.ravel()[selected].tolist()))
                old=old_scores[ds,image];assert old['role']==role
                amap=render(same,sc['expected_assets'][image]['size_wh'][::-1])
                scores=dict(Cross_native=old['scores']['AD_official'],Cross_rendered=old['scores']['W_map_top1'],
                            Same_native=cc.top1(same),Same_rendered=cc.top1(amap))
                row=dict(dataset=ds,class_name=cl,image=image,role=role,scores=scores)
                rows.append(row);classrows.append(row)
                dest=out/'grids'/f'{feature_key(ds,image)}.npz'
                np.savez_compressed(dest,all_mode_same_distances=all_d,grid=same,keep=keep,nearest_mode=nearest)
                maps.append(dict(dataset=ds,class_name=cl,image=image,role=role,path=str(dest.relative_to(out)),sha256=ev.sha(dest)))
                if i==19:
                    thresholds[ck]={a:float(np.quantile([r['scores'][a] for r in classrows],.95,method='linear')) for a in ARMS}
                    assert thresholds[ck]['Cross_native']==old_thresholds[ck]['AD_official']
                    assert thresholds[ck]['Cross_rendered']==old_thresholds[ck]['W_map_top1']
                    threshold_path=out/'class_thresholds'/f'{ds}_{cl}.json';ev.save(threshold_path,thresholds[ck]);threshold_hash=ev.sha(threshold_path)
                if i%30==0:print('SAME_POSITION',ds,cl,i+1,'/',len(sc['calibration'])+len(sc['test']),flush=True)
            b.check()
        assert len(rows)==len(maps)==459
        for name,value in [('scores.json',rows),('thresholds.json',thresholds),('maps.json',maps),('probes.json',probes)]:ev.save(out/name,value)
        verify_old()
        for e in inv['entries']:assert ev.sha(e['path'])==e['sha256'];b.check()
        files=['protocol.json','scope.json','cache_inventory.json','qualification.json','scores.json','thresholds.json','maps.json','probes.json']
        files+=sorted(str(x.relative_to(out)) for x in (out/'class_thresholds').glob('*.json'))
        ev.save(out/'score_seal.json',dict(status='SEALED_BEFORE_NEW_GT_EVALUATION',files={n:ev.sha(out/n) for n in files},
           start_unix=b.start,deadline_unix=b.start+7200,encoder_forwards=0,training=0,GPU_calls=0,stage_b_run=False))
        phase='sealed';finished=True
    finally:
        ev.save(out/'run_receipt.json',dict(status='SCORES_SEALED' if finished else 'STOPPED',phase=phase,
            error=None if finished else traceback.format_exc(),elapsed_seconds=time.time()-b.start,model_forwards=0,GPU_calls=0,
            host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def image_summary(rows):
    return ev.image_metrics(rows)


def bootstrap(rows):
    """Paired source-image bootstrap, fixed reference and calibration identities."""
    rng=np.random.default_rng(20261108);draws={};lookup={(*ev.record_key(r),r['arm']):r for r in rows}
    classes=sorted({(r['dataset'],r['class_name']) for r in rows})
    groups={}
    for ds,cl in classes:
        for label in (0,1):
            keys=sorted({ev.record_key(r) for r in rows if r['dataset']==ds and r['class_name']==cl and r['label']==label})
            groups[ds,cl,label]=keys
            draws[ds,cl,label]=rng.integers(0,len(keys),size=(2000,len(keys)))
    results=[]
    for suffix in ('native','rendered'):
        fp=[];fn=[];fpr=[];recall=[]
        for ds,cl in classes:
            for label in (0,1):
                keys=groups[ds,cl,label]
                diff=np.array([lookup[(*k,'Same_'+suffix)]['pred']-lookup[(*k,'Cross_'+suffix)]['pred'] for k in keys])
                sampled=diff[draws[ds,cl,label]]
                if label==0:fp.append(sampled.sum(1));fpr.append(sampled.mean(1))
                else:fn.append(-sampled.sum(1));recall.append(sampled.mean(1))
        metrics={'fp':np.stack(fp).sum(0),'fn':np.stack(fn).sum(0),'fpr':np.stack(fpr).mean(0),'recall':np.stack(recall).mean(0)}
        results.append(dict(readout=suffix,same_minus_cross={k:dict(lower=float(np.quantile(v,.025)),upper=float(np.quantile(v,.975))) for k,v in metrics.items()}))
    return dict(seed=20261108,repeats=2000,unit='Paired source images stratified by class and label',conditional_on='Fixed K4 and20cal; excludes reference/calibration uncertainty; no pixel significance',intervals=results)


def validate_records(scopes,rows,maps,thresholds):
    """GT-free integrity gate; never let dict conversion hide repeated records."""
    expected={}
    for sc in scopes:
        for role in ('calibration','test'):
            for image in sc[role]:
                key=sc['dataset'],sc['class_name'],image
                assert key not in expected
                expected[key]=role
    for records in (rows,maps):
        keys=[ev.record_key(r) for r in records]
        assert len(keys)==len(expected) and len(set(keys))==len(expected)
        assert set(keys)==set(expected)
        for r in records:assert r['role']==expected[ev.record_key(r)]
    for r in rows:
        assert set(r['scores'])==set(ARMS)
        assert all(isinstance(v,(int,float)) and not isinstance(v,bool) and np.isfinite(v) for v in r['scores'].values())
    assert set(thresholds)=={s['dataset']+'/'+s['class_name'] for s in scopes}
    for sc in scopes:
        ck=sc['dataset']+'/'+sc['class_name'];assert set(thresholds[ck])==set(ARMS)
        cal=[r for r in rows if r['dataset']==sc['dataset'] and r['class_name']==sc['class_name'] and r['role']=='calibration']
        assert len(cal)==20
        for arm in ARMS:
            tau=thresholds[ck][arm]
            assert isinstance(tau,(int,float)) and not isinstance(tau,bool) and np.isfinite(tau)
            assert float(np.quantile([r['scores'][arm] for r in cal],.95,method='linear'))==tau


def evaluate(out):
    assert not (out/'evaluation_seal.json').exists()
    seal=ev.read(out/'score_seal.json');assert seal['status']=='SEALED_BEFORE_NEW_GT_EVALUATION'
    b=Budget(out,seal['start_unix']);b.check()
    for n,h in seal['files'].items():assert ev.sha(out/n)==h,n
    p=contract();assert ev.read(out/'protocol.json')==p
    verify_old()
    scopes=ev.read(out/'scope.json');assert ev.scope_identity_sha(scopes)==ev.SCOPE_IDENTITY_SHA256
    score_rows=ev.read(out/'scores.json');map_rows=ev.read(out/'maps.json');taus=ev.read(out/'thresholds.json')
    validate_records(scopes,score_rows,map_rows,taus)
    scores={ev.record_key(r):r for r in score_rows}
    maps={ev.record_key(r):r for r in map_rows}
    for r in map_rows:
        assert r['path']==f"grids/{feature_key(r['dataset'],r['image'])}.npz"
        assert ev.sha(out/r['path'])==r['sha256']
        b.check()
    old_eval=ev.read(CONTEXT/'evaluation.json');old_image=ev.read(CONTEXT/'image_evaluation.json')
    old_lookup={(*ev.record_key(r),r['arm']):r for r in old_image}
    rows=[];summaries=[];changes=[]
    work=Path(tempfile.mkdtemp(prefix='.exact-',dir=out))
    try:
        for sc in scopes:
            ds,cl=sc['dataset'],sc['class_name'];ck=ds+'/'+cl
            size=sum(int(np.prod(sc['expected_assets'][im]['size_wh'])) for im in sc['test'])
            values=np.memmap(work/'values.f64',mode='w+',dtype=np.float64,shape=(size,))
            labels=np.memmap(work/'labels.bool',mode='w+',dtype=np.bool_,shape=(size,));offset=0;classrows=[]
            for image in sc['test']:
                b.check();key=ds,cl,image;entry=maps[key];assert ev.sha(out/entry['path'])==entry['sha256']
                asset=sc['expected_assets'][image];gt=ev.load_gt(ds,asset)
                with np.load(out/entry['path']) as z:amap=render(z['grid'],asset['size_wh'][::-1])
                assert abs(cc.top1(amap)-scores[key]['scores']['Same_rendered'])<=1e-12
                diag=ev.map_diagnostics(amap,gt)
                n=gt.size;values[offset:offset+n]=amap.ravel();labels[offset:offset+n]=gt.ravel();offset+=n
                for arm in ARMS:
                    value=scores[key]['scores'][arm];tau=taus[ck][arm]
                    r=dict(dataset=ds,class_name=cl,image=image,arm=arm,label=asset['label'],score=value,threshold=tau,margin=value-tau,pred=int(value>tau),
                        map_diagnostics=diag if arm.startswith('Same') else old_lookup[(*key,'AD_official')]['map_diagnostics'])
                    rows.append(r);classrows.append(r)
                for suffix in ('native','rendered'):
                    same=next(r for r in classrows[-4:] if r['arm']=='Same_'+suffix)
                    cross=next(r for r in classrows[-4:] if r['arm']=='Cross_'+suffix)
                    event=None
                    if not asset['label']:
                        if same['pred'] and not cross['pred']:event='new_fp'
                        elif cross['pred'] and not same['pred']:event='removed_fp'
                    elif same['pred'] and not cross['pred']:event='rescued'
                    elif cross['pred'] and not same['pred']:event='lost'
                    if event:changes.append(dict(dataset=ds,class_name=cl,image=image,readout=suffix,event=event,
                        same_score=same['score'],same_threshold=same['threshold'],cross_score=cross['score'],cross_threshold=cross['threshold'],
                        same_map_diagnostics=diag,cross_map_diagnostics=cross['map_diagnostics'],
                        noGT_top1_hotspot=not diag['top1_gt_intersection'],GT_peak_supported=diag['peak_gt_any'],
                        caveat='GT-outside is not automatically background. No KL in either arm.'))
            assert offset==size
            values.flush();labels.flush();pixel=ev.exact_pixel_metrics(values,labels,b.check)
            for arm in ARMS:
                cr=[r for r in classrows if r['arm']==arm]
                if arm.startswith('Cross'):
                    prior=next(r for r in old_eval['summary'] if r['dataset']==ds and r['class_name']==cl and r['arm']=='AD_official')
                    pm={k:prior[k] for k in ['pixel_ap','pixel_auroc','positive_pixels','negative_pixels']}
                else:pm=pixel
                summaries.append(dict(dataset=ds,class_name=cl,arm=arm,**image_summary(cr),**pm))
            del values,labels
            (work/'values.f64').unlink();(work/'labels.bool').unlink()
            print('EXACT_PIXEL',ds,cl,'complete',flush=True)
        global_macro=[]
        for arm in ARMS:
            sr=[r for r in summaries if r['arm']==arm]
            global_macro.append(dict(arm=arm,**{k:float(np.mean([r[k] for r in sr])) for k in ['pixel_ap','pixel_auroc','image_auroc','fpr','recall']},
                **{k:int(sum(r[k] for r in sr)) for k in ['fp','fn','normal','anomaly']}))
        paired=[]
        for suffix in ('native','rendered'):
            rr=[r for r in changes if r['readout']==suffix]
            paired.append(dict(readout=suffix,**{e:sum(r['event']==e for r in rr) for e in ['new_fp','removed_fp','rescued','lost']},
               rescued_GT_peak_supported=sum(r['event']=='rescued' and r['GT_peak_supported'] for r in rr),
               rescued_noGT_top1=sum(r['event']=='rescued' and r['noGT_top1_hotspot'] for r in rr)))
        ev.save(out/'evaluation.json',dict(status='COMPLETE_EXACT_ALL_NORMAL_PIXELS',summary=summaries,global_macro=global_macro,paired=paired,
            scope='Historically exposed four-class stage-A diagnostic; no method GO or unique cause allocation',stage_b_run=False,
            cross_pixel_metrics='Reused exact sealed AD/W map metrics; same physical map',same_pixel_metrics='Exact original pixels including all normal images; once per class for identical native/rendered maps'))
        ev.save(out/'image_evaluation.json',rows);ev.save(out/'paired_changes.json',changes)
        ev.save(out/'image_bootstrap.json',bootstrap(rows))
        for n,h in seal['files'].items():assert ev.sha(out/n)==h,n
        verify_old();b.check()
        files=['evaluation.json','image_evaluation.json','paired_changes.json','image_bootstrap.json']
        ev.save(out/'evaluation_seal.json',dict(status='COMPLETE',score_seal_sha256=ev.sha(out/'score_seal.json'),files={n:ev.sha(out/n) for n in files},
            elapsed_workflow_seconds=time.time()-b.start,model_forwards=0,GPU_calls=0,stage_b_run=False))
    finally:
        for x in work.iterdir():x.unlink()
        work.rmdir()


def main():
    a=argparse.ArgumentParser(description=__doc__)
    g=a.add_mutually_exclusive_group(required=True)
    g.add_argument('--inventory',type=Path);g.add_argument('--run',type=Path);g.add_argument('--evaluate',type=Path)
    args=a.parse_args()
    if args.inventory:inventory(args.inventory)
    elif args.run:run(args.run)
    else:evaluate(args.evaluate)


if __name__=='__main__':main()
