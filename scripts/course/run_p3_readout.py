"""Read-only baseline cache extraction, frozen scoring, then separate CPU evaluation."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from research.course.p3_readout import CONFIGS, ARMS, METRICS, local_readouts, fit_scale, scores, normal_threshold, weighted_metrics, paired_weights

BASE=ROOT/'research/outputs/course_p1p2'
DESIGN=ROOT/'research/outputs/p3_design_20261022'
OUT=ROOT/'research/outputs/course_p3_readout_v1'
RAW=ROOT/'runs/course_p1p2_v1/predictions'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(temp,path)
def gzwrite(path,value):
    with gzip.GzipFile(filename=str(path),mode='wb',mtime=0) as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False).encode())
def gzread(path):
    with gzip.open(path,'rt') as f:return json.load(f)
def csvwrite(path,rows):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def signature(path):
    s=path.stat();return [s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_ino]
def key(image):return hashlib.sha256(image.encode()).hexdigest()[:20]
def log(message):print(message,flush=True)
def check_frozen():
    frozen=read(OUT/'execution_protocol.json')
    for path,h in frozen['source_sha256'].items():
        assert sha(ROOT/path)==h,('Changed frozen input',path)
    return frozen


def extract():
    if (OUT/'execution_protocol.json').exists():raise RuntimeError('Existing experiment; do not overwrite extraction')
    OUT.mkdir(parents=True,exist_ok=True)
    m=read(BASE/'manifest.json');split=read(DESIGN/'normal_split_design.json')
    assert sha(BASE/'manifest.json')==split['source_manifest_sha256']
    assert sha(ROOT/'research/course/protocol.json')==m['protocol_sha256']
    for cls,spec in m['classes'].items():
        groups=split['classes'][cls];fit,cal=groups['normal_fit'],groups['normal_threshold']
        assert len(fit)==len(cal)==50 and not set(fit)&set(cal)
        assert set(fit+cal)==set(spec['calibration'])
    paths=['research/course/p3_readout.py','scripts/course/run_p3_readout.py',
           'docs/P3_IMPROVEMENT_PLAN.md','research/course/protocol.json',
           'research/outputs/course_p1p2/manifest.json',
           'research/outputs/course_p1p2/metrics_by_class.json',
           'research/outputs/course_p1p2/tables/per_image_predictions.csv.gz',
           'research/outputs/p3_design_20261022/normal_split_design.json']
    write(OUT/'execution_protocol.json',dict(version='p3-readout-v1',decision='D035',
        configs=list(CONFIGS),arms=list(ARMS),classes=list(m['classes']),alpha=.05,
        bootstrap_repetitions=2000,bootstrap_seed=20261022,
        normal_fit=50,normal_threshold=50,threshold_rank=49,
        source_sha256={p:sha(ROOT/p) for p in paths},
        scope='AC/common448 and AD/common448 K4 seeds17/29/43; CPU caches only; development evidence',
        started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        runtime=dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),cpu_threads=os.environ.get('OPENBLAS_NUM_THREADS')),
        no_new_model_forward=True, pixel_maps='Read-only; baseline map thresholds retained, no image-score gating'))
    records=[];files={};timing=[];start=time.perf_counter()
    for cid in CONFIGS:
        for cls in m['classes']:
            samples=sorted((s for s in m['samples'] if s['class_name']==cls and s['role'] in ('test','calibration')),key=lambda s:s['image'])
            for s in samples:
                path=RAW/cid/cls/(key(s['image'])+'.npz');meta_path=path.with_suffix('.json')
                before=signature(path);mbefore=signature(meta_path)
                t=time.perf_counter();metadata_bytes=meta_path.read_bytes();meta=json.loads(metadata_bytes)
                payload=path.read_bytes();digest=hashlib.sha256(payload).hexdigest()
                assert digest==meta['map_sha256'],path
                assert all(meta[k]==v for k,v in [('configuration',cid),('class_name',cls),('image',s['image']),('role',s['role'])])
                with np.load(io.BytesIO(payload),allow_pickle=False) as z:amap=z['map']
                assert amap.shape==(448,448) and np.isfinite(amap).all()
                io_seconds=time.perf_counter()-t
                t=time.perf_counter();lm,top=local_readouts(amap);readout_seconds=time.perf_counter()-t
                assert signature(path)==before and signature(meta_path)==mbefore
                for p,h,stat in [(path,digest,before),(meta_path,hashlib.sha256(metadata_bytes).hexdigest(),mbefore)]:
                    files[str(p.relative_to(ROOT))]=dict(sha256=h,stat=stat)
                records.append(dict(configuration=cid,class_name=cls,image=s['image'],role=s['role'],
                                    global_score=float(meta['score']),local_max=lm,top1=top,map_sha256=digest))
                timing.append(dict(configuration=cid,class_name=cls,image=s['image'],io_hash_load_seconds=io_seconds,local_readout_seconds=readout_seconds))
            log(f'extract {cid}/{cls}: {len(samples)} verified maps')
    assert len(records)==6240 and len(files)==12480
    gzwrite(OUT/'scalar_features.json.gz',records)
    gzwrite(OUT/'source_inventory.json.gz',files)
    gzwrite(OUT/'extraction_timing.json.gz',timing)
    write(OUT/'extraction_receipt.json',dict(status='VERIFIED',records=len(records),source_files=len(files),
        scalar_features_sha256=sha(OUT/'scalar_features.json.gz'),source_inventory_sha256=sha(OUT/'source_inventory.json.gz'),
        wall_seconds=time.perf_counter()-start,gt_masks_read=0,model_forward=0))


def score():
    check_frozen()
    assert not (OUT/'scores.json.gz').exists(),'Do not overwrite frozen scores'
    assert sha(OUT/'scalar_features.json.gz')==read(OUT/'extraction_receipt.json')['scalar_features_sha256']
    rows=gzread(OUT/'scalar_features.json.gz');split=read(DESIGN/'normal_split_design.json')
    parameters={};scored=[];start=time.perf_counter()
    for cid in CONFIGS:
        parameters[cid]={}
        for cls,group in split['classes'].items():
            block=[r for r in rows if r['configuration']==cid and r['class_name']==cls]
            byid={r['image']:r for r in block}
            fitrows=[byid[x] for x in group['normal_fit']]
            assert all(r['role']=='calibration' for r in fitrows)
            fit=dict(global_=None)
            fit={'global':fit_scale([r['global_score'] for r in fitrows]),'local':fit_scale([r['local_max'] for r in fitrows])}
            sc,zg,zl=scores([r['global_score'] for r in block],[r['local_max'] for r in block],[r['top1'] for r in block],fit)
            cal=np.array([r['image'] in set(group['normal_threshold']) for r in block]);allcal=np.array([r['role']=='calibration' for r in block])
            assert cal.sum()==50 and allcal.sum()==100
            thresholds={a:normal_threshold(sc[a][allcal if a=='B0' else cal]) for a in ARMS}
            parameters[cid][cls]=dict(fit=fit,thresholds=thresholds)
            for i,r in enumerate(block):
                scored.append(dict(**r,z_global=float(zg[i]),z_local=float(zl[i]),
                    scores={a:float(sc[a][i]) for a in ARMS},
                    decisions={a:int(sc[a][i]>thresholds[a]) for a in ARMS}))
    write(OUT/'parameters.json',parameters);gzwrite(OUT/'scores.json.gz',scored)
    write(OUT/'score_receipt.json',dict(status='SCORES_FROZEN_BEFORE_EVALUATION',records=len(scored),
        scores_sha256=sha(OUT/'scores.json.gz'),parameters_sha256=sha(OUT/'parameters.json'),
        wall_seconds=time.perf_counter()-start,gt_masks_read=0,labels_used_for_fit_or_threshold=False))
    log('scores frozen; no test labels used for fitting/scoring')


def evaluate():
    frozen=check_frozen();receipt=read(OUT/'score_receipt.json')
    assert sha(OUT/'scores.json.gz')==receipt['scores_sha256']
    assert sha(OUT/'parameters.json')==receipt['parameters_sha256']
    m=read(BASE/'manifest.json');labels={s['image']:s['label'] for s in m['samples'] if s['role']=='test'}
    rows=[r for r in gzread(OUT/'scores.json.gz') if r['role']=='test']
    parameters=read(OUT/'parameters.json');base_metrics=read(BASE/'metrics_by_class.json')
    with gzip.open(BASE/'tables/per_image_predictions.csv.gz','rt') as f:
        old={(r['configuration'],r['image']):r for r in csv.DictReader(f) if r['configuration'] in CONFIGS}
    rng=np.random.default_rng(frozen['bootstrap_seed']);weights={};image_order={}
    for cls in m['classes']:
        ids=sorted(s['image'] for s in m['samples'] if s['role']=='test' and s['class_name']==cls)
        image_order[cls]=ids;weights[cls]=paired_weights([labels[x] for x in ids],frozen['bootstrap_repetitions'],rng)
    bykey={(r['configuration'],r['image']):r for r in rows};perclass=[];changes=[];macro={};boot={};oracle_error=0.
    for cid in CONFIGS:
        boot[cid]={a:[] for a in ARMS}
        for cls,ids in image_order.items():
            block=[bykey[cid,x] for x in ids];y=np.array([labels[x] for x in ids],bool)
            for r in block:
                assert r['global_score']==float(old[cid,r['image']]['score'])
                assert r['decisions']['B0']==int(old[cid,r['image']]['prediction'])
            for arm in ARMS:
                s=np.array([r['scores'][arm] for r in block]);threshold=parameters[cid][cls]['thresholds'][arm]
                measured=weighted_metrics(y,s,threshold,np.ones((1,len(y))))[0]
                oracle=np.array([roc_auc_score(y,s),average_precision_score(y,s),np.mean((s>threshold)[~y]),np.mean((s>threshold)[y])])
                error=float(np.abs(measured-oracle).max());oracle_error=max(oracle_error,error);assert error<1e-12
                value=dict(configuration=cid,class_name=cls,arm=arm,threshold=threshold,
                    **dict(zip(METRICS,measured.tolist())),TP=int(((s>threshold)&y).sum()),FP=int(((s>threshold)&~y).sum()),
                    FN=int(((s<=threshold)&y).sum()),TN=int(((s<=threshold)&~y).sum()))
                perclass.append(value)
                boot[cid][arm].append(weighted_metrics(y,s,threshold,weights[cls]))
                if arm in ('B0','B1'):
                    for name in ('image_auroc','image_ap'):assert abs(value[name]-base_metrics[cid][cls][name])<1e-12
                if arm=='B0':
                    for name in METRICS:assert abs(value[name]-base_metrics[cid][cls][name])<1e-12
                    assert threshold==base_metrics[cid][cls]['threshold']
            for r,yy in zip(block,y):
                b=bool(r['decisions']['B1'])
                for arm in ('B2','B3','B4','P'):
                    q=bool(r['decisions'][arm]);kind=None
                    if yy and not b and q:kind='rescued_FN'
                    elif yy and b and not q:kind='lost_TP'
                    elif not yy and not b and q:kind='introduced_FP'
                    elif not yy and b and not q:kind='removed_FP'
                    if kind:changes.append(dict(configuration=cid,class_name=cls,image=r['image'],label=int(yy),arm=arm,change=kind,
                        g=r['global_score'],local_max=r['local_max'],z_global=r['z_global'],z_local=r['z_local'],
                        baseline_score=r['scores']['B1'],baseline_threshold=parameters[cid][cls]['thresholds']['B1'],
                        candidate_score=r['scores'][arm],candidate_threshold=parameters[cid][cls]['thresholds'][arm]))
            # Positive affine transforms must preserve each branch's ranking.
            for field,raw in [('z_global','global_score'),('z_local','local_max')]:
                assert abs(roc_auc_score(y,[r[field] for r in block])-roc_auc_score(y,[r[raw] for r in block]))<1e-12
                assert abs(average_precision_score(y,[r[field] for r in block])-average_precision_score(y,[r[raw] for r in block]))<1e-12
        macro[cid]={}
        for arm in ARMS:
            group=[r for r in perclass if r['configuration']==cid and r['arm']==arm]
            macro[cid][arm]={name:float(np.mean([r[name] for r in group])) for name in METRICS}
            macro[cid][arm].update({name:sum(r[name] for r in group) for name in ('TP','FP','FN','TN')})
            boot[cid][arm]=np.mean(boot[cid][arm],axis=0)
        log(f'evaluate {cid}: fixed 6 arms / 6 classes / 2000 paired replicates')
    ad=list(CONFIGS[1:]);macro['ad_k4_mean']={};boot['ad_k4_mean']={}
    for arm in ARMS:
        macro['ad_k4_mean'][arm]={name:float(np.mean([macro[c][arm][name] for c in ad])) for name in METRICS}
        macro['ad_k4_mean'][arm].update({name+'_seed_sd':float(np.std([macro[c][arm][name] for c in ad],ddof=1)) for name in METRICS})
        boot['ad_k4_mean'][arm]=np.mean([boot[c][arm] for c in ad],axis=0)
    deltas=[]
    for cid in macro:
        for arm in ('B2','B3','B4','P'):
            for comparator in ('B1','B2','B3'):
                if arm==comparator:continue
                values=boot[cid][arm]-boot[cid][comparator]
                for i,name in enumerate(METRICS):
                    lo,hi=np.quantile(values[:,i],[.025,.975],method='linear')
                    row=dict(configuration=cid,arm=arm,comparator=comparator,metric=name,
                        delta=macro[cid][arm][name]-macro[cid][comparator][name],ci95_low=float(lo),ci95_high=float(hi))
                    if cid=='ad_k4_mean':row['seed_delta_sd']=float(np.std([macro[c][arm][name]-macro[c][comparator][name] for c in ad],ddof=1))
                    else:row['seed_delta_sd']=''
                    deltas.append(row)
    csvwrite(OUT/'per_class.csv',perclass)
    csvwrite(OUT/'paired_deltas.csv',deltas)
    csvwrite(OUT/'decision_changes.csv',sorted(changes,key=lambda r:(r['configuration'],r['arm'],r['change'],r['image'])))
    write(OUT/'macro.json',macro)
    write(OUT/'evaluation_receipt.json',dict(status='EVALUATED',configurations=4,class_arm_rows=len(perclass),test_images_per_configuration=960,
        source_score_sha256=receipt['scores_sha256'],oracle_max_error=oracle_error,bootstrap=2000,
        pairing='Same class/label-stratified image multiplicities for all arms and all AD seeds',
        uncertainty='Conditional on fixed fit/threshold sets and six development classes; not independent confirmation',
        affine_invariance='PASS',B0_original_metrics_and_predictions='PASS',thresholds_selected_with_test_labels=False,
        pixel_metrics='Unchanged baseline maps and original map thresholds; no new pixel metric computation or image-score gating'))


def verify():
    check_frozen();inventory=gzread(OUT/'source_inventory.json.gz')
    assert sha(OUT/'source_inventory.json.gz')==read(OUT/'extraction_receipt.json')['source_inventory_sha256']
    for p,v in inventory.items():assert signature(ROOT/p)==v['stat'],p
    assert sha(OUT/'scores.json.gz')==read(OUT/'score_receipt.json')['scores_sha256']
    assert sha(OUT/'parameters.json')==read(OUT/'score_receipt.json')['parameters_sha256']
    timing=gzread(OUT/'extraction_timing.json.gz');cost={}
    for cid in CONFIGS:
        block=[r for r in timing if r['configuration']==cid]
        cost[cid]={field:{'p50_ms':float(np.quantile([r[field]*1000 for r in block],.5)),
                          'p95_ms':float(np.quantile([r[field]*1000 for r in block],.95))}
                   for field in ('io_hash_load_seconds','local_readout_seconds')}
    write(OUT/'verification_receipt.json',dict(status='VERIFIED',source_files_unchanged=len(inventory),
        source_map_hashes_verified=6240,source_stat_recheck=True,model_forward=0,training_steps=0,
        score_freeze_sha256=sha(OUT/'scores.json.gz'),cost=cost,
        scope='Baseline content hashes verified on extraction; all source size/mtime/ctime/inode unchanged after evaluation',
        artifacts_sha256={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='verification_receipt.json'}))
    log('VERIFIED: 6240 source maps, 12480 unchanged source files, fixed scores and normal-only calibration')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['extract','score','evaluate','verify','all']);args=parser.parse_args()
    stages={'extract':extract,'score':score,'evaluate':evaluate,'verify':verify}
    if args.stage=='all':
        for function in stages.values():function()
    else:stages[args.stage]()
