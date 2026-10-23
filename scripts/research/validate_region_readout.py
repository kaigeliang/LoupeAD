"""CPU feasibility: seal scores before reading labels/GT; immutable old cache only."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse
import csv
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import average_precision_score, roc_auc_score
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.course.p3_region_readout import (fit_region_readout, region_readout,
    control_readouts, conformal_threshold, conformal_pvalue)
OUT = ROOT/'research/outputs/region_readout_v1'
CACHE = ROOT/'cache/region_readout_v1'
ARMS = ('native_top1', 'native_max', 'unconnected', 'region', 'AD_P')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p, x):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
def gzread(p):
    with gzip.open(p, 'rt') as f: return json.load(f)
def gzwrite(p,x):
    with gzip.GzipFile(filename=str(p),mode='wb',mtime=0) as f:
        f.write(json.dumps(x,ensure_ascii=False,allow_nan=False).encode())
def csvwrite(p, rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def score():
    if (OUT/'score_receipt.json').exists(): raise RuntimeError('Scores sealed; do not overwrite')
    start=time.perf_counter();p=read(OUT/'protocol.json')
    export=read(CACHE/'receipt.json')
    assert export['script_sha256']==sha(ROOT/'scripts/research/export_region_readout_cache.py')
    for name,h in export['output_sha256'].items(): assert sha(CACHE/name)==h,name
    for name,h in export['source_sha256'].items(): assert sha(ROOT/name)==h,name
    index=read(CACHE/'index.json')
    with np.load(CACHE/'bundle.npz',allow_pickle=False) as z: grids=z['grids']
    assert grids.shape==(4680,32,32) and len(index)==4680 and np.isfinite(grids).all()
    old={(r['class_name'],r['seed'],r['image']):r for r in gzread(ROOT/'research/outputs/course_p3_af_v1/scores.json.gz') if r['condition']=='clean'}
    split=read(ROOT/'research/outputs/p3_design_20261022/normal_split_design.json')['classes']
    sources=['research/course/p3_region_readout.py','scripts/research/validate_region_readout.py',
             'scripts/research/export_region_readout_cache.py','research/outputs/region_readout_v1/protocol.json',
             'research/outputs/course_p3_af_v1/scores.json.gz','research/outputs/p3_design_20261022/normal_split_design.json',
             'research/outputs/course_p1p2/manifest.json']
    freeze={s:sha(ROOT/s) for s in sources}
    freeze.update({str((CACHE/s).relative_to(ROOT)):sha(CACHE/s) for s in ('bundle.npz','index.json','receipt.json')})
    write(OUT/'execution_freeze.json',dict(source_sha256=freeze,created_unix=time.time(),stage='BEFORE_SCORING',protocol=p))
    fits={};rows=[];maps=[];parity=0.;equivalence=0
    for cls in p['classes']:
        for seed in p['seeds']:
            inds=[i for i,r in enumerate(index) if r['class_name']==cls and r['seed']==seed]
            byimage={index[i]['image']:i for i in inds}
            assert len(byimage)==len(inds)
            fitids=split[cls]['normal_fit'];calids=split[cls]['normal_threshold']
            assert len(fitids)==len(calids)==50 and not set(fitids)&set(calids)
            fit=fit_region_readout([grids[byimage[x]] for x in fitids],p['sizes'],p['epsilon'])
            block=[]
            for i in inds:
                r=index[i];a=grids[i];k=(cls,seed,r['image']);prev=old[k]
                assert r['source_sha256']==prev['raw_sha256']
                region=region_readout(a,fit);controls=control_readouts(a,fit)
                error=abs(controls['top1_mean']-prev['scores']['AD']);parity=max(parity,error)
                assert error<1e-7, (k,error)
                assert region['score']==float(region['localization'].max())
                group='normal_fit' if r['image'] in fitids else 'normal_threshold' if r['image'] in calids else 'test'
                assert r['group']==group
                scores=dict(native_top1=controls['top1_mean'],native_max=controls['raw_max'],unconnected=controls['unconnected'],region=region['score'],AD_P=prev['scores']['AD_P'])
                rr=dict(class_name=cls,seed=seed,image=r['image'],group=group,scores=scores,window_maxima=region['window_maxima'],winning_scale=max(region['window_maxima'],key=region['window_maxima'].get),cache_index=i)
                block.append(rr);maps.append(region['localization'])
            thresholds={a:conformal_threshold([r['scores'][a] for r in block if r['group']=='normal_threshold']) for a in ARMS}
            fits[f'{cls}/{seed}']=dict(fit=fit,thresholds=thresholds)
            for r in block:
                r['decisions']={a:int(r['scores'][a]>thresholds[a]) for a in ARMS}
                for a in ARMS:
                    pv=conformal_pvalue(r['scores'][a],[x['scores'][a] for x in block if x['group']=='normal_threshold'])
                    assert (pv<=p['alpha'])==bool(r['decisions'][a]);equivalence+=1
            rows.extend(block)
    gzwrite(OUT/'scores.json.gz',rows);write(OUT/'parameters.json',fits)
    # Maps follow score rows (not cache-index order); float64 preserves threshold equivalence.
    np.savez_compressed(CACHE/'region_maps.npz',maps=np.stack(maps))
    write(OUT/'score_receipt.json',dict(status='SCORES_SEALED_BEFORE_LABEL_EVALUATION',records=len(rows),
        scores_sha256=sha(OUT/'scores.json.gz'),parameters_sha256=sha(OUT/'parameters.json'),maps_sha256=sha(CACHE/'region_maps.npz'),
        execution_freeze_sha256=sha(OUT/'execution_freeze.json'),native_top1_max_abs_parity=parity,
        pvalue_threshold_equivalence_checks=equivalence,wall_seconds=time.perf_counter()-start,
        GPU_calls=0,encoder_calls=0,GT_masks_read=0,test_labels_used_for_scoring=False))
    print(json.dumps(read(OUT/'score_receipt.json')),flush=True)
def exact_pixel_metrics(scores, positives, region_mass, regions):
    """Exact 448 pixel ranks for 14x14-constant maps, grouping ALL equal scores."""
    s=np.asarray(scores).ravel();pos=np.asarray(positives).ravel();neg=196-pos
    mass=np.asarray(region_mass).ravel();order=np.argsort(-s,kind='stable');s=s[order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(pos[order])[ends];fp=np.cumsum(neg[order])[ends];rm=np.cumsum(mass[order])[ends]
    dp=np.diff(np.r_[0,tp]);tpr=np.r_[0,tp/tp[-1]];fpr=np.r_[0,fp/fp[-1]];pro=np.r_[0,rm/regions]
    dx=np.diff(fpr);valid=(dx>0)&(fpr[:-1]<.05);x0=fpr[:-1][valid];x1=np.minimum(fpr[1:][valid],.05)
    y0=pro[:-1][valid];y1=y0+(pro[1:][valid]-y0)*(x1-x0)/dx[valid]
    return dict(pixel_auroc=float(np.trapezoid(tpr,fpr)),pixel_ap=float(np.sum(dp/tp[-1]*tp/(tp+fp))),
                aupro_005=float(np.sum((x1-x0)*(y0+y1)/2)/.05))
def evaluate():
    if (OUT/'evaluation_receipt.json').exists(): raise RuntimeError('Evaluation sealed; do not overwrite')
    start=time.perf_counter();rec=read(OUT/'score_receipt.json')
    assert sha(OUT/'scores.json.gz')==rec['scores_sha256'] and sha(OUT/'parameters.json')==rec['parameters_sha256']
    assert sha(CACHE/'region_maps.npz')==rec['maps_sha256']
    for path,h in read(OUT/'execution_freeze.json')['source_sha256'].items(): assert sha(ROOT/path)==h,path
    rows=gzread(OUT/'scores.json.gz');pars=read(OUT/'parameters.json');p=read(OUT/'protocol.json')
    manifest=read(ROOT/'research/outputs/course_p1p2/manifest.json');sample={r['image']:r for r in manifest['samples']}
    images=[];scales=[]
    for cls in p['classes']:
        for seed in p['seeds']:
            rr=[r for r in rows if r['class_name']==cls and r['seed']==seed and r['group']=='test']
            y=np.array([sample[r['image']]['label'] for r in rr],dtype=bool)
            for a in ARMS:
                scores=np.array([r['scores'][a] for r in rr]);pred=np.array([r['decisions'][a] for r in rr],dtype=bool)
                images.append(dict(class_name=cls,seed=seed,arm=a,recall=float(pred[y].mean()),fpr=float(pred[~y].mean()),
                    auroc=float(roc_auc_score(y,scores)),ap=float(average_precision_score(y,scores)),
                    TP=int(pred[y].sum()),FN=int((~pred[y]).sum()),FP=int(pred[~y].sum()),TN=int((~pred[~y]).sum())))
            scales.append(dict(class_name=cls,seed=seed,**{f'winner_{s}':sum(r['winning_scale']==str(s) for r in rr) for s in p['sizes']},
                MAD_floor_scales=sum(t['floor_triggered'] for t in pars[f'{cls}/{seed}']['fit']['region'].values())))
    csvwrite(OUT/'image_metrics.csv',images);csvwrite(OUT/'mechanism.csv',scales)
    # Independent GT import occurs only AFTER score sealing. Existing old-six development IDs only.
    maskreceipt=read(CACHE/'mask_receipt.json')
    assert maskreceipt['frozen_scores_receipt_sha256']==sha(OUT/'score_receipt.json')
    for name,h in maskreceipt['output_sha256'].items(): assert sha(CACHE/name)==h,name
    mi=read(CACHE/'mask_index.json')
    with np.load(CACHE/'masks.npz',allow_pickle=False) as z: masks=z['masks']
    maskby={r if isinstance(r,str) else r['image']:masks[i].astype(bool) for i,r in enumerate(mi)}
    assert set(maskby)=={r['image'] for r in rows if r['group']=='test'}
    for r in mi:
        assert r['label']==sample[r['image']]['label'] and r['mask']==sample[r['image']]['mask']
    assert len(maskby)==960
    occupancy={};masses={};components={}
    for image,gt in maskby.items():
        assert gt.shape==(448,448)
        cc,n=label(gt,np.ones((3,3)));areas=np.bincount(cc.ravel());mass=np.zeros(gt.shape)
        if n:mass[gt]=1/areas[cc[gt]]
        occupancy[image]=gt.reshape(32,14,32,14).sum((1,3))
        masses[image]=mass.reshape(32,14,32,14).sum((1,3))
        components[image]=(cc,areas)
    with np.load(CACHE/'bundle.npz',allow_pickle=False) as z: raw=z['grids']
    with np.load(CACHE/'region_maps.npz',allow_pickle=False) as z: regionmaps=z['maps']
    pixels=[]
    for cls in p['classes']:
        for seed in p['seeds']:
            inds=[i for i,r in enumerate(rows) if r['class_name']==cls and r['seed']==seed and r['group']=='test']
            rr=[rows[i] for i in inds];occ=np.stack([occupancy[r['image']] for r in rr]);mass=np.stack([masses[r['image']] for r in rr])
            nr=sum(len(components[r['image']][1])-1 for r in rr)
            for arm in ('native_max','region'):
                arr=np.stack([raw[r['cache_index']] for r in rr]) if arm=='native_max' else regionmaps[inds]
                met=exact_pixel_metrics(arr,occ,mass,nr);tau=pars[f'{cls}/{seed}']['thresholds'][arm]
                hits=arr>tau;normal=np.array([not sample[r['image']]['label'] for r in rr]);bg=196-occ
                hitcomp=0;coverage=0.;smallhit=0;smalln=0
                for j,r in enumerate(rr):
                    cc,areas=components[r['image']]
                    if len(areas)==1: continue
                    pixelhits=np.repeat(np.repeat(hits[j],14,0),14,1)
                    overlap=np.bincount(cc[pixelhits],minlength=len(areas))[1:]
                    hitcomp+=int((overlap>0).sum());coverage+=float((overlap/areas[1:]).sum())
                    small=areas[1:]<=196;smalln+=int(small.sum());smallhit+=int((overlap[small]>0).sum())
                pixels.append(dict(class_name=cls,seed=seed,arm=arm,**met,regions=nr,component_any_hit=hitcomp/nr,component_mean_coverage=coverage/nr,
                    small_components=smalln,small_any_hit=smallhit/smalln if smalln else 0.,normal_image_pixel_FPR=float(hits[normal].mean()),
                    anomalous_background_FPR=float((hits[~normal]*bg[~normal]).sum()/bg[~normal].sum())))
    csvwrite(OUT/'pixel_diagnostics.csv',pixels)
    macro={}
    for arm in ARMS:
        ir=[r for r in images if r['arm']==arm];pr=[r for r in pixels if r['arm']==arm]
        macro[arm]={k:float(np.mean([r[k] for r in ir])) for k in ('recall','fpr','auroc','ap')}
        macro[arm].update({k:sum(r[k] for r in ir) for k in ('TP','FN','FP','TN')})
        macro[arm]['recall_seed_macro_sd']=float(np.std([np.mean([r['recall'] for r in ir if r['seed']==s]) for s in p['seeds']],ddof=1))
        if pr:macro[arm].update({k:float(np.mean([r[k] for r in pr])) for k in ('pixel_ap','pixel_auroc','aupro_005','component_any_hit','component_mean_coverage','small_any_hit','normal_image_pixel_FPR','anomalous_background_FPR')})
    c=macro['region'];image_gate=all(c['recall']>macro[a]['recall'] and c['fpr']<=macro[a]['fpr'] for a in ('native_top1','native_max','unconnected'))
    pixel_gate=all(c[k]>=macro['native_max'][k] for k in ('pixel_ap','aupro_005'))
    write(OUT/'summary.json',dict(macro=macro,promotion_image_gate=image_gate,promotion_pixel_gate=pixel_gate,
        decision='ELIGIBLE_FOR_REVIEW_NOT_AUTORUN' if image_gate and pixel_gate else 'NO_GO_THIS_VERSION',
        evidence='old-six clean development, no independent generalization; pixel diagnostic nearest geometry',
        limits=['no stress or new-six evaluation','no native-resolution small-component claim','no mathematical recall guarantee','no novelty claim']))
    write(OUT/'evaluation_receipt.json',dict(status='COMPLETE_CPU_DEVELOPMENT_SCREEN',image_rows=len(images),pixel_rows=len(pixels),test_decisions=2880,
        unique_test_images=960,GT_masks_decoded=maskreceipt['gt_masks_read'],GT_arrays_evaluated=960,new_GPU_hours=0,wall_seconds=time.perf_counter()-start,
        output_sha256={n:sha(OUT/n) for n in ('image_metrics.csv','mechanism.csv','pixel_diagnostics.csv','summary.json')},
        mask_input_sha256={n:sha(CACHE/n) for n in ('masks.npz','mask_index.json','mask_receipt.json')}))
    print(json.dumps(read(OUT/'summary.json'),indent=2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['score','evaluate']);args=parser.parse_args()
    {'score':score,'evaluate':evaluate}[args.stage]()
