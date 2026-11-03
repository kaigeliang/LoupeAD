#!/usr/bin/env python3
"""Evaluate sealed simplex predictions; labels/GT are accessed only here."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k] = '2'
import numpy as np
from coupled_normal_simplex import ARMS, read, sha, save, require


def csvsave(path, rows):
    with Path(path).open('x', newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader(); w.writerows(rows)


def evaluate(protocol, run):
    t=time.monotonic(); p=read(protocol); seal=read(run/'prediction_seal.json')
    require(p['status']=='FROZEN' and p['arms']==ARMS, 'frozen protocol/arms')
    require(sha(Path(__file__).with_name('coupled_normal_simplex.py'))==p['runner_sha256']==seal['runner_sha256'], 'producer source identity')
    require(seal['GT_decodes']==0 and seal['encoder_forwards']==0 and seal['training_updates']==0, 'no forbidden producer access')
    require(sha(__file__)==p['evaluator_sha256'], 'evaluator identity')
    require(seal['status']=='SEALED_BEFORE_LABEL_EVALUATION' and
            seal['protocol_sha256']==sha(protocol) and
            seal['predictions_sha256']==sha(run/'predictions.json') and
            seal['thresholds_sha256']==sha(run/'thresholds.json'), 'prediction seal')
    parent=Path(p['source_run']); spatial=Path(p['spatial_run'])
    require(sha(parent/'predictions/manifest.json')==p['parent_sha256']['predictions/manifest.json'], 'metadata hash')
    require(sha(spatial/'receipt.json')==p['spatial_receipt_sha256'], 'spatial identity')
    sr=read(spatial/'receipt.json')
    meta={(r['id'],r['seed']):r for r in read(parent/'predictions/manifest.json')}
    thresholds={(x['class_name'],x['seed']):x for x in read(run/'thresholds.json')}
    pred=read(run/'predictions.json'); rows=[]; cards=[]
    require(len(pred)==504 and len({(r['id'],r['seed']) for r in pred})==504 and {(r['id'],r['seed']) for r in pred}==set(meta), 'complete unique prediction cohort')
    for r in pred:
        require(sha(run/r['file'])==r['sha256'], 'all504 map bytes before first GT access')
        m=meta[r['id'],r['seed']]
        require(all(r[k]==m[k] for k in ['image','class_name','role']), 'prediction metadata parity')
    query=[m for m in meta.values() if m['role']=='query']
    require(len(query)==384 and len({m['id'] for m in query if m['label']==0})==64 and len({m['id'] for m in query if m['label']==1})==64, 'complete64normal64anomaly')
    out=run/'evaluation'; require(not out.exists(), 'new evaluation required'); out.mkdir()
    for r in pred:
        if r['role']!='query':continue
        require(time.monotonic()-t<p['evaluation_seconds'], 'evaluation wall cap')
        m=meta[r['id'],r['seed']]; y=int(m['label']); key=m['class_name']+('_A_' if y else '_N_')+Path(m['image']).stem
        f=spatial/'arrays'/(key+'.npz')
        require(sha(f)==sr['output_sha256']['arrays/'+key+'.npz'], 'GT diagnostic bytes')
        with np.load(f) as z: frac=z['gt_fraction_'+str(r['seed'])].ravel()
        require(np.isfinite(frac).all() and frac.min()>=0 and frac.max()<=1+1e-6, 'GT fraction domain')
        if not y:require(not np.any(frac), 'normal GT zero')
        require(sha(run/r['file'])==r['sha256'], 'map bytes')
        with np.load(run/r['file']) as z:
            maps=z['maps']; keep=z['keep']
        tau=thresholds[r['class_name'],r['seed']]; base=r['official_score']>tau['official']
        for j,arm in enumerate(['official']+ARMS):
            if arm=='official':
                score=r['official_score']; threshold=tau['official']; trigger=base
                firing=np.array([],dtype=int); witness=-1; hit=False; w_hit=False
            else:
                a=maps[j-1].ravel(); threshold=tau['rescue'][arm]; score=float(a.max())
                require(abs(score-r['scores'][j-1])<1e-12 and int(a.argmax())==r['witnesses'][j-1], 'score/witness parity')
                require(np.all(a[~keep]==0), 'outside keep unchanged')
                firing=np.flatnonzero(a>threshold); witness=int(a.argmax()); trigger=bool(len(firing))
                hit=bool(np.any(frac[firing]>0)); w_hit=bool(frac[witness]>0)
            alarm=bool(base or trigger); changed=bool(alarm and not base)
            row=dict(id=r['id'],image=r['image'],class_name=r['class_name'],seed=r['seed'],label=y,
                arm=arm,official_score=r['official_score'],official_threshold=tau['official'],
                score=score,threshold=threshold,baseline_alarm=bool(base),alarm=alarm,changed=changed,
                firing_count=len(firing),GT_firing_count=int(np.sum(frac[firing]>0)),
                firing_GT_supported=hit,witness_index=witness,witness_GT_supported=w_hit)
            rows.append(row)
            if changed:
                cards.append(dict(**row,firing_indices=firing.tolist(),map_file=r['file'],
                                  spatial_key=key,GT_class='GT_GRID_SUPPORTED' if hit else ('NORMAL_FP' if not y else 'NON_GT_REQUIRES_VISUAL')))
    csvsave(out/'per_image.csv',rows);save(out/'changes.json',cards)
    summary=[]; group=[]
    for arm in ['official']+ARMS:
        rr=[x for x in rows if x['arm']==arm]; changes=[x for x in rr if x['changed']]
        s=dict(arm=arm,FP=sum(x['alarm'] and not x['label'] for x in rr),
            FN=sum(not x['alarm'] and x['label'] for x in rr),
            rescued_FN=sum(x['label'] for x in changes), new_FP=sum(not x['label'] for x in changes),
            GT_supported_rescues=sum(x['label'] and x['firing_GT_supported'] for x in changes),
            non_GT_rescues=sum(x['label'] and not x['firing_GT_supported'] for x in changes),
            rescued_unique=sorted({x['id'] for x in changes if x['label']}),
            added_FP_unique=sorted({x['id'] for x in changes if not x['label']}))
        require(all(not x['baseline_alarm'] or x['alarm'] for x in rr), 'OR preservation')
        perid={id:(sum(x['changed'] and x['label'] for x in rr if x['id']==id),
                   sum(x['changed'] and not x['label'] for x in rr if x['id']==id)) for id in {x['id'] for x in rr}}
        strata=[sorted({x['id'] for x in rr if x['class_name']==cls and x['label']==y}) for cls in p['classes'] for y in (0,1)]
        rng=np.random.default_rng(p['bootstrap_seed']); boot=[]
        for _ in range(2000):
            ids=[id for st in strata for id in rng.choice(st,len(st),replace=True)]
            boot.append(np.sum([perid[id] for id in ids],axis=0)/192)
        s['descriptive_bootstrap95_recall_gain_FPR_increase']=np.quantile(boot,[.025,.975],axis=0).tolist()
        summary.append(s)
        for cls in p['classes']:
            for seed in p['seeds']:
                sub=[x for x in rr if x['class_name']==cls and x['seed']==seed]
                group.append(dict(arm=arm,class_name=cls,seed=seed,
                    FP=sum(x['alarm'] and not x['label'] for x in sub),
                    FN=sum(not x['alarm'] and x['label'] for x in sub),
                    GT_rescues=sum(x['changed'] and x['label'] and x['firing_GT_supported'] for x in sub)))
    lookup={s['arm']:s for s in summary}; candidate=lookup['coupled_simplex']; raw=lookup['raw_two_layer']
    empirical=candidate['rescued_FN']>0 and candidate['new_FP']==0
    spatial_value=candidate['GT_supported_rescues']>raw['GT_supported_rescues'] or (
        candidate['GT_supported_rescues']==raw['GT_supported_rescues'] and candidate['non_GT_rescues']<raw['non_GT_rescues'])
    beats_controls=all(candidate['GT_supported_rescues']>lookup[a]['GT_supported_rescues'] for a in ['joint_nearest','independent_simplex'])
    decision='EMPIRICAL_PASS_REQUIRES_CONFIRMATION' if empirical else 'NO_GO_FIXED_RECIPE'
    save(out/'summary.json',dict(status=decision,arms=summary,groups=group,
        unique_query_images=128,unique_normal_images=64,unique_anomaly_images=64,
        primary_empirical_pass=empirical,spatial_value_over_rawdual=spatial_value,
        mechanism_value_over_joint_and_independent=beats_controls,
        mechanism_supported=bool(empirical and spatial_value and beats_controls),
        limitations=['historically exposed development; no untouched confirmation',
            'three reference seeds are repeated observations, not independent images',
            'zero observed added FP is not a population guarantee',
            'GT grid intersection is spatial support, not causal attribution',
            'official dense pixel maps remain unchanged; no segmentation improvement claim']))
    # Visualization set: all candidate changes + all raw-dual rescues + hardest
    # normal candidate margin in each class/seed. Selection only post-seal.
    chosen={(r['id'],r['seed']) for r in cards if r['arm'] in ['coupled_simplex','raw_two_layer']}
    for cls in p['classes']:
        for seed in p['seeds']:
            normals=[r for r in rows if r['arm']=='coupled_simplex' and not r['label'] and r['class_name']==cls and r['seed']==seed]
            r=max(normals,key=lambda r:r['score']-r['threshold']);chosen.add((r['id'],r['seed']))
    save(out/'visual_queue.json',[dict(id=id,seed=seed) for id,seed in sorted(chosen)])
    render(p,run,out,pred,meta,thresholds,chosen)
    hashes={str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file()}
    save(out/'receipt.json',dict(status='COMPLETE_PENDING_VISUAL_REVIEW',evaluator_sha256=sha(__file__),
        seal_sha256=sha(run/'prediction_seal.json'),output_sha256=hashes,elapsed_seconds=time.monotonic()-t,
        normal_records=192,anomaly_records=192,all_arms_records=len(rows),encoder_forwards=0))
    print(json.dumps(dict(status=decision,arms=summary),indent=2))


def render(p,run,out,pred,meta,thresholds,chosen):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    (out/'cards').mkdir(); records=[]
    cohort_path=Path(p['source_run'])/'cohort.json'
    require(sha(cohort_path)==p['parent_sha256']['cohort.json'], 'cohort identity before RGB')
    identities=read(cohort_path)['identities']
    for r in pred:
        if (r['id'],r['seed']) not in chosen:continue
        m=meta[r['id'],r['seed']]; image=Path(p['data_root'])/m['image']
        require(sha(image)==identities[m['image']]['sha256'], 'RGB source identity')
        rgb=np.asarray(Image.open(image).convert('RGB'))
        gt=None
        if m['label']:
            mask=Path(p['data_root'])/m['mask'];require(sha(mask)==m['mask_sha256'],'native GT identity')
            gt=np.asarray(Image.open(mask).convert('L'))>0
        with np.load(run/r['file']) as z: maps=z['maps']
        tau=thresholds[r['class_name'],r['seed']]
        fig,axs=plt.subplots(1,4,figsize=(16,4))
        for ax in axs:ax.imshow(rgb);ax.axis('off')
        if gt is not None:
            for ax in axs:ax.contour(gt,levels=[.5],colors='lime',linewidths=.7)
        axs[0].set_title('RGB + native GT (green)')
        for ax,arm in zip(axs[1:],['raw_two_layer','coupled_simplex','independent_simplex']):
            j=ARMS.index(arm);a=maps[j]; threshold=tau['rescue'][arm]
            ax.imshow(a,extent=(0,rgb.shape[1],rgb.shape[0],0),cmap='magma',alpha=.52,vmin=0,vmax=max(float(a.max()),1e-12))
            yy,xx=np.nonzero(a>threshold)
            from matplotlib.patches import Rectangle
            for y,x in zip(yy,xx):
                ax.add_patch(Rectangle((x*rgb.shape[1]/a.shape[1],y*rgb.shape[0]/a.shape[0]),rgb.shape[1]/a.shape[1],rgb.shape[0]/a.shape[0],fill=False,edgecolor='cyan',linewidth=.6))
            ax.set_title(f'{arm}\nmax={a.max():.6f}, threshold={threshold:.6f}, firing={len(yy)}')
        fig.suptitle(f'{r["id"]} seed={r["seed"]} | label={m["label"]} | official {r["official_score"]:.6f} / {tau["official"]:.6f}')
        fig.tight_layout();name=hashlib.sha256((r['id']+'|'+str(r['seed'])).encode()).hexdigest()[:16]+'.jpg'
        fig.savefig(out/'cards'/name,dpi=115);plt.close(fig)
        records.append(dict(id=r['id'],seed=r['seed'],file='cards/'+name,sha256=sha(out/'cards'/name)))
    save(out/'cards/manifest.json',records)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--protocol',type=Path,required=True);a.add_argument('--run',type=Path,required=True);args=a.parse_args()
    evaluate(args.protocol,args.run)
