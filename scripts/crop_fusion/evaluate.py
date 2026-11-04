"""CPU evaluator of sealed original-resolution maps; never adjusts a threshold."""
import argparse
import json
from pathlib import Path
import sys
import time
import resource
import numpy as np
import cv2
from sklearn.metrics import roc_auc_score,average_precision_score
from run import read,save,sha,DATA


def histogram(values, labels, bins, bounds):
    lo,hi=bounds
    if not np.isfinite(values).all() or values.min()<lo or values.max()>hi:raise ValueError('Frozen histogram range violated')
    idx=np.minimum(((values-lo)/(hi-lo)*bins).astype(np.int64),bins-1)
    return np.bincount(idx[labels],minlength=bins),np.bincount(idx[~labels],minlength=bins)


def metrics(pos,neg):
    tp=pos[::-1].cumsum(dtype=np.float64);fp=neg[::-1].cumsum(dtype=np.float64)
    if tp[-1]==0 or fp[-1]==0:raise ValueError('Need both pixel labels')
    recall=tp/tp[-1];fpr=fp/fp[-1];precision=tp/np.maximum(tp+fp,1)
    auroc=float(np.trapz(np.r_[0,recall],np.r_[0,fpr]))
    ap=float(np.sum(np.diff(np.r_[0,recall])*precision))
    return dict(pixel_auroc=auroc,pixel_ap=ap,positive_pixels=int(tp[-1]),negative_pixels=int(fp[-1]))


def data_path(ds,image):
    if ds=='mvtec_ad':return DATA[ds]/image
    a=DATA['visa_old']/image
    return a if a.exists() else DATA['visa_new']/image


def evaluate(out,parent):
    seal=read(out/'score_seal.json');assert seal['status']=='SEALED_BEFORE_GT_EVALUATION'
    for p,h in seal['files'].items():assert sha(out/p)==h
    scores=read(out/'scores.json');thresholds=read(out/'thresholds.json');maps=read(out/'maps.json')
    source=read(out/'source_receipt.json')
    assert sha(out/'contract.json')==source['contract_sha256']
    if source.get('execution_amendment_sha256'):
        assert sha(out/'execution_amendment.json')==source['execution_amendment_sha256']
        assert read(out/'gpu_qualification.json')['status']=='PASS'
    contract=read(out/'contract.json');manifest=read(parent/'selection_manifest.json');protocol=read(parent/'protocol.json')
    assert sha(parent/'protocol.json')==contract['parent_protocol_sha256']
    assert sha(parent/'selection_manifest.json')==contract['parent_manifest_sha256']
    expected={(s['dataset'],i) for s in contract['scope'] for i in s['test']}
    actual=[(e['dataset'],e['image']) for e in maps]
    assert len(actual)==len(expected) and set(actual)==expected
    expected_scores={(s['dataset'],i) for s in contract['scope'] for i in s['test']+s['calibration']}
    lookup={(r['dataset'],r['image']):r for r in scores}
    assert len(scores)==len(expected_scores) and set(lookup)==expected_scores
    def check():
        if time.time()>seal['workflow_deadline_unix']:raise RuntimeError('Workflow time budget')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>contract['budget']['host_ram_gib']*2**30:raise RuntimeError('Evaluator RAM budget')
    check()
    stats={};oracle=[];image_rows=[]
    for sc in contract['scope']:
        ds,cls=sc['dataset'],sc['class_name'];ck=f'{ds}/{cls}'
        spec=manifest['datasets'][ds]['classes'][cls]
        rs=[lookup[(ds,i)] for i in sc['test']]
        assert len(rs)==len(sc['test']) and len(set(sc['test']))==len(rs)
        for arm in contract['arms']:
            stats[ck,arm]={'65536':[np.zeros(65536,np.int64),np.zeros(65536,np.int64)],'131072':[np.zeros(131072,np.int64),np.zeros(131072,np.int64)]}
        for r in rs:
            im=r['image'];gtlabel=spec['expected_assets'][im]['label']
            for a in contract['arms']:
                score=r['scores'][a];threshold=thresholds[ck][a]
                image_rows.append(dict(dataset=ds,class_name=cls,image=im,arm=a,label=gtlabel,score=score,threshold=threshold,pred=int(score>threshold)))
    image_lookup={(r['dataset'],r['image'],r['arm']):r for r in image_rows}
    for i,entry in enumerate(maps):
        check()
        ds,cls,im=entry['dataset'],entry['class_name'],entry['image'];ck=f'{ds}/{cls}'
        asset=manifest['datasets'][ds]['classes'][cls]['expected_assets'][im]
        assert sha(out/entry['path'])==entry['sha256']
        wh=asset['size_wh']
        if asset['label']==0:
            assert asset['mask'] is None
            gt=np.zeros((wh[1],wh[0]),bool)
        else:
            p=data_path(ds,asset['mask']);assert sha(p)==asset['mask_sha256']
            gt=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)>0
            assert gt.shape==(wh[1],wh[0]) and gt.any()
        with np.load(out/entry['path'],allow_pickle=False) as z:
            for a in contract['arms']:
                m=z['AD_official' if a=='W_map_top1' else a]
                assert m.shape==gt.shape and m.dtype==np.float64
                bounds=(0,1) if a=='Template' else (-.0001,2.0001)
                for n in [65536,131072]:
                    hp,hn=histogram(m.ravel(),gt.ravel(),n,bounds)
                    stats[ck,a][str(n)][0]+=hp;stats[ck,a][str(n)][1]+=hn
                y,x=np.unravel_index(np.argmax(m),m.shape)
                row=image_lookup[ds,im,a];row['peak_xy']=[int(x),int(y)];row['peak_in_gt']=bool(gt[y,x])
                topn=max(1,int(m.size*.01));selected=np.argpartition(m.ravel(),m.size-topn)[-topn:]
                row['top1_gt_fraction']=float(gt.ravel()[selected].mean())
                row['gt_peak']=float(m[gt].max()) if gt.any() else None
                if im in protocol['metrics']['pixel_exact_oracle']['test_images_by_dataset_class'][ds][cls]:
                    # Individual normal image AUROC undefined; aggregate exact normal+anomaly per class below.
                    tmp=out/'evaluation_oracle';tmp.mkdir(exist_ok=True)
                    np.savez(tmp/f'{ds}_{cls}_{asset["label"]}_{a}.npz',scores=m.ravel(),labels=gt.ravel())
        if i%40==0:print('EVALUATE',i+1,len(maps),flush=True)
    summary=[]
    for (ck,a),hists in stats.items():
        check()
        ds,cls=ck.split('/');rs=[r for r in image_rows if r['dataset']==ds and r['class_name']==cls and r['arm']==a]
        y=np.array([r['label'] for r in rs]);p=np.array([r['pred'] for r in rs]);ss=[r['score'] for r in rs]
        met=metrics(*hists['65536']);fine=metrics(*hists['131072'])
        diff=max(abs(met[k]-fine[k]) for k in ['pixel_auroc','pixel_ap'])
        assert diff<=.001,(ck,a,'sensitivity',diff)
        z0=np.load(out/'evaluation_oracle'/f'{ds}_{cls}_0_{a}.npz');z1=np.load(out/'evaluation_oracle'/f'{ds}_{cls}_1_{a}.npz')
        values=np.r_[z0['scores'],z1['scores']];labels=np.r_[z0['labels'],z1['labels']]
        hm=metrics(*histogram(values,labels,65536,(0,1) if a=='Template' else (-.0001,2.0001)))
        exact=dict(pixel_auroc=float(roc_auc_score(labels,values)),pixel_ap=float(average_precision_score(labels,values)))
        errors={k:abs(exact[k]-hm[k]) for k in exact};assert max(errors.values())<=.001,(ck,a,errors)
        oracle.append(dict(dataset=ds,class_name=cls,arm=a,exact=exact,histogram=hm,errors=errors,sensitivity_max=diff))
        fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum());normal=int((y==0).sum());anomaly=int(y.sum())
        summary.append(dict(dataset=ds,class_name=cls,arm=a,normal=normal,anomaly=anomaly,fp=fp,fn=fn,fpr=fp/normal,recall=1-fn/anomaly,image_auroc=float(roc_auc_score(y,ss)),**met))
    pairs=[]
    for sc in contract['scope']:
        ds,cls=sc['dataset'],sc['class_name']
        for comparator in ['AD_official','W_map_top1','LoFusion_K']:
            for im in sc['test']:
                a=image_lookup[ds,im,'CropFusion_K'];b=image_lookup[ds,im,comparator]
                if a['pred']==b['pred']:continue
                event=('rescued' if a['pred'] else 'lost') if a['label'] else ('new_fp' if a['pred'] else 'removed_fp')
                pairs.append(dict(dataset=ds,class_name=cls,image=im,comparator=comparator,event=event,
                                  candidate_peak_in_gt=a['peak_in_gt'],candidate_top1_gt_fraction=a['top1_gt_fraction'],
                                  comparator_peak_in_gt=b['peak_in_gt'],candidate_score=a['score'],candidate_threshold=a['threshold'],
                                  support='GT_PEAK' if a['peak_in_gt'] else ('GT_TOP1_ONLY' if a['top1_gt_fraction']>0 else 'NO_GT_TOP1'),
                                  caveat='GT-outside hotspot is not automatically background; requires visual attribution'))
    macros=[]
    for ds in ['visa','mvtec_ad']:
        for a in contract['arms']:
            rs=[r for r in summary if r['dataset']==ds and r['arm']==a]
            macros.append(dict(dataset=ds,arm=a,class_count=len(rs),scope='two-class pilot, not full benchmark',
                **{k:float(np.mean([r[k] for r in rs])) for k in ['image_auroc','pixel_auroc','pixel_ap','fpr','recall']},
                **{k:sum(r[k] for r in rs) for k in ['fp','fn','normal','anomaly']}))
    save(out/'evaluation.json',dict(status='PASS_FIXED_PIXEL_EVALUATOR',summary=summary,pilot_macro=macros,oracle=oracle,
          omitted='AUPRO and isolated efficiency NOT_RUN in bounded pilot',no_test_tuning=True))
    save(out/'image_evaluation.json',image_rows);save(out/'paired_changes.json',pairs)
    for p in (out/'evaluation_oracle').glob('*.npz'):p.unlink()
    (out/'evaluation_oracle').rmdir()
    save(out/'evaluation_seal.json',{p:sha(out/p) for p in ['evaluation.json','image_evaluation.json','paired_changes.json']})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--parent',type=Path,default=Path(__file__).resolve().parents[2]/'research/course/crop_fusion_v2');a=p.parse_args();evaluate(a.output,a.parent)
