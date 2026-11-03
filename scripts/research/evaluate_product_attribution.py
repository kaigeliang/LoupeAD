#!/usr/bin/env python3
"""Read labels only after all scores, masks, gradients and thresholds are sealed."""
import argparse
import csv
from pathlib import Path
import numpy as np
from product_attributed_rescue import ARMS,read,save,sha,require,build_maps


def evaluate(protocol,run):
    p=read(protocol);seal=read(run/'prediction_seal.json')
    require(p['status']=='FROZEN' and p['arms']==ARMS and seal['status']=='SEALED_BEFORE_LABEL_EVALUATION','frozen sealed state')
    require(read(run/'qualification.json')['status']=='PASS','qualification pass')
    require(seal['counts']==dict(forward=p['planned_forward'],backward=p['planned_backward']),'planned operations')
    require(sha(run/'operations.jsonl')==seal['operations_sha256'],'ledger seal')
    import json
    ledger=[json.loads(line) for line in (run/'operations.jsonl').read_text().splitlines()]
    require({k:sum(r['kind']==k for r in ledger) for k in ['forward','backward']}==seal['counts'],'ledger counts')
    require(sha(protocol)==seal['protocol_sha256'] and sha(__file__)==p['evaluator_sha256'],'protocol/code')
    require(sha(Path(__file__).with_name('product_attributed_rescue.py'))==seal['runner_sha256']==p['runner_sha256'],'producer')
    require(seal['GT_decodes']==0 and seal['training_updates']==0,'no producer GT/training')
    for f in ['predictions','thresholds','support_rules','qualification']:
        require(sha(run/(f+'.json'))==seal[f+'_sha256'],'seal '+f)
    pred=read(run/'predictions.json');thresholds=read(run/'thresholds.json')
    parent=Path(p['source_run']);spatial=Path(p['spatial_run'])
    require(sha(parent/'predictions/manifest.json')==p['parent_sha256']['predictions/manifest.json'],'metadata')
    meta={(r['id'],r['seed']):r for r in read(parent/'predictions/manifest.json')}
    require(len(pred)==504 and {(r['id'],r['seed']) for r in pred}==set(meta),'full cohort')
    for r in pred:
        require(sha(run/r['file'])==r['sha256'] and sha(run/r['gradient_file'])==r['gradient_sha256'],'all map/gradient hashes before GT')
    require(sha(spatial/'receipt.json')==p['spatial_receipt_sha256'],'spatial receipt')
    sr=read(spatial/'receipt.json'); lookup={(x['class_name'],x['seed']):x for x in thresholds}
    out=run/'evaluation';out.mkdir();rows=[];changes=[]
    for r in pred:
        if r['role']!='query':continue
        m=meta[r['id'],r['seed']];y=int(m['label']);tau=lookup[r['class_name'],r['seed']]
        key=m['class_name']+('_A_' if y else '_N_')+Path(m['image']).stem
        gf=spatial/'arrays'/(key+'.npz');require(sha(gf)==sr['output_sha256']['arrays/'+key+'.npz'],'GT grid identity')
        with np.load(gf) as z:frac=z['gt_fraction_'+str(r['seed'])].ravel()
        if not y:require(not np.any(frac),'normal zero GT')
        with np.load(run/r['file']) as z:maps=z['maps'];keep=z['keep'];mask=z['mask'];indices=z['indices']
        with np.load(run/r['gradient_file']) as z:mass=z['mass']
        replay,_=build_maps(maps[0],mask,indices,mass)
        require(np.max(abs(replay-maps))<1e-12,'exact saved mass/map replay')
        base=r['official_score']>tau['official']
        for j,arm in enumerate(['official']+ARMS):
            if j==0:
                score=r['official_score'];threshold=tau['official'];firing=np.array([],int);trigger=base;witness=-1
            else:
                a=maps[j-1].ravel();score=float(a.max());threshold=tau['rescue'][arm]
                require(score==r['scores'][j-1] and not np.any(a[~keep]),'score and keep')
                firing=np.flatnonzero(a>threshold);trigger=bool(len(firing));witness=int(a.argmax())
            hit=bool(np.any(frac[firing]>0));alarm=bool(base or trigger);changed=bool(alarm and not base)
            row=dict(id=r['id'],class_name=r['class_name'],seed=r['seed'],label=y,arm=arm,
                score=score,threshold=threshold,baseline_alarm=bool(base),alarm=alarm,changed=changed,
                GT_supported=hit,GT_firing_count=int(np.sum(frac[firing]>0)),firing_count=len(firing),witness=witness)
            rows.append(row)
            if changed:changes.append(dict(**row,firing_indices=firing.tolist(),map_file=r['file']))
    with (out/'per_image.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(out/'changes.json',changes)
    summary=[];groups=[]
    for arm in ['official']+ARMS:
        rr=[r for r in rows if r['arm']==arm]
        summary.append(dict(arm=arm,FN=sum(r['label'] and not r['alarm'] for r in rr),
            FP=sum(not r['label'] and r['alarm'] for r in rr),
            rescued_FN=sum(r['changed'] and r['label'] for r in rr),new_FP=sum(r['changed'] and not r['label'] for r in rr),
            GT_supported_rescues=sum(r['changed'] and r['label'] and r['GT_supported'] for r in rr),
            non_GT_rescues=sum(r['changed'] and r['label'] and not r['GT_supported'] for r in rr)))
        for cls in p['classes']:
            for seed in p['seeds']:
                sub=[r for r in rr if r['class_name']==cls and r['seed']==seed]
                groups.append(dict(arm=arm,class_name=cls,seed=seed,FN=sum(r['label'] and not r['alarm'] for r in sub),FP=sum(not r['label'] and r['alarm'] for r in sub)))
    ss={r['arm']:r for r in summary};c=ss['product_gradient']
    empirical=c['new_FP']==0 and c['GT_supported_rescues']>ss['raw_two_layer']['GT_supported_rescues']
    mechanism=empirical and all(c['GT_supported_rescues']>ss[a]['GT_supported_rescues'] for a in ['location_full','location_top2','shifted_gradient','gradient_magnitude'])
    raw={(r['id'],r['seed']):r for r in rows if r['arm']=='raw_two_layer'}
    paired=[]
    for r in rows:
        if r['arm']!='product_gradient':continue
        old=raw[r['id'],r['seed']]
        if (r['alarm'],r['GT_supported'])!=(old['alarm'],old['GT_supported']):
            paired.append(dict(id=r['id'],seed=r['seed'],label=r['label'],old=old,new=r))
    save(out/'paired_vs_raw.json',paired)
    normals={r['id'] for r in rows if not r['label']};anomalies={r['id'] for r in rows if r['label']}
    require(len(normals)==len(anomalies)==64,'all normal and anomaly queries')
    save(out/'summary.json',dict(status='EMPIRICAL_PASS_REQUIRES_CONFIRMATION' if mechanism else 'NO_GO_FIXED_RECIPE',
        arms=summary,groups=groups,primary_pass=empirical,mechanism_supported=mechanism,
        unique_normal_images=64,unique_anomaly_images=64,normal_judgments=192,anomaly_judgments=192,
        limitations=['historically exposed development, no untouched confirmation','3 seeds repeat the same source images',
        'gradient mass is local sensitivity, not causality or defect semantics','GT patch intersection is only spatial support',
        'official dense maps unchanged; no segmentation improvement claimed']))
    save(out/'receipt.json',dict(status='COMPLETE',protocol_sha256=sha(protocol),producer_seal_sha256=sha(run/'prediction_seal.json'),evaluator_sha256=sha(__file__),output_sha256={f.name:sha(f) for f in out.iterdir() if f.is_file()}))
    print(summary,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--protocol',type=Path,required=True);a.add_argument('--run',type=Path,required=True)
    args=a.parse_args();evaluate(args.protocol,args.run)
