"""Post-seal evaluation, all normal sources retained; no model execution."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from run import ARMS, CONDITIONS, sha, write, upsample


def counts(rows, field='alert'):
    normals=[r for r in rows if r['label']==0];anomalies=[r for r in rows if r['label']==1]
    fp=sum(bool(r[field]) for r in normals);fn=sum(not bool(r[field]) for r in anomalies)
    return {'normal_n':len(normals),'anomaly_n':len(anomalies),'FP':fp,'FN':fn,
            'FPR':fp/len(normals) if normals else None,'FNR':fn/len(anomalies) if anomalies else None}


def transformed_gt(root, sample, condition):
    original=cv2.imread(str(root/sample['mask']),cv2.IMREAD_GRAYSCALE)
    assert original is not None
    assert list(original.shape)==sample['native_hw']
    # Area>0 union preserves tiny GT under the fixed 256 evaluation grid.
    gt=(cv2.resize((original>0).astype(np.float32),(256,256),interpolation=cv2.INTER_AREA)>0).astype(np.uint8)
    valid=np.ones((256,256),dtype=np.uint8)
    if condition in ['rot_p12','rot_m12','combined']:
        angle=-12 if condition=='rot_m12' else 12
        matrix=cv2.getRotationMatrix2D((127.5,127.5),angle,1)
        gt=cv2.warpAffine(gt,matrix,(256,256),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
        valid=cv2.warpAffine(valid,matrix,(256,256),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)
    return gt.astype(bool),valid.astype(bool)


def bootstrap(rows,control,field='alert'):
    # Unit=source; all six conditions kept in one cluster. Class/label stratified.
    index={(r['arm'],r['id'],r['condition']):r for r in rows}
    source={r['id']:(r['class_name'],r['label']) for r in rows}
    strata=defaultdict(list)
    for sid,(cls,label) in source.items():
        delta=sum(int(index['rtc',sid,c][field])-int(index[control,sid,c][field]) for c in CONDITIONS[1:])
        if label:delta=-delta
        strata[cls,label].append(delta/6)
    rng=np.random.default_rng(11204);result={}
    for label,key in [(0,'FPR'),(1,'FNR')]:
        groups=[np.array(v) for (cls,y),v in sorted(strata.items()) if y==label]
        distributions=[]
        for group in groups:
            distributions.append(group[rng.integers(0,len(group),(2000,len(group)))].mean(1))
        d=np.mean(distributions,axis=0)
        result[key]={'delta':float(np.mean([g.mean() for g in groups])),
                     'source_paired_95ci':np.quantile(d,[.025,.975]).tolist()}
    return result


def evaluate(args):
    root=Path(args.out);seal=json.loads((root/'prediction_seal.json').read_text())
    assert seal['status']=='SEALED_PRE_GT' and seal['gt_decodes']==0
    assert sha(root/'contract.json')==seal['contract_sha256']
    contract=json.loads((root/'contract.json').read_text())
    for rel,h in contract['files'].items():assert sha(root/rel)==h,rel
    assert sha(root/'manifest.json')==seal['manifest_sha256']
    for rel,h in seal['files'].items():assert sha(root/rel)==h,rel
    manifest=json.loads((root/'manifest.json').read_text());samples={r['id']:r for r in manifest['samples']}
    rows=json.loads((root/'predictions.json').read_text())
    assert len(rows)==4*128*7
    index={(r['arm'],r['id'],r['condition']):r for r in rows};assert len(index)==len(rows)
    query={r['id'] for r in manifest['samples'] if r['role']=='query'}
    assert set(index)=={(a,s,c) for a in ARMS for s in query for c in CONDITIONS}
    for r in rows:
        assert r['class_name']==samples[r['id']]['class_name'] and r['label']==samples[r['id']]['label']
        assert r['alert']==(r['score']>r['threshold'])
    # Reconstruct calibration before labels/GT are used for evaluation.
    for cls in ['capsules','cashew']:
        cal_ids=[r['id'] for r in manifest['samples'] if r['class_name']==cls and r['role']=='cal']
        for arm in ARMS:
            directory=root/cls/arm/'predictions'
            calibration=json.loads((directory/'calibration.json').read_text())
            cache=np.load(directory/'calibration_inputs.npz')
            assert cache['cal_ids'].tolist()==cal_ids
            assert cache['norm_ids'].tolist()==manifest['map_norm'][cls]
            cal=torch.from_numpy(cache['cal_raw']);norm=torch.from_numpy(cache['norm_raw'])
            assert cal.shape==(20,2,56,56) and norm.shape==(8,2,56,56)
            q=torch.stack([torch.quantile(norm[:,j],torch.tensor([.90,.995])) for j in range(2)])
            assert np.allclose(q.numpy(),calibration['quantiles'],rtol=1e-6,atol=1e-7)
            maps=upsample(.1*(cal-q[:,0][None,:,None,None])/(q[:,1]-q[:,0])[None,:,None,None])
            scores=maps.mean(1).flatten(1).max(1).values.numpy()
            scores_st=maps[:,0].flatten(1).max(1).values.numpy()
            assert np.allclose(scores,[calibration['cal_scores'][i] for i in cal_ids],rtol=1e-6,atol=1e-7)
            assert np.isclose(np.quantile(scores,.95),calibration['threshold'],rtol=1e-6,atol=1e-7)
            assert np.isclose(np.quantile(scores_st,.95),calibration['structural_threshold'],rtol=1e-6,atol=1e-7)
            checkpoint_hash=sha(root/cls/arm/'final.pt')
            for r in rows:
                if r['class_name']==cls and r['arm']==arm:
                    assert r['threshold']==calibration['threshold']
                    assert r['checkpoint_sha256']==checkpoint_hash
                    assert r['structural_alert']==(r['structural_score']>calibration['structural_threshold'])
    # Byte identity of every mask is checked before the first pixel decode.
    for r in manifest['samples']:
        if r['mask']:assert sha(Path(args.data)/r['mask'])==r['mask_sha256']
    metrics={}
    for arm in ARMS:
        metrics[arm]={}
        for cls in ['pooled','capsules','cashew']:
            metrics[arm][cls]={}
            for condition in CONDITIONS+['perturbed']:
                part=[r for r in rows if r['arm']==arm and (cls=='pooled' or r['class_name']==cls)
                      and (r['condition']!='clean' if condition=='perturbed' else r['condition']==condition)]
                metrics[arm][cls][condition]={'total':counts(part),'structural':counts(part,'structural_alert')}
    worst={}
    for arm in ARMS:
        by_source=defaultdict(list)
        for r in rows:
            if r['arm']==arm:by_source[r['id']].append(r)
        worst[arm]={'normal_any_FP':sum(any(r['alert'] for r in rr) for rr in by_source.values() if rr[0]['label']==0),
                    'anomaly_any_FN':sum(any(not r['alert'] for r in rr) for rr in by_source.values() if rr[0]['label']==1)}
    gt_cache={};changes=[];gates=[]
    for control in ARMS[:-1]:
        for cls in ['pooled','capsules','cashew']:
            for c in CONDITIONS+['perturbed']:
                a=metrics['rtc'][cls][c]['total'];b=metrics[control][cls][c]['total']
                for measure in ['FP','FN']:
                    strict=(cls=='pooled' and c=='perturbed' and measure=='FP')
                    ok=a[measure]<b[measure] if strict else a[measure]<=b[measure]
                    gates.append({'control':control,'class_name':cls,'condition':c,'measure':measure,
                                  'rtc':a[measure],'control_value':b[measure],'strict':strict,'pass':ok})
        for r in rows:
            if r['arm']!='rtc':continue
            other=index[control,r['id'],r['condition']]
            if r['alert']==other['alert']:continue
            kind=('rescue' if r['alert'] else 'new_FN') if r['label'] else ('new_FP' if r['alert'] else 'removed_FP')
            item={'control':control,'kind':kind,'id':r['id'],'class_name':r['class_name'],
                  'condition':r['condition'],'rtc_score':r['score'],'rtc_threshold':r['threshold'],
                  'control_score':other['score'],'control_threshold':other['threshold'],
                  'rtc_map':r['map_file'],'control_map':other['map_file']}
            if r['label']:
                key=(r['id'],r['condition'])
                if key not in gt_cache:gt_cache[key]=transformed_gt(Path(args.data),samples[r['id']],r['condition'])
                gt,valid=gt_cache[key]
                item['GT_pixels_after_transform']=int(gt.sum())
                for name,rr in [('rtc',r),('control',other)]:
                    m=np.load(root/rr['map_file'])['maps'].mean(0)
                    peak=np.unravel_index(m.argmax(),m.shape)
                    item[name+'_GT_peak']=float(m[gt].max()) if gt.any() else None
                    item[name+'_GT_above_threshold']=bool(np.any(m[gt]>rr['threshold']))
                    item[name+'_peak_in_GT']=bool(gt[peak]);item[name+'_peak_in_valid']=bool(valid[peak])
                if kind=='rescue':
                    item['support']=('GT_TRANSFORM_EMPTY_UNASSESSABLE' if not gt.any() else
                                     'GT_SUPPORTED' if item['rtc_GT_above_threshold'] else 'NO_GT_SUPPORT')
                    # GT outside != background. Semantic object/background is a separate visual audit.
                    item['background_status']='NOT_DETERMINED_BY_GT_COMPLEMENT'
            changes.append(item)
    mechanism={}
    for arm in ARMS:
        mechanism[arm]={}
        for label in [0,1]:
            for c in ['dim','bright','blur']:
                part=[r for r in rows if r['arm']==arm and r['label']==label and r['condition']==c]
                mechanism[arm][f'{label}/{c}']={k:float(np.mean([r[k] for r in part])) for k in
                    ['teacher_delta_mse','student_delta_mse','residual_delta_mse','delta_dot']}
                for r in part:
                    expected=r['teacher_delta_mse']+r['student_delta_mse']-2*r['delta_dot']
                    assert np.isclose(expected,r['residual_delta_mse'],rtol=1e-4,atol=1e-6)
    result={'status':'COMPLETE','scientific_decision':'PILOT_GO' if all(g['pass'] for g in gates) else 'NO_GO_FIXED_RECIPE',
            'metrics':metrics,'worst_source':worst,'gates':gates,'failed_gates':[g for g in gates if not g['pass']],
            'bootstrap':{a:bootstrap(rows,a) for a in ARMS[:-1]},'mechanism':mechanism,
            'gt_decode_pairs':len(gt_cache),'scope':'historically exposed K4+V8+cal20; one seed; short training',
            'prediction_seal_sha256':sha(root/'prediction_seal.json')}
    write(root/'evaluation'/'summary.json',result);write(root/'evaluation'/'changes.json',changes)
    print(json.dumps({'decision':result['scientific_decision'],'failed_gates':len(result['failed_gates']),
                      'perturbed':{a:metrics[a]['pooled']['perturbed']['total'] for a in ARMS}}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--data',required=True)
    evaluate(p.parse_args())
