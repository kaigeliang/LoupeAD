"""Analyze the sealed registered-backbone development replacement screen."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from common import ROOT,OUT,save_json,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
    protocol_path=ROOT/'research/outputs/register_backbone_screen_v1/protocol.json';protocol=json.loads(protocol_path.read_text())
    if sha256(__file__)!=protocol['analyzer_sha256']:raise ValueError('ANALYZER_HASH_MISMATCH')
    for path,h in protocol['input_sha256'].items():
        if sha256(ROOT/path)!=h:raise ValueError('INPUT_HASH_MISMATCH')
    cfg=json.loads((run/'run_config.json').read_text()); seal=json.loads((run/'scoring_seal.json').read_text()); done=json.loads((run/'completion.json').read_text())
    if cfg['protocol_sha256']!=sha256(protocol_path) or seal['scores_sha256']!=sha256(run/'scores.json') or done['forward_images']!=824 or done['score_rows']!=2016 or done['mask_checks']!=224 or not seal['development_gt_mask_files_hashed_during_preflight'] or seal['development_gt_masks_decoded_or_used_in_scoring']: raise ValueError('INCOMPLETE_OR_UNSEALED_RUN')
    rows=json.loads((run/'scores.json').read_text()); baseline=json.loads((ROOT/protocol['baseline_scores_path']).read_text())
    def key(r):return r['class_name'],r['seed'],r['role'],r['image'],r['k']
    a={key(r):r['score'] for r in rows if r['arm']=='global_1nn'}; b={key(r):r['score'] for r in baseline if r['arm']=='global_1nn' and r['k']==4}
    if len(a)!=672 or a.keys()!=b.keys() or max(abs(a[k]-b[k]) for k in a)>1e-12:raise ValueError('BASELINE_REPLAY_FAIL')
    selection=json.loads((OUT/'selection_manifest.json').read_text()); labels={r['image']:int(r['label']=='anomaly') for r in selection['samples']}
    grouped=collections.defaultdict(list)
    for r in rows:grouped[(r['class_name'],r['seed'],r['arm'])].append(r)
    metrics=[]
    for (cls,seed,arm),items in sorted(grouped.items()):
        cal=sorted(r['score'] for r in items if r['role']=='calibration');dev=[r for r in items if r['role']=='development_query']
        if len(cal)!=32 or len(dev)!=24:raise ValueError('GROUP_COUNT_MISMATCH')
        y=np.asarray([labels[r['image']] for r in dev]);score=np.asarray([r['score'] for r in dev]);tau=cal[-1];pred=score>tau
        metrics.append({'class':cls,'seed':seed,'arm':arm,'auroc':float(roc_auc_score(y,score)), 'ap':float(average_precision_score(y,score)),
                        'fpr':float(pred[y==0].mean()),'fnr':float((~pred[y==1]).mean()),'threshold':float(tau)})
    previous=json.loads((ROOT/protocol['baseline_patch_metrics_path']).read_text())
    prev={(r['class'],r['seed'],r['image']):r for r in previous if r['k']==4 and r['status']=='OK'}
    if len(prev)!=144:raise ValueError('BASELINE_PATCH_GROUP_COUNT')
    patches=[]
    for row in selection['samples']:
        if row['role']!='development_query' or row['label']!='anomaly':continue
        token=hashlib.sha256(row['image'].encode()).hexdigest()[:16];gt=np.load(run/f'gt_{token}.npz')['occupancy'].ravel()>0
        for seed in cfg['config']['reference_seeds']:
            maps=np.load(run/row['class_name']/f'seed{seed}'/'k4'/f'{token}.npz')
            if len(gt)!=len(maps['register_shared_mask']) or not gt.any() or gt.all():raise ValueError('GT_GRID_UNIDENTIFIABLE')
            old=prev[(row['class_name'],seed,row['image'])]
            if int(gt.sum())!=old['positive_cells']:raise ValueError('GT_POSITIVE_COUNT_MISMATCH')
            record={'image':row['image'],'class':row['class_name'],'seed':seed,'status':'OK',
                    'positive_cells':int(gt.sum()),'global_1nn_ap':old['global_1nn_ap']}
            for arm in ('register_shared_mask','register_native_mask'):record[arm+'_ap']=float(average_precision_score(gt,maps[arm]))
            patches.append(record)
    cls_result={}
    for cls in cfg['config']['classes']:
        m=[r for r in metrics if r['class']==cls];v=[r for r in patches if r['class']==cls]
        avg=lambda arm,k:float(np.mean([r[k] for r in m if r['arm']==arm]))
        cls_result[cls]={'auroc_shared_minus_base':avg('register_shared_mask','auroc')-avg('global_1nn','auroc'),
            'ap_shared_minus_base':avg('register_shared_mask','ap')-avg('global_1nn','ap'),
            'fpr_shared_minus_base':avg('register_shared_mask','fpr')-avg('global_1nn','fpr'),
            'fnr_shared_minus_base':avg('register_shared_mask','fnr')-avg('global_1nn','fnr'),
            'grid_ap_shared_minus_base':float(np.mean([r['register_shared_mask_ap']-r['global_1nn_ap'] for r in v])),
            'auroc_native_minus_shared':avg('register_native_mask','auroc')-avg('register_shared_mask','auroc'),
            'grid_ap_native_minus_shared':float(np.mean([r['register_native_mask_ap']-r['register_shared_mask_ap'] for r in v]))}
    vs=list(cls_result.values());d_fp=sum(x['fpr_shared_minus_base']*12 for x in vs);d_fn=sum(x['fnr_shared_minus_base']*12 for x in vs)
    qualifies=(len(patches)==144 and sum(x['auroc_shared_minus_base']>=.02 for x in vs)>=3 and min(x['auroc_shared_minus_base'] for x in vs)>=-.02
               and np.mean([x['grid_ap_shared_minus_base'] for x in vs])>=.01 and min(x['grid_ap_shared_minus_base'] for x in vs)>=-.02
               and d_fn<=-3 and d_fp<=1 and max(x['fpr_shared_minus_base']*12 for x in vs)<=1)
    output={'status':'SCREEN_QUALIFIED_FOR_FURTHER_STUDY' if qualifies else 'SCREEN_CRITERIA_NOT_MET','class_deltas':cls_result,
            'mean_delta_fp_per_48':d_fp,'mean_delta_fn_per_48':d_fn,'baseline_score_rows':len(a),
            'scope':'Exposed development only; pretrained checkpoints differ beyond register tokens. Shared mask is computed from original model; diagnostic native mask is not used to rescue the primary gate. Baseline scores and grid AP reused from an earlier hashed run; no independent confirmation, pixel AP or causal register claim.'}
    save_json(run/'analysis/metrics.json',metrics);save_json(run/'analysis/patch_metrics.json',patches);save_json(run/'analysis/summary.json',output)
    print(json.dumps(output,indent=2))

if __name__=='__main__':main()
