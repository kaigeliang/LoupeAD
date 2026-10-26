"""Evaluate frozen PhotoMaxCal thresholds against the already exposed development matrix."""
import argparse, gzip, hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
CLASSES=('candle','capsules','cashew','chewinggum','fryum','pipe_fryum')
SEEDS=(17,29,43)
CONDITIONS=('clean','dim_070','bright_130','shift_12_m8')
ARMS=('clean_only','clean_dim_max','clean_bright_max','clean_dim_bright_max','paired_max_shuffled_ids')

def read(p):return json.loads(Path(p).read_text())
def gz(p):return json.load(gzip.open(p,'rt'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def threshold(v):
    a=np.asarray(v,dtype=np.float64)
    assert a.shape==(50,) and np.isfinite(a).all()
    return float(np.sort(a)[48])

def label(image):
    if '/Images/Normal/' in image:return 0
    if '/Images/Anomaly/' in image:return 1
    raise ValueError(f'Cannot derive frozen VisA test role from ID: {image}')

def bootstrap(primary, reps=2000, seed=20261027):
    """Pair image bootstrap within class, averaging reference seeds within each draw."""
    rng=np.random.default_rng(seed); draws=np.empty(reps,dtype=np.float64)
    for b in range(reps):
        class_effects=[]
        for cls in CLASSES:
            ids=primary[cls]['ids'];ix=rng.integers(0,len(ids),len(ids))
            seed_effects=[]
            for s in SEEDS:
                before=primary[cls]['by_seed'][s]['clean_only'][ix]
                after=primary[cls]['by_seed'][s]['clean_dim_bright_max'][ix]
                seed_effects.append(float(np.mean(after)-np.mean(before)))
            class_effects.append(float(np.mean(seed_effects)))
        draws[b]=float(np.mean(class_effects))
    return {'replicates':reps,'seed':seed,'lower_95':float(np.quantile(draws,.025)),'upper_95':float(np.quantile(draws,.975)),
            'median':float(np.quantile(draws,.5)),'unit':'image IDs within class; shared draw across seeds; six-class macro'}

def main(scores_dir, out_dir):
    scores_dir=Path(scores_dir);out_dir=Path(out_dir)
    receipt=read(scores_dir/'receipt.json')
    protocol=read(ROOT/'research/outputs/photomaxcal_v1/protocol.json')
    used_path=scores_dir/'protocol.json'
    protocol_used=read(used_path) if used_path.exists() else protocol
    preflight=read(ROOT/'research/outputs/photomaxcal_v1/preflight.json')
    assert sha(ROOT/'research/outputs/photomaxcal_v1/preflight.json')==protocol['preflight']['receipt_sha256']
    assert sha(ROOT/'research/outputs/course_p3_af_v1/scores.json.gz')==preflight['input_sha256']['research/outputs/course_p3_af_v1/scores.json.gz']
    assert sha(ROOT/'scripts/photomaxcal/analyze.py')==protocol['source_code_sha256']['analyze.py']
    assert receipt['protocol_sha256']==(sha(used_path) if used_path.exists() else sha(ROOT/'research/outputs/photomaxcal_v1/protocol.json'))
    for field in ('version','scope','threshold','arms','primary','guards','forward_budget','parity_subset','preflight'):
        assert protocol_used[field]==protocol[field],('scientific protocol drift',field)
    assert receipt['runner_sha256']==protocol_used['source_code_sha256']['produce.py']
    assert receipt['status']=='NORMAL_THRESHOLD_SCORES_SEALED'
    assert receipt['forwards']=={'DINO':618,'AC':618} and 0 < receipt['new_dino_bank_forwards'] <= 576
    assert receipt['parity_rows']==54 and receipt['parity_max_abs_error']<=1e-6
    for name,digest in receipt['artifacts'].items():assert sha(scores_dir/name)==digest,(name,'receipt hash')
    bank_receipt=read(scores_dir/'banks_complete.json')
    bank_check=read(scores_dir/'bank_hash_verification_parsed.json')
    assert bank_receipt['status']=='COMPLETE' and bank_receipt['bank_forward_count']==receipt['new_dino_bank_forwards']
    assert bank_check['status']=='PASS_BANK_HASH_RECHECK' and bank_check['bank_count']==18
    assert {x['key']:x['sha256'] for x in bank_check['banks']}==bank_receipt['bank_sha256']
    new=read(scores_dir/'scores.json');old=gz(ROOT/'research/outputs/course_p3_af_v1/scores.json.gz')
    params=read(ROOT/'research/outputs/course_p3_af_v1/thresholds.json')
    split=read(ROOT/'research/outputs/course_p3_af_v1/execution_protocol.json')['normal_groups']
    assert len(new)==1854
    nidx={(r['class_name'],r['seed'],r['image'],r['condition']):float(r['E_mean']) for r in new}
    assert len(nidx)==len(new)
    oldidx={(r['class_name'],r['seed'],r['image'],r['condition']):r for r in old}
    # Exact source threshold identity check; no threshold IDs or arms may be selected from test outcomes.
    tau={}; cal={}; shuffled={}
    for cls in CLASSES:
        ids=split[cls]['normal_threshold'];assert len(ids)==50
        ordered=sorted(ids,key=lambda x:hashlib.sha256(('photomaxcal-v1-shuffle|'+cls+'|'+x).encode()).hexdigest())
        shifted={image:ordered[(i+1)%len(ordered)] for i,image in enumerate(ordered)}
        shuffled[cls]=shifted
        for seed in SEEDS:
            vals={image:float(oldidx[cls,seed,image,'clean']['scores']['E_mean']) for image in ids}
            # Old threshold artifact must reproduce its exact clean-only rank-49 value.
            assert threshold(list(vals.values()))==float(params[cls][str(seed)]['E_mean']), (cls,seed,'legacy clean threshold parity')
            by_arm={'clean_only':[],'clean_dim_max':[],'clean_bright_max':[],'clean_dim_bright_max':[],'paired_max_shuffled_ids':[]}
            for image in ids:
                d=nidx[cls,seed,image,'dim_070'];b=nidx[cls,seed,image,'bright_130'];c=vals[image]
                by_arm['clean_only'].append(c)
                by_arm['clean_dim_max'].append(max(c,d))
                by_arm['clean_bright_max'].append(max(c,b))
                by_arm['clean_dim_bright_max'].append(max(c,d,b))
                source=shifted[image]
                ds=nidx[cls,seed,source,'dim_070'];bs=nidx[cls,seed,source,'bright_130']
                by_arm['paired_max_shuffled_ids'].append(max(c,ds,bs))
            cal[cls,seed]=by_arm
            for arm in ARMS:tau[cls,seed,arm]=threshold(by_arm[arm])
    # Establish one identical image-ID test cohort across conditions for every class/seed.
    test={}
    for cls in CLASSES:
        for seed in SEEDS:
            blocks={}
            for cond in CONDITIONS:
                rows=[r for r in old if r['class_name']==cls and r['seed']==seed and r['role']=='test' and r['condition']==cond]
                blocks[cond]={r['image']:r for r in rows}
            ids=set(blocks['clean'])
            assert ids and all(set(blocks[c])==ids for c in CONDITIONS),(cls,seed,'test IDs vary by condition')
            for image in ids:label(image)
            test[cls,seed]=blocks
    rows=[];primary={c:{'ids':None,'by_seed':{}} for c in CLASSES}
    for cls in CLASSES:
        for seed in SEEDS:
            ids=sorted(test[cls,seed]['bright_130'])
            normal_ids=[i for i in ids if label(i)==0]
            if primary[cls]['ids'] is None:primary[cls]['ids']=normal_ids
            else:assert primary[cls]['ids']==normal_ids
            primary[cls]['by_seed'][seed]={}
            for arm in ARMS:
                for cond in CONDITIONS:
                    scorefield='E_mean'
                    tau_arm=float(params[cls][str(seed)]['E_mean']) if arm=='clean_only' else tau[cls,seed,arm]
                    y=np.array([label(i) for i in ids],dtype=bool)
                    v=np.array([float(test[cls,seed][cond][i]['scores'][scorefield]) for i in ids])
                    pred=v>tau_arm
                    tp=int(np.sum(pred&y));fp=int(np.sum(pred&~y));fn=int(np.sum(~pred&y));tn=int(np.sum(~pred&~y))
                    rows.append(dict(class_name=cls,seed=seed,condition=cond,arm=arm,threshold=tau_arm,
                        n_normal=tn+fp,n_anomaly=tp+fn,TN=tn,FP=fp,FN=fn,TP=tp,
                        FPR=fp/(tn+fp) if tn+fp else None,recall=tp/(tp+fn) if tp+fn else None))
                    if cond=='bright_130':
                        # Paired per-normal decisions are the primary bootstrap input.
                        primary[cls]['by_seed'][seed][arm]=np.array([
                            float(test[cls,seed][cond][i]['scores'][scorefield])>tau_arm for i in normal_ids],dtype=float)
    primary_ci=bootstrap(primary)
    def metric(arm,condition,field):
        return float(np.mean([np.mean([r[field] for r in rows if r['class_name']==c and r['seed']==s and r['arm']==arm and r['condition']==condition]) for c in CLASSES for s in SEEDS]))
    base=metric('clean_only','bright_130','FPR');candidate=metric('clean_dim_bright_max','bright_130','FPR')
    delta_pp=100*(candidate-base)
    clean_recall_loss=100*(metric('clean_dim_bright_max','clean','recall')-metric('clean_only','clean','recall'))
    max_recall_loss=max(100*(next(r['recall'] for r in rows if r['class_name']==c and r['seed']==s and r['condition']==cond and r['arm']=='clean_dim_bright_max')-
                              next(r['recall'] for r in rows if r['class_name']==c and r['seed']==s and r['condition']==cond and r['arm']=='clean_only'))
                        for c in CLASSES for s in SEEDS for cond in CONDITIONS)
    max_fpr_increase=max(100*(metric('clean_dim_bright_max',cond,'FPR')-metric('clean_only',cond,'FPR')) for cond in CONDITIONS)
    primary_ci['effect_delta_pp']=delta_pp
    gates={'primary_point_at_most_minus_1pp':delta_pp<=-1.0,'primary_ci_upper_below_zero':primary_ci['upper_95']*100<0,
        'clean_macro_recall_loss_at_most_1pp':clean_recall_loss>=-1.0,
        'per_class_seed_condition_recall_loss_at_most_2pp':max_recall_loss>=-2.0,
        'any_condition_macro_fpr_increase_at_most_2pp':max_fpr_increase<=2.0}
    gates['screen_status']='SCREEN_SUPPORTS_CANDIDATE' if all(gates.values()) else 'NO_GO_OR_INCONCLUSIVE'
    primary_ci['upper_95_pp']=primary_ci['upper_95']*100;primary_ci['lower_95_pp']=primary_ci['lower_95']*100
    summary={'status':'DEVELOPMENT_SCREEN_COMPLETE','primary':primary_ci,'gates':gates,
        'macro_bright_fpr_clean_only':base,'macro_bright_fpr_primary':candidate,'delta_pp':delta_pp,
        'clean_macro_recall_delta_pp':clean_recall_loss,'worst_class_seed_condition_recall_delta_pp':max_recall_loss,
        'worst_condition_macro_fpr_delta_pp':max_fpr_increase,'bootstrap_unit':'image IDs; unknown source groups; seed is not treated as independent sample',
        'maps_and_ranking':'unchanged by threshold-only intervention; no improvement claim',
        'small_component_joint_protection':'NOT_ASSESSED: per-image map-hit intersections unavailable',
        'limitations':['All VisA evidence is previously exposed development evidence.','Synthetic photometric transforms are not real acquisition shifts.']}
    out_dir.mkdir(parents=True,exist_ok=True)
    (out_dir/'metrics.csv').write_text('class_name,seed,condition,arm,threshold,n_normal,n_anomaly,TN,FP,FN,TP,FPR,recall\n'+'\n'.join(','.join(str(r[k]) for k in ('class_name','seed','condition','arm','threshold','n_normal','n_anomaly','TN','FP','FN','TP','FPR','recall')) for r in rows)+'\n')
    (out_dir/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scores-dir',type=Path,required=True);a.add_argument('--output-dir',type=Path,required=True)
    q=a.parse_args();main(q.scores_dir,q.output_dir)
