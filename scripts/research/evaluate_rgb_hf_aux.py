"""Full CPU evaluation of sealed auxiliary fusion, including all protections.

No scoring rule or threshold fitting occurs here. Original-image bootstrap
weights are shared across all three seeds and four conditions.
"""
import argparse,collections,csv,gzip,hashlib,json
from pathlib import Path
import numpy as np

ARMS=('HF','WEAK_FULL','GLOBAL_FULL','WEAK_CTX','WEAK_SHUFFLED','WEAK_ZERO')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def csvread(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return list(csv.DictReader(f))
def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']
def save(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
def csvsave(p,rr):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)

def ranking(y,s):
    y=np.asarray(y,dtype=float);s=np.asarray(s,dtype=float)
    assert np.any(y==0) and np.any(y==1)
    order=np.argsort(-s,kind='stable');y=y[order];s=s[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp=np.cumsum(y)[ends];fp=np.cumsum(1-y)[ends]
    t=np.r_[0,tp/tp[-1]];f=np.r_[0,fp/fp[-1]]
    auc=float(np.sum(np.diff(f)*(t[1:]+t[:-1])/2))
    ap=float(np.sum(np.diff(np.r_[0,tp])/tp[-1]*(tp/(tp+fp))))
    return auc,ap

def run(repo,stage,out):
    assert not out.exists();prediction=stage/'prediction';receipt=read(prediction/'receipt.json')
    assert receipt['protocol_sha256']==sha(stage/'protocol.json')
    assert receipt['source_sha256']==sha(repo/'scripts/research/run_rgb_hf_aux.py')
    for n,h in receipt['artifacts'].items():assert sha(prediction/n)==h,n
    normal=read(prediction/'normal_fit_calibration.json');records=[]
    with gzip.open(prediction/'predictions.jsonl.gz','rt') as f:
        for line in f:records.append(json.loads(line))
    assert len(records)==11520 and len({key(r) for r in records})==11520
    oldroot=repo/'research/outputs/multiscale_region_v1'
    meta={key(r):r for r in csvread(oldroot/'results/paired_images.csv.gz')}
    context=read(oldroot/'lost_local_hits/context_checks.json')
    for n,h in context['input_sha256'].items():assert sha(repo/n)==h,n
    ext=repo/'research/outputs/local_response_diagnosis_v1/map_extract'
    assert sha(ext/'matches.json.gz')==read(ext/'receipt.json')['output_sha256']['matches.json.gz']
    matches={key(r):r for r in read(ext/'matches.json.gz')}
    lost15={key(r) for r in read(oldroot/'lost_local_hits/analysis/cases.json')}
    assert len(lost15)==15
    cells=collections.defaultdict(list);changes=[];component_changes=[];decision_audits=0
    for r in records:
        k=key(r);m=meta[k];y=int(m['label']);r['label']=y;r['small']=m['has_small']=='True';r['only_small']=m['only_small']=='True'
        r['small_hits']=int(m['small_local_hits']);baseline=json.loads(m['decisions'])['HF'];assert r['decisions']['HF']==baseline
        g=normal[f'{k[0]}_s{k[1]}']
        for a in ARMS:
            vals=[c['scores'][a] for c in g['calibration_scores']];tau=sorted(vals)[48]
            assert tau==g['thresholds'][a]
            pv=(1+sum(v>=r['scores'][a] for v in vals))/51
            assert (r['scores'][a]>tau)==(pv<=.05)==r['decisions'][a]
            assert pv==r['p_values'][a];decision_audits+=1
            if r['decisions'][a]!=baseline:
                new=r['decisions'][a];kind=('new_FP' if new else 'corrected_FP') if y==0 else ('corrected_FN' if new else 'new_FN')
                changes.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],arm=a,change=kind,
                    has_small=r['small'],small_local_hits=r['small_hits'],old15=k in lost15,
                    has_pixel_support=r['has_pixel_support'],weak_eligible=r['weak_eligible'],HF_u=r['HF_u']))
                if r['small_hits']:
                    ids={x['component_id'] for b in matches[k]['blob_matches'] for x in b['gt_intersections'] if x['small']}
                    assert len(ids)==r['small_hits']
                    for cid in sorted(ids):component_changes.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],arm=a,
                        component_id=cid,change='gained_gated_hit' if new else 'lost_gated_hit'))
        cells[k[:3]].append(r)
    metrics=[]
    for (cls,seed,condition),rr in sorted(cells.items()):
        for arm in ARMS:
            normal_rows=[r for r in rr if not r['label']];anomaly=[r for r in rr if r['label']]
            small=[r for r in anomaly if r['small']];only=[r for r in anomaly if r['only_small']]
            fp=sum(r['decisions'][arm] for r in normal_rows);fn=sum(not r['decisions'][arm] for r in anomaly)
            auc,ap=ranking([r['label'] for r in rr],[r['scores'][arm] for r in rr])
            metrics.append(dict(class_name=cls,seed=seed,condition=condition,arm=arm,normal_images=len(normal_rows),anomaly_images=len(anomaly),
                FP=fp,FN=fn,FPR=fp/len(normal_rows),Recall=1-fn/len(anomaly),AUROC=auc,AP=ap,
                small_Recall=sum(r['decisions'][arm] for r in small)/len(small) if small else None,
                small_only_Recall=sum(r['decisions'][arm] for r in only)/len(only) if only else None,
                gated_small_hits=sum(r['small_hits'] for r in rr if r['decisions'][arm])))
    summary=[]
    for scope in ['all','clean','dim_070','bright_130','shift_12_m8']:
        for arm in ARMS:
            rr=[r for r in metrics if r['arm']==arm and (scope=='all' or r['condition']==scope)]
            s=dict(scope=scope,arm=arm,FP=sum(r['FP'] for r in rr),FN=sum(r['FN'] for r in rr),gated_small_hits=sum(r['gated_small_hits'] for r in rr))
            for name in ['FPR','Recall','AUROC','AP','small_Recall','small_only_Recall']:
                values=[r[name] for r in rr if r[name] is not None];s[name]=float(np.mean(values)) if values else None
            summary.append(s)
    global_rows={r['arm']:r for r in summary if r['scope']=='all'};hf=global_rows['HF'];main=global_rows['WEAK_FULL']
    assert (hf['FP'],hf['FN'])==(407,908)
    rng=np.random.default_rng(20261026);boot=np.zeros((2000,2),dtype=float);classes=sorted({r['class_name'] for r in records})
    for cls in classes:
        for label in [0,1]:
            by=collections.defaultdict(list)
            for r in records:
                if r['class_name']==cls and r['label']==label:by[r['image']].append(int(r['decisions']['WEAK_FULL'])-int(r['decisions']['HF']))
            assert all(len(v)==12 for v in by.values())
            values=np.array([np.mean(v) for _,v in sorted(by.items())]);n=len(values)
            weights=rng.multinomial(n,np.full(n,1/n),size=2000)
            boot[:,label]+=(weights@values)/n/len(classes)
    ci=np.quantile(boot,[.025,.975],axis=0).T.tolist()
    detail={}
    for a in ARMS:
        rr=[r for r in changes if r['arm']==a];cc=[r for r in component_changes if r['arm']==a]
        detail[a]=dict(new_FP=sum(r['change']=='new_FP' for r in rr),corrected_FP=sum(r['change']=='corrected_FP' for r in rr),
            new_FN=sum(r['change']=='new_FN' for r in rr),corrected_FN=sum(r['change']=='corrected_FN' for r in rr),
            new_small_FN=sum(r['change']=='new_FN' and r['has_small'] for r in rr),
            lost_small_component_hits=sum(r['change']=='lost_gated_hit' for r in cc),gained_small_component_hits=sum(r['change']=='gained_gated_hit' for r in cc),
            original15_lost=sum(r['change']=='new_FN' and r['old15'] for r in rr),
            no_blob_decision_changes=sum(not r['has_pixel_support'] for r in rr),
            outside_band_decision_changes=sum(abs(r['HF_u'])>1 for r in rr))
    class_condition=[]
    for cls in classes:
        for cond in ['clean','dim_070','bright_130','shift_12_m8']:
            a=[r for r in metrics if r['class_name']==cls and r['condition']==cond and r['arm']=='WEAK_FULL']
            b=[r for r in metrics if r['class_name']==cls and r['condition']==cond and r['arm']=='HF']
            class_condition.append(dict(class_name=cls,condition=cond,delta_FPR=float(np.mean([r['FPR'] for r in a])-np.mean([r['FPR'] for r in b])),
                delta_Recall=float(np.mean([r['Recall'] for r in a])-np.mean([r['Recall'] for r in b]))))
    d=detail['WEAK_FULL']
    gates=dict(FPR_drop_at_least_001_and_CI=main['FPR']-hf['FPR']<=-.01 and ci[0][1]<0,
        Recall_nondecrease=main['Recall']>=hf['Recall'],zero_new_small_FN=d['new_small_FN']==0,zero_lost_small_component_hits=d['lost_small_component_hits']==0,
        class_condition_protection=all(r['delta_FPR']<=.02+1e-12 and r['delta_Recall']>=-.02-1e-12 for r in class_condition),
        beats_no_RGB_and_shuffled=all(main['FP']<global_rows[a]['FP'] and main['Recall']>=global_rows[a]['Recall'] for a in ['WEAK_ZERO','WEAK_SHUFFLED']))
    out.mkdir(parents=True)
    for n,rr in [('metrics.csv',metrics),('summary.csv',summary),('changes.csv',changes),('component_changes.csv',component_changes),('class_condition.csv',class_condition)]:
        if rr:csvsave(out/n,rr)
    save(out/'bootstrap.json',dict(seed=20261026,replicates=2000,unit='original image, stratified by class/label; shared across seeds/conditions',
        delta_FPR=main['FPR']-hf['FPR'],delta_Recall=main['Recall']-hf['Recall'],CI95_FPR=ci[0],CI95_Recall=ci[1]))
    result=dict(status='PASS_DEVELOPMENT_FUSION_GATE' if all(gates.values()) else 'NO_GO_RGB_HF_AUX',source_sha256=sha(__file__),prediction_receipt_sha256=sha(prediction/'receipt.json'),
        protocol_sha256=sha(stage/'protocol.json'),gates=gates,overall=global_rows,changes=detail,
        audit=dict(decision_pvalue_rank_checks=decision_audits,baseline_FP=407,baseline_FN=908),
        bootstrap_CI95=dict(delta_FPR=ci[0],delta_Recall=ci[1]),GT_after_prediction_seal=True,GPU_calls=0,
        interpretation='Development complete-image operation, fixed old pixel masks. No independent confirmation, formal fresh-risk guarantee, semantic understanding or CVPR claim.',
        artifacts={p.name:sha(p) for p in out.iterdir()})
    save(out/'receipt.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('artifacts','overall')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','stage','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.repo,a.stage,a.output)
