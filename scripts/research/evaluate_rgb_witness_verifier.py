"""Evaluate sealed normal-witness veto decisions, never fit or change thresholds."""
import argparse,collections,csv,gzip,hashlib,json,statistics
from pathlib import Path
import numpy as np

ARMS=('HF','HI_ALIGN_3','LO_ALIGN_3','HI_FIXED_3','HI_ALIGN_1','HI_SHUFFLE_3')
FAMILY={'HI_ALIGN_3':'HI_ALIGN','LO_ALIGN_3':'LO_ALIGN','HI_FIXED_3':'HI_FIXED','HI_ALIGN_1':'HI_ALIGN','HI_SHUFFLE_3':'HI_SHUFFLE'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def lines(p):
    with gzip.open(p,'rt') as f:return [json.loads(s) for s in f]
def rows(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return list(csv.DictReader(f))
def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']
def save(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
def csvsave(p,rr):
    with p.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)

def run(repo,stage,out):
    assert not out.exists();prediction=stage/'prediction';evidence=stage/'evidence'
    for base in (prediction,evidence):
        receipt=read(base/'receipt.json')
        for n,h in receipt['artifacts'].items():assert sha(base/n)==h,n
    pr=read(prediction/'receipt.json');assert pr['protocol_sha256']==sha(stage/'protocol.json')
    assert pr['evidence_receipt_sha256']==sha(evidence/'receipt.json')
    normal=read(prediction/'normal_fit_calibration.json');records=lines(prediction/'predictions.jsonl.gz')
    assert len(records)==11520 and len({key(r) for r in records})==11520
    old=repo/'research/outputs/multiscale_region_v1';ext=repo/'research/outputs/local_response_diagnosis_v1/map_extract'
    pins=read(old/'lost_local_hits/context_checks.json')['input_sha256']
    for n,h in pins.items():assert sha(repo/n)==h,n
    assert sha(ext/'matches.json.gz')==read(ext/'receipt.json')['output_sha256']['matches.json.gz']
    meta={key(r):r for r in rows(old/'results/paired_images.csv.gz')};matches={key(r):r for r in read(ext/'matches.json.gz')}
    lost15={key(r) for r in read(old/'lost_local_hits/analysis/cases.json')}
    scored=collections.defaultdict(list)
    for path in sorted(evidence.glob('*_test.jsonl.gz')):
        for r in lines(path):scored[key(r)].append(r)
    # Independent witness vote enumeration rather than the producer's sorted third score.
    checks=0;changes=[];components=[];cells=collections.defaultdict(list)
    for r in records:
        k=key(r);m=meta[k];r['label']=int(m['label']);r['small']=m['has_small']=='True';r['only_small']=m['only_small']=='True';r['small_hits']=int(m['small_local_hits'])
        hf=json.loads(m['decisions'])['HF'];assert r['decisions']['HF']==hf
        g=normal[f'{k[0]}_s{k[1]}'];rr=scored.get(k,[]);assert len(rr)==r['blob_count']
        for arm in ARMS[1:]:
            tau=g['thresholds'][arm];assert tau==sorted(g['calibration'][arm])[12]
            family=FAMILY[arm];sc=g['scales'][family];required=1 if arm=='HI_ALIGN_1' else 3
            supported=bool(rr) and all(sum(c/sc[0]<=tau and z/sc[1]<=tau for c,z in b['evidence'][family])>=required for b in rr)
            expected=hf and not supported;assert supported==r['normal_support'][arm] and expected==r['decisions'][arm]
            checks+=1
            if hf and not expected:
                change='corrected_FP' if r['label']==0 else 'new_FN'
                changes.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],arm=arm,change=change,
                    has_small=r['small'],small_local_hits=r['small_hits'],old15=k in lost15,blob_count=len(rr),normality=r['normality'][arm],threshold=tau))
                if r['small_hits']:
                    ids={x['component_id'] for b in matches[k]['blob_matches'] for x in b['gt_intersections'] if x['small']}
                    assert len(ids)==r['small_hits']
                    for cid in sorted(ids):components.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],arm=arm,component_id=cid,change='lost_gated_hit'))
        cells[k[:3]].append(r)
    metrics=[]
    for (cls,seed,cond),rr in sorted(cells.items()):
        for arm in ARMS:
            negative=[r for r in rr if r['label']==0];positive=[r for r in rr if r['label']==1]
            small=[r for r in positive if r['small']];only=[r for r in positive if r['only_small']]
            fp=sum(r['decisions'][arm] for r in negative);fn=sum(not r['decisions'][arm] for r in positive)
            metrics.append(dict(class_name=cls,seed=seed,condition=cond,arm=arm,FP=fp,FN=fn,FPR=fp/len(negative),Recall=1-fn/len(positive),
                small_Recall=sum(r['decisions'][arm] for r in small)/len(small) if small else None,
                small_only_Recall=sum(r['decisions'][arm] for r in only)/len(only) if only else None,
                gated_small_hits=sum(r['small_hits'] for r in rr if r['decisions'][arm])))
    summary=[]
    for scope in ['all','clean','dim_070','bright_130','shift_12_m8']:
        for arm in ARMS:
            rr=[r for r in metrics if r['arm']==arm and (scope=='all' or r['condition']==scope)]
            s=dict(scope=scope,arm=arm,FP=sum(r['FP'] for r in rr),FN=sum(r['FN'] for r in rr),gated_small_hits=sum(r['gated_small_hits'] for r in rr))
            for n in ['FPR','Recall','small_Recall','small_only_Recall']:
                v=[r[n] for r in rr if r[n] is not None];s[n]=statistics.mean(v) if v else None
            summary.append(s)
    overall={r['arm']:r for r in summary if r['scope']=='all'};hf=overall['HF'];main=overall['HI_ALIGN_3'];assert (hf['FP'],hf['FN'])==(407,908)
    detail={}
    for arm in ARMS:
        rr=[r for r in changes if r['arm']==arm]
        detail[arm]=dict(corrected_FP=sum(r['change']=='corrected_FP' for r in rr),new_FN=sum(r['change']=='new_FN' for r in rr),
            new_small_FN=sum(r['change']=='new_FN' and r['has_small'] for r in rr),new_small_originals=len({r['image'] for r in rr if r['change']=='new_FN' and r['has_small']}),
            lost_small_component_hits=sum(r['small_local_hits'] for r in rr),original15_lost=sum(r['old15'] for r in rr),
            HF_alarms_vetoed=len(rr),HF_alarms_retained=sum(r['decisions'][arm] for r in records),
            no_blob_decision_changes=sum(not r['blob_count'] and r['decisions'][arm]!=r['decisions']['HF'] for r in records))
    rng=np.random.default_rng(20261026);boot=np.zeros((2000,2));classes=sorted({r['class_name'] for r in records})
    for cls in classes:
        for label in (0,1):
            by=collections.defaultdict(list)
            for r in records:
                if r['class_name']==cls and r['label']==label:by[r['image']].append(int(r['decisions']['HI_ALIGN_3'])-int(r['decisions']['HF']))
            assert all(len(v)==12 for v in by.values());v=np.array([statistics.mean(x) for _,x in sorted(by.items())]);n=len(v)
            weights=rng.multinomial(n,np.full(n,1/n),size=2000);boot[:,label]+=weights@v/n/len(classes)
    intervals=np.quantile(boot,[.025,.975],axis=0).T.tolist()
    dominated=[a for a in ARMS[2:] if overall[a]['FP']<=main['FP'] and overall[a]['FN']<=main['FN']]
    d=detail['HI_ALIGN_3'];gates=dict(FPR_drop_001_with_CI=main['FPR']-hf['FPR']<=-.01 and intervals[0][1]<0,
        no_new_FN=main['FN']==hf['FN'],zero_new_small_FN=d['new_small_FN']==0,zero_lost_small_hits=d['lost_small_component_hits']==0,
        not_weakly_dominated_by_controls=not dominated)
    out.mkdir(parents=True)
    for name,data in [('metrics.csv',metrics),('summary.csv',summary),('changes.csv',changes),('component_changes.csv',components)]:
        if data:csvsave(out/name,data)
    save(out/'bootstrap.json',dict(replicates=2000,seed=20261026,unit='class/label-stratified original image shared across seeds/conditions',CI95_delta_FPR=intervals[0],CI95_delta_Recall=intervals[1]))
    result=dict(status='PASS_DEVELOPMENT_WITNESS_GATE' if all(gates.values()) else 'NO_GO_REGISTERED_NORMAL_WITNESS',
        source_sha256=sha(__file__),prediction_receipt_sha256=sha(prediction/'receipt.json'),protocol_sha256=sha(stage/'protocol.json'),
        gates=gates,dominating_or_equal_controls=dominated,overall=overall,changes=detail,independent_vote_checks=checks,
        test_observations=11520,HF_alarms=6699,test_observations_without_positive_blob=5051,new_global_AUROC='NOT_DEFINED_FOR_THIS_DECISION_ONLY_VERIFIER',
        GT_after_prediction_seal=True,GPU_calls=0,independent_personnel_review=False,
        limitations='Development only; normal compatibility is not a guaranteed normal explanation or semantic label. No new positive alarms or baseline-FN rescue.',
        artifacts={p.name:sha(p) for p in out.iterdir()} )
    save(out/'receipt.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ('overall','artifacts')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','stage','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.repo,a.stage,a.output)
