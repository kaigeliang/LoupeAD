"""Second-formula CPU audit and post-hoc attribution of frozen RGB/HF fusion.

Manual linear quantiles, exponential-form tanh, pairwise AUROC, and crossed
score/threshold counterfactuals. Counterfactuals are not new deployment arms.
"""
import argparse,collections,csv,gzip,hashlib,json,math
from pathlib import Path

ARMS=('HF','WEAK_FULL','GLOBAL_FULL','WEAK_CTX','WEAK_SHUFFLED','WEAK_ZERO')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def rows(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return list(csv.DictReader(f))
def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']
def quantile(v,q):
    v=sorted(v);t=(len(v)-1)*q;i=int(t);j=min(i+1,len(v)-1);return v[i]+(v[j]-v[i])*(t-i)
def hyperbolic(v):
    e=math.exp(-2*abs(v));return math.copysign((1-e)/(1+e),v)
def transformed(h,rgb,support,p):
    u=(h-p['anchor'])/p['HF']['iqr'];d=dict.fromkeys(ARMS,u);d['HF']=h
    if support:
        ts={n:hyperbolic((rgb[n]-p['RGB'][n]['median'])/p['RGB'][n]['iqr']) for n in p['RGB']}
        d['GLOBAL_FULL']=.5*u+.5*ts['FULL_RESID']
        if -1<=u<=1:
            for a,n in [('WEAK_FULL','FULL_RESID'),('WEAK_CTX','CTX_RESID'),('WEAK_SHUFFLED','SHUFFLED_RESID')]:d[a]=.5*u+.5*ts[n]
            d['WEAK_ZERO']=.5*u
    return d,u

def run(repo,stage,out):
    assert not out.exists();pred=stage/'prediction';ev=stage/'evaluation';p=read(stage/'protocol.json')
    for n,h in p['input_sha256'].items():assert sha(repo/n)==h
    for base in [pred,ev,stage/'normal_extension']:
        r=read(base/'receipt.json')
        for n,h in r['artifacts'].items():assert sha(base/n)==h,n
    normal=read(stage/'normal_extension/normal_peaks.json.gz');groups=read(pred/'normal_fit_calibration.json')
    maxscore=0.;cal_checks=0
    for group,g in groups.items():
        cls,seed=group.rsplit('_s',1);seed=int(seed);rr=[r for r in normal if r['class_name']==cls and r['seed']==seed]
        fit=[r for r in rr if r['role']=='normal_fit'];cal=[r for r in rr if r['role']=='normal_threshold'];f=g['fit']
        vals=[r['hf_score'] for r in fit];assert math.isclose(quantile(vals,.98),f['anchor'],abs_tol=1e-12)
        for name in ['HF','FULL_RESID','CTX_RESID','SHUFFLED_RESID']:
            v=vals if name=='HF' else [r['rgb'][name] for r in fit];expected=f['HF'] if name=='HF' else f['RGB'][name]
            assert abs(quantile(v,.5)-expected['median'])<1e-12
            assert abs(quantile(v,.75)-quantile(v,.25)-expected['iqr'])<1e-12
        original={r['image']:r for r in g['calibration_scores']}
        for r in cal:
            sc,u=transformed(r['hf_score'],r['rgb'],r['has_pixel_support'],f)
            for a in ARMS:
                err=abs(sc[a]-original[r['image']]['scores'][a]);maxscore=max(maxscore,err);assert err<1e-12;cal_checks+=1
    parent=repo/'research/outputs/rgb_context_probe_v1/scores';rgb={};parent_receipt=read(parent/'receipt.json')
    for path in parent.glob('*_scores.json'):
        assert sha(path)==parent_receipt['artifacts'][path.name]
        for r in read(path):rgb[key(r)+(r['blob_id'],)]=r['scores']
    old=repo/'research/outputs/multiscale_region_v1';meta={key(r):r for r in rows(old/'results/paired_images.csv.gz')}
    records=[];attribution=[];test_checks=0;outside=0
    with gzip.open(pred/'predictions.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line);k=key(r);g=groups[f'{k[0]}_s{k[1]}'];support=r['has_pixel_support'];rgb_values=rgb[k+(r['blob_id'],)] if support else None
            score,u=transformed(r['scores']['HF'],rgb_values,support,g['fit'])
            assert abs(u-r['HF_u'])<1e-12
            for a in ARMS:
                err=abs(score[a]-r['scores'][a]);maxscore=max(maxscore,err);assert err<1e-12;test_checks+=1
                if a.startswith('WEAK') and abs(u)>1:assert r['decisions'][a]==r['decisions']['HF'];outside+=1
            if r['decisions']['WEAK_FULL']!=r['decisions']['HF']:
                t0=(g['thresholds']['HF']-g['fit']['anchor'])/g['fit']['HF']['iqr'];t1=g['thresholds']['WEAK_FULL'];s0=u;s1=score['WEAK_FULL'];before=r['decisions']['HF']
                assert (s0>t0)==before
                score_sufficient=(s1>t0)!=before;threshold_sufficient=(s0>t1)!=before
                tag={(True,False):'score_only_sufficient',(False,True):'threshold_only_sufficient',(True,True):'either_alone_sufficient',(False,False):'joint_required'}[score_sufficient,threshold_sufficient]
                label=int(meta[k]['label']);new=r['decisions']['WEAK_FULL'];change=('new_FP' if new else 'corrected_FP') if label==0 else ('corrected_FN' if new else 'new_FN')
                attribution.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],change=change,has_small=meta[k]['has_small']=='True',
                    small_local_hits=int(meta[k]['small_local_hits']),has_pixel_support=support,attribution=tag,old_score=s0,new_score=s1,old_threshold=t0,new_threshold=t1,
                    rgb_z=None if not support else (rgb_values['FULL_RESID']-g['fit']['RGB']['FULL_RESID']['median'])/g['fit']['RGB']['FULL_RESID']['iqr']))
            records.append(r)
    by=collections.defaultdict(list)
    for r in records:by[key(r)[:3]].append(r)
    metric_checks=0
    for r in rows(ev/'metrics.csv'):
        rr=by[r['class_name'],int(r['seed']),r['condition']];a=r['arm']
        pos=[x for x in rr if int(meta[key(x)]['label'])==1];neg=[x for x in rr if int(meta[key(x)]['label'])==0]
        auc=sum((x['scores'][a]>y['scores'][a])+.5*(x['scores'][a]==y['scores'][a]) for x in pos for y in neg)/(len(pos)*len(neg))
        assert abs(auc-float(r['AUROC']))<1e-12
        assert sum(x['decisions'][a] for x in neg)==int(r['FP'])
        assert sum(not x['decisions'][a] for x in pos)==int(r['FN']);metric_checks+=1
    summary={}
    for name,rr in [('all_changes',attribution),('new_small_FN',[r for r in attribution if r['change']=='new_FN' and r['has_small']]),('no_blob',[r for r in attribution if not r['has_pixel_support']])]:
        summary[name]=dict(collections.Counter(r['attribution'] for r in rr))
    out.mkdir(parents=True)
    with (out/'attribution.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(attribution[0]),lineterminator='\n');w.writeheader();w.writerows(attribution)
    result=dict(status='PASS_SAME_AUTHOR_SECOND_FORMULA_AUDIT',source_sha256=sha(__file__),
        prediction_receipt_sha256=sha(pred/'receipt.json'),evaluation_receipt_sha256=sha(ev/'receipt.json'),
        calibration_scores_checked=cal_checks,test_scores_checked=test_checks,max_formula_error=maxscore,
        paired_AUROC_FP_FN_cells=metric_checks,outside_band_checks=outside,attribution_summary=summary,
        main_new_small_FN_originals=len({r['image'] for r in attribution if r['change']=='new_FN' and r['has_small']}),
        counterfactual_limit='Post-hoc crossed score/threshold attribution only; not new thresholds or an evaluated alternative detector.',
        independent_personnel_review=False,GPU_calls=0,artifacts={'attribution.csv':sha(out/'attribution.csv')})
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','stage','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.repo,a.stage,a.output)
