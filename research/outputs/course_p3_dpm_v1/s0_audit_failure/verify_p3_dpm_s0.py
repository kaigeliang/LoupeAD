"""Independent scalar/threshold/gate reconstruction after fixed S0 evaluation.

Uses exported raw readouts rather than the trainer's objective/gate functions.
Bootstrap units are the ten heldout original sources per class, shared across
seeds, views, and edits. These are synthetic qualification diagnostics only.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import sys,csv,json,time
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from research.course.common import read,save,sha
OUT=ROOT/'research/outputs/course_p3_dpm_v1';WORK=ROOT/'runs/course_p3_dpm_v1'
SEEDS=[17,29,43];ARMS=['M1','M2','M3','M4','M5','M6','M7']

def rows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))
def write(name,rr):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def close(a,b):
    assert abs(float(a)-float(b))<1e-8,(a,b)
def boolean(x):
    assert x in ['True','False'];return x=='True'

def main():
    torch.set_num_threads(4)
    data=read(OUT/'data_protocol.json');training=read(OUT/'training_protocol.json');classes=list(data['splits'])
    for p in [data,training]:
        for name,digest in p['source_sha256'].items():assert sha(ROOT/name)==digest,name
    checks=[]
    for cls in classes:
        for seed in SEEDS:
            receipt=read(OUT/'training'/f'{cls}_{seed}.json');p=WORK/'models'/f'{cls}_{seed}.pt'
            assert sha(p)==receipt['checkpoint_sha256']
            assert receipt['steps_per_arm']==1000 and receipt['arms']==ARMS[1:]
            state=torch.load(p,map_location='cpu',weights_only=False)['state']
            u=state['U'].double();v=state['V'].double()
            norms=torch.linalg.svdvals(u@v.transpose(1,2))[:,0].numpy()
            assert np.isfinite(norms).all() and norms.max()<=.250001,norms
            assert u.shape==v.shape==(6,384,32)
            checks.append(dict(class_name=cls,seed=seed,spectral_norms=norms.tolist(),
                checkpoint_sha256=sha(p),training_seconds=receipt['training_seconds']))
    metric=rows('S0_metrics.csv');detail=rows('S0_paired_synthetic.csv');normal=rows('S0_normal_scores.csv')
    assert len(metric)==6*3*7 and len(detail)==6*3*7*240 and len(normal)==6*3*7*50*2
    dn=defaultdict(list);nn=defaultdict(list);mm={}
    for r in detail:dn[r['class_name'],int(r['seed']),r['arm']].append(r)
    for r in normal:nn[r['class_name'],int(r['seed']),r['arm']].append(r)
    for r in metric:
        key=r['class_name'],int(r['seed']),r['arm'];assert key not in mm;mm[key]=r
    assert len(mm)==126
    family=[];tail_diagnostics=[]
    for key,row in mm.items():
        cls,seed,arm=key;normal_rows=nn[key];synthetic=dn[key]
        hold=[r for r in normal_rows if boolean(r['heldout'])]
        train=[r for r in normal_rows if not boolean(r['heldout']) and r['view']=='0']
        assert {r['image'] for r in hold}==set(data['splits'][cls]['holdout'])
        assert {r['image'] for r in train}==set(data['splits'][cls]['train'])
        tau=sorted(float(r['score']) for r in train)[38]
        close(tau,row['threshold']);assert len(hold)==20
        close(np.quantile([float(r['score']) for r in hold],.9),row['normal_q90'])
        close(sum(float(r['score'])>tau for r in hold),row['normal_FP'])
        receipt=read(OUT/'training'/f'{cls}_{seed}.json')
        eligible={r['image'] for r in read(OUT/'synthetic_manifest.json')['records'] if r['class_name']==cls and not r['heldout']}
        for view in [0,1]:
            for scope in ['all40_statistics','eligible_training_sources']:
                rr=[r for r in normal_rows if not boolean(r['heldout']) and int(r['view'])==view and (scope=='all40_statistics' or r['image'] in eligible)]
                excess=np.array([float(r['score'])-receipt['q90'][view] for r in rr])/receipt['loss_iqr'][1]
                tail_diagnostics.append(dict(class_name=cls,seed=seed,arm=arm,scope=scope,view=view,sources=len(rr),
                    teacher_q90=receipt['q90'][view],fraction_above_fixed_teacher_q90=float(np.mean(excess>0)),
                    mean_positive_excess=float(np.maximum(0,excess).mean()),note='final checkpoint diagnostic; not training trajectory'))
        for r in normal_rows:close(tau,r['threshold'])
        for r in synthetic:
            assert r['image'] in data['splits'][cls]['holdout'];close(tau,r['threshold'])
            for level in ['local','global']:
                np.testing.assert_allclose(float(r['edited_'+level])-float(r['normal_'+level]),float(r['delta_'+level+'_clean']),atol=2e-5,rtol=2e-6)
                np.testing.assert_allclose(float(r['transformed_edited_'+level])-float(r['transformed_normal_'+level]),float(r['delta_'+level+'_transformed']),atol=2e-5,rtol=2e-6)
            assert boolean(r['clean_detected'])==(float(r['edited_global'])>tau)
            assert boolean(r['transformed_detected'])==(float(r['transformed_edited_global'])>tau)
        copy=[r for r in synthetic if r['family']=='copy'];assert len(copy)==80
        close(np.mean([boolean(r[k]) for r in copy for k in ['clean_detected','transformed_detected']]),row['unseen_detection'])
        for bin_id in range(3):
            for level in ['local','global']:
                value=np.median([float(r[f'delta_{level}_{c}']) for r in copy if int(r['bin'])==bin_id for c in ['clean','transformed']])
                close(value,row[f'bin{bin_id}_{level}_delta_median'])
        for fam in ['phase','color','copy']:
            for bin_id in ['all','0','1','2']:
                rr=[r for r in synthetic if r['family']==fam and (bin_id=='all' or r['bin']==bin_id)]
                result=dict(class_name=cls,seed=seed,arm=arm,family=fam,bin=bin_id,groups=len(rr),original_sources=len({r['image'] for r in rr}))
                for level in ['local','global']:
                    for c in ['clean','transformed']:
                        values=[float(r[f'delta_{level}_{c}']) for r in rr]
                        result[f'delta_{level}_{c}_median']=float(np.median(values));result[f'delta_{level}_{c}_mean']=float(np.mean(values))
                        result[f'delta_{level}_{c}_nonpositive_fraction']=float(np.mean(np.array(values)<=0))
                result['detected_decisions']=sum(boolean(r[k]) for r in rr for k in ['clean_detected','transformed_detected'])
                result['decisions']=len(rr)*2;family.append(result)
    saved=read(OUT/'S0_gate.json');gate=[]
    for cls in classes:
        def mean(arm,k):return float(np.mean([float(mm[cls,s,arm][k]) for s in SEEDS]))
        old=mean('M1','normal_q90');ratio=mean('M5','normal_q90')/old if old>0 else None
        retention={}
        for b in range(3):
            for l in ['local','global']:
                k=f'bin{b}_{l}_delta_median';old=mean('M1',k);retention[k]=mean('M5',k)/old if old>0 else None
        delta=mean('M5','unseen_detection')-mean('M1','unseen_detection')
        passed=ratio is not None and ratio<=.9 and all(v is not None and v>=.8 for v in retention.values())
        actual=next(x for x in saved['classes'] if x['class_name']==cls)
        assert actual['passed']==passed and actual['retention']==retention and actual['normal_q90_ratio']==ratio
        close(delta,actual['unseen_detection_change']);gate.append(passed)
    expected=sum(gate)>=5 and all(c['unseen_detection_change']>=-.05 for c in saved['classes'])
    assert saved['status']==('GO' if expected else 'NO_GO')
    write('S0_by_family.csv',family)
    write('S0_tail_diagnostic.csv',tail_diagnostics)
    macro=[]
    for arm in ARMS:
        rr=[r for r in metric if r['arm']==arm]
        macro.append(dict(arm=arm,normal_FP=sum(int(r['normal_FP']) for r in rr),normal_N=sum(int(r['normal_N']) for r in rr),
             mean_class_seed_normal_q90=float(np.mean([float(r['normal_q90']) for r in rr])),
             unseen_detection=float(np.mean([float(r['unseen_detection']) for r in rr])),
             normal_q90_ratio_mean=float(np.mean([float(r['normal_q90'])/float(mm[r['class_name'],int(r['seed']),'M1']['normal_q90']) for r in rr]))))
    write('S0_macro.csv',macro)
    # Descriptive mechanism comparison on the qualification set, not S1 claims.
    rng=np.random.default_rng(20261023);boot={a:np.zeros((2000,2)) for a in ARMS};observed={a:np.zeros(2) for a in ARMS}
    for cls in classes:
        sources=data['splits'][cls]['holdout'];draw=rng.integers(0,len(sources),(2000,len(sources)))
        for arm in ARMS:
            source_values=[]
            for image in sources:
                n=[float(r['score'])>float(r['threshold']) for seed in SEEDS for r in nn[cls,seed,arm] if r['image']==image]
                d=[boolean(r[k]) for seed in SEEDS for r in dn[cls,seed,arm] if r['image']==image and r['family']=='copy' for k in ['clean_detected','transformed_detected']]
                source_values.append([np.mean(n),np.mean(d)])
            arr=np.asarray(source_values);observed[arm]+=arr.mean(0)/6;boot[arm]+=arr[draw].mean(1)/6
    comparisons=[]
    for anchor in ['M1','M2','M3','M4','M6','M7']:
        delta=boot['M5']-boot[anchor];row=dict(arm='M5',anchor=anchor,scope='S0 heldout sources and synthetic copy only')
        for i,name in enumerate(['normal_fpr','synthetic_detection']):
            row[name+'_delta']=float(observed['M5'][i]-observed[anchor][i]);lo,hi=np.quantile(delta[:,i],[.025,.975]);row[name+'_ci95_low']=float(lo);row[name+'_ci95_high']=float(hi)
        comparisons.append(row)
    write('S0_paired_comparisons.csv',comparisons)
    save(OUT/'independent_S0_audit.json',dict(status='PASS',checkpoints=checks,updates=108000,
         scalar_metric_rows=len(metric),synthetic_group_rows=len(detail),normal_score_rows=len(normal),
         gate_recomputed=saved['status'],source_cluster_bootstrap=2000,
         input_sha256={n:sha(OUT/n) for n in ['S0_metrics.csv','S0_paired_synthetic.csv','S0_normal_scores.csv','S0_gate.json']},
         source_sha256=sha(Path(__file__)),real_GT_decodes=0,finished_unix=time.time()))
    print(json.dumps(dict(status='PASS',gate=saved['status'],macro=macro),indent=2))

if __name__=='__main__':main()
