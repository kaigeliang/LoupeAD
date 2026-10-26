"""Post-hoc CPU diagnosis of sealed scores, never tune or deploy a new scorer.

Decompose HF alarms revoked by REGION into existing single-scale decisions.
Compute label-informed necessary FP lower bounds for monotone scalar thresholds
that retain every HF-detected small-containing observation. These are oracle
feasibility certificates, not normal-only methods or independent confirmation.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

ARMS=('HF','MAX','TOP2007','BOX7','BOX14','BOX28','BOX56','MULTITOP','REGION','SHUFFLED_REGION')
SINGLES=('MAX','BOX7','BOX14','BOX28','BOX56')


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_text())


def csvread(p):
    with gzip.open(p,'rt') as f:return list(csv.DictReader(f))


def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']


def forced_normals(protected_scores,normal_scores):
    """Strict > tau: retaining min protected score forces all normals >= it."""
    assert all(math.isfinite(x) for x in protected_scores+normal_scores)
    if not protected_scores:return []
    low=min(protected_scores)
    return [i for i,s in enumerate(normal_scores) if s>=low]


def self_test():
    assert forced_normals([2.,4.],[1.,2.,3.,5.])==[1,2,3] # tied normal must alarm
    assert forced_normals([],[1.,2.])==[]
    assert forced_normals([10.],[1.,2.])==[]
    assert forced_normals([.5],[1.,2.])==[0,1]


def run(root,out):
    self_test();assert not out.exists()
    receipts={f:read(root/f/'receipt.json') for f in ('prediction','results','cpu_preflight')}
    pins={}
    for folder,r in receipts.items():
        pins[folder+'/receipt.json']=sha(root/folder/'receipt.json')
        for name,h in r['artifacts'].items():
            assert sha(root/folder/name)==h,(folder,name)
            pins[folder+'/'+name]=h
    assert receipts['results']['prediction_receipt_sha256']==pins['prediction/receipt.json']
    with gzip.open(root/'prediction/predictions.jsonl.gz','rt') as f:pred=[json.loads(line) for line in f]
    meta={key(r):r for r in csvread(root/'results/paired_images.csv.gz')}
    witness={key(r):r for r in csvread(root/'results/witness_overlap.csv.gz')}
    cal=read(root/'cpu_preflight/normal_calibration.json')
    assert len(pred)==len(meta)==len(witness)==11520 and len({key(r) for r in pred})==11520
    cohorts=collections.defaultdict(list);details=[]
    for g,c in cal.items():
        tau=c['thresholds']
        assert all(tau['REGION']>=tau[a]-1e-12 for a in SINGLES)
    for r in pred:
        k=key(r);m=meta[k];assert r['decisions']==json.loads(m['decisions'])
        assert abs(r['scores']['REGION']-max(r['scores'][a] for a in SINGLES))<1e-12
        if not r['decisions']['HF'] or r['decisions']['REGION']:continue
        reason=('MAX_pass_joint_fail' if r['decisions']['MAX'] else
                'BOX_pass_joint_fail' if any(r['decisions'][a] for a in SINGLES[1:]) else 'no_single_scale_pass')
        assert reason!='no_single_scale_pass' or r['scores']['HF']>r['scores']['MAX']
        rec=dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],label=int(m['label']),has_small=m['has_small']=='True',only_small=m['only_small']=='True',
                 mechanism=reason,winning_width=r['witness']['width'],REGION_p=r['p_values']['REGION'],previous_small_local_hits=int(m['small_local_hits']),witness_any_GT=witness[k]['any_GT_overlap']=='True')
        details.append(rec);cohorts['new_FN' if rec['label'] else 'corrected_FP'].append(rec)
        if rec['has_small']:cohorts['new_small_FN'].append(rec)
    summary={}
    for n,rr in cohorts.items():
        summary[n]=dict(observations=len(rr),unique_images=len({(r['class_name'],r['image']) for r in rr}),mechanism_counts=dict(collections.Counter(r['mechanism'] for r in rr)),
            width_counts=dict(collections.Counter(r['winning_width'] for r in rr)),p_3_over_51=sum(r['REGION_p']==3/51 for r in rr),
            previous_local_hit_observations=sum(r['previous_small_local_hits']>0 for r in rr),previous_local_hit_components=sum(r['previous_small_local_hits'] for r in rr),
            witness_any_GT=sum(r['witness_any_GT'] for r in rr),only_small=sum(r['only_small'] for r in rr))
    bounds=[];certificates=[]
    for threshold_scope in ('class_seed_shared_conditions','class_seed_condition_oracle_relaxation'):
        groups=collections.defaultdict(list)
        for r in pred:groups[key(r)[:2] if threshold_scope=='class_seed_shared_conditions' else key(r)[:3]].append(r)
        for protection in ('all_HF_detected_small_images','HF_detected_small_with_local_hit'):
            for arm in ARMS:
                total=0;rates=[]
                for g,rr in groups.items():
                    protected=[r for r in rr if r['decisions']['HF'] and meta[key(r)]['has_small']=='True' and (protection=='all_HF_detected_small_images' or int(meta[key(r)]['small_local_hits'])>0)]
                    normal=[r for r in rr if meta[key(r)]['label']=='0']
                    ids=forced_normals([r['scores'][arm] for r in protected],[r['scores'][arm] for r in normal]);total+=len(ids)
                    forced={key(normal[i]) for i in ids}
                    for cond in sorted({r['condition'] for r in rr}):
                        nn=[r for r in normal if r['condition']==cond];rates.append(sum(key(r) in forced for r in nn)/len(nn))
                    if arm=='REGION' and protection=='all_HF_detected_small_images' and threshold_scope=='class_seed_shared_conditions':
                        anchor=min(protected,key=lambda r:r['scores'][arm]) if protected else None
                        certificates.append(dict(class_name=g[0],seed=g[1],protected_observations=len(protected),forced_FP=len(ids),
                            limiting_protected_identity=key(anchor) if anchor else None,forced_normal_identities=sorted(forced)))
                assert len(rates)==72
                bounds.append(dict(arm=arm,protection=protection,threshold_scope=threshold_scope,necessary_FP_minimum=total,necessary_macro_FPR_minimum=statistics.mean(rates)))
    out.mkdir(parents=True)
    with open(out/'revoked_alarm_decomposition.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    with open(out/'threshold_feasibility.csv','x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(bounds[0]));w.writeheader();w.writerows(bounds)
    (out/'REGION_forced_FP_certificate.json').write_text(json.dumps(certificates,indent=2)+'\n')
    result=dict(status='POST_HOC_DIAGNOSTIC_COMPLETE_NO_NEW_METHOD',input_sha256=pins,source_sha256=sha(__file__),cohort_decomposition=summary,
        groups_joint_threshold_above_MAX=sum(c['thresholds']['REGION']>c['thresholds']['MAX']+1e-12 for c in cal.values()),groups=18,
        theorem='With fixed scores and strict alarm s>tau, retaining every protected positive requires tau<min protected score; therefore every normal with s>=min protected score must alarm. Apply independently per allowed threshold group, then sum FP and macro per-cell FPR. This relaxes normal-only calibration and other recall constraints, so a violation is an optimistic impossibility certificate, not a deployable threshold.',
        interpretation_limits=['Uses previously exposed test GT post hoc; no independent confirmation','No threshold is proposed or installed; no threshold or scale search','Rules conditional on extra image evidence or new features are outside this fixed-score scalar-threshold bound','Separate single-scale PASS is a counterfactual explanation, not authorization to OR independently calibrated decisions','p=3/51 proximity does not establish calibration sampling variance; larger calibration budgets have not been tested','No raw-feature-resolution, alternative geometry, backbone or training experiment performed','Zero-new-small-miss is this experiment protection gate, not a universal publication requirement'],
        frozen_scientific_parameters_changed=False,new_encoder_calls=0,GPU_calls=0,artifacts={p.name:sha(p) for p in out.iterdir()})
    (out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(cohort_decomposition=summary,bounds=bounds[:10]),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.root,a.output)
