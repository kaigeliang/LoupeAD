"""Recover JSON receipt after scalar serialization failure; never rerun scores.

Consumes the already saved events/cells/oracle/bootstrap. Preserves all original
bytes and exit1 log. The independent audit remains a separate implementation.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

spec=importlib.util.spec_from_file_location('frozen_reinspection',Path(__file__).with_name('run_selective_reinspection.py'))
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)


def native(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main(run):
    start=time.monotonic();result=run/'results';p=core.read(core.HOME/'protocol.json')
    assert not (result/'summary.json').exists() and not (run/'recovery.json').exists()
    before={str(f.relative_to(run)):core.sha(f) for f in run.rglob('*') if f.is_file()}
    assert core.read(run/'execution.json')['exit_code']==1
    assert 'not JSON serializable' in (run/'evaluation.log').read_text()
    seal=core.read(run/'prepare.json')
    assert seal['source_sha256']==core.sha(Path(core.__file__)) and seal['protocol_sha256']==core.sha(core.HOME/'protocol.json')
    core.check_inputs(p)
    detail=core.read(result/'cells.json');oracles=core.read(result/'oracle.json')
    support=core.read(result/'support.json');boot=np.load(result/'bootstrap.npz')['values']
    events=np.load(result/'events.npz');predictions=np.load(run/'predictions.npz');cells=core.read(run/'cells.json')
    names=list(dict.fromkeys(n for n,_,_,_ in core.policies(p)))
    summary={}
    for condition in p['conditions']:
        summary[condition]={}
        for name in names:
            rr=[r for r in detail if r['condition']==condition and r['policy']==name];assert len(rr)==18
            mm={k:float(np.mean([r[k] for r in rr])) for k in rr[0] if k not in ['class_name','seed','condition','policy']}
            for k in ['new_FN','rescued_FN','new_FP','small_hit_count_decrease_images','selected_rescued_FN','unselected_rescued_FN','selected_new_FN','unselected_new_FN','second_measurement_rescued_FN','second_measurement_new_FN']:
                mm[k+'_sum_repeated_seeds']=sum(r[k] for r in rr)
            for metric_name in ['recall','fpr','joint_small_hit_rate']:
                mm['class_'+metric_name]=[float(np.mean([r[metric_name] for r in rr if r['class_name']==c])) for c in p['classes']]
                mm['seed_'+metric_name]=[float(np.mean([r[metric_name] for r in rr if r['seed']==s])) for s in p['seeds']]
            summary[condition][name]=mm
    ci={};index=names.index('discrepancy_25');tail=.05/(2*8)
    for c in p['primary_contrasts']:
        metric_name,other=c['metric'],c['comparator'];column={'recall':0,'joint_small_hit_rate':2,'small_image_recall':3}[metric_name]
        ci[f'{metric_name}:vs:{other}']=np.quantile(boot[:,index,column]-boot[:,names.index(other),column],[tail,1-tail]).tolist()
    manifest=core.read(core.ROOT/'research/outputs/course_p1p2/manifest.json')
    labels={r['image']:bool(r['label']) for r in manifest['samples']};unique=set();checks=0;maxerr=0.
    old={(r['class_name'],int(r['seed']),r['condition'],r['arm']):r for r in core.rows(core.AF/'per_class.csv')}
    for cell in cells:
        cls,seed,condition=cell['class_name'],cell['seed'],cell['condition'];ids=cell['ids'];y=np.array([labels[i] for i in ids])
        for policy,arm in [('none','AD_P'),('full','Amulti')]:
            ev=events[cell['key']+'|'+policy];want=old[cls,seed,condition,arm]
            for k,v in [('recall',ev[y,0].mean()),('fpr',ev[~y,0].mean()),('joint_tp',ev[:,2].sum())]:
                error=abs(float(want[k])-v);maxerr=max(maxerr,error);assert error<1e-12;checks+=1
            assert np.array_equal(ev[:,0],predictions[cell['key']+'|'+policy][1]);checks+=1
        if condition=='clean':
            a=events[cell['key']+'|none'][:,0].astype(bool);b=events[cell['key']+'|full'][:,0].astype(bool)
            unique.update((cls,image) for image,yes in zip(ids,y & ~a & b) if yes)
    oo=[r for r in oracles if r['condition']=='clean']
    oracle=dict(mean_recall_gain=float(np.mean([r['recall_gain'] for r in oo])),mean_joint_small_gain=float(np.mean([r['joint_small_gain'] for r in oo])),pooled_baseFN_secondTP=len(unique),repeated_seed_baseFN_secondTP=sum(r['baseFN_secondTP'] for r in oo),unique_opportunity_ids=sorted(unique),scope=p['oracle']['scope'])
    verdict=core.decision(summary,ci,oracle,{k:v['passed'] for k,v in support.items()},p)
    payload=dict(decision=verdict,metrics=summary,simultaneous_ci=ci,oracle_clean=oracle,policies=names,
        preflight=dict(identity_metric_checks=checks,max_error=maxerr,scope='receipt reconstructed from saved endpoints; independently recheck raw inputs'),
        original_execution=core.read(run/'execution.json'),protocol_sha256=core.sha(core.HOME/'protocol.json'),source_sha256=core.sha(Path(core.__file__)),
        recovered_after='numpy scalar JSON serialization error after original numerical computation',
        limits=['Fixed old development samples, classes and references; no population or selection-adjusted CI','No new inference or timing; queue rate is not FLOPs or latency savings','No mixed-map pixel AP/AUPRO; component identity unavailable','Random average over100 fixed hash policies is not100 datasets','Batch composition dependence; no conformal guarantee'])
    encoded=json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False,default=native)+'\n'
    (result/'summary.json').write_text(encoded)
    assert all(core.sha(run/n)==h for n,h in before.items())
    core.write(run/'recovery.json',dict(status='RECOVERED_FROM_SAVED_ARRAYS',input_sha256=before,input_bytes_unchanged=True,
        recovery_script_sha256=core.sha(Path(__file__)),elapsed_seconds=time.monotonic()-start,new_scoring_runs=0,new_bootstrap_draws=0,new_encoder_forwards=0,
        scientific_thresholds_changed=False,original_exit_code=1,summary_sha256=core.sha(result/'summary.json')))
    core.write(result/'files.json',{x.name:core.sha(x) for x in result.iterdir() if x.is_file() and x.name!='files.json'})
    print(json.dumps(dict(status=verdict['status'],oracle={k:v for k,v in oracle.items() if k!='unique_opportunity_ids'},ci=ci),indent=2,default=native))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);args=ap.parse_args();main(args.run)
