"""Small regressions for quota, calibration and stochastic joint endpoints."""
import importlib.util
import copy
import json
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('reinspect',Path(__file__).resolve().parents[1]/'scripts/research/run_selective_reinspection.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_quota_ties_order_and_nested_budgets():
    ids=['Normal/a','Anomaly/b','Normal/c','Anomaly/d','Normal/e']
    x=np.ones(5);a=m.quota_mask(x,ids,.4,'fixed')
    order=np.array([4,2,0,3,1]);b=m.quota_mask(x[order],[ids[i] for i in order],.4,'fixed')
    assert np.array_equal(b,a[order]) and a.sum()==2
    assert np.all(a<=m.quota_mask(x,ids,.8,'fixed'))
    assert not m.quota_mask(x,ids,0,'fixed').any()


def test_priority_and_floored_quota():
    mask=m.quota_mask([1,8,3,4,9,0],list('abcdef'),.25,'s')
    assert mask.sum()==1 and mask[4]


def test_rank49_strict_ties():
    v=np.arange(50,dtype=float)
    assert m.threshold(v)==48
    assert (v>m.threshold(v)).sum()==1
    v[-2:]=48
    assert (v>m.threshold(v)).sum()==0


def test_scaling_keeps_branch_endpoint_decisions():
    f=m.scaler(np.arange(50));cal=np.arange(50)*3.1
    assert np.array_equal(cal>m.threshold(cal),m.standard(cal,f)>m.threshold(m.standard(cal,f)))
    assert np.isfinite(m.standard([0,1],m.scaler(np.ones(50)))).all()


def test_random_joint_events_cannot_multiply_marginals():
    route=np.array([0,1]);pred=np.array([0,1]);h0,h1=2,5
    joint=(route*pred).mean()*h1+((1-route)*pred).mean()*h0
    assert joint==2.5
    assert joint!=pred.mean()*(route.mean()*h1+(1-route.mean())*h0)


def test_fixed_oracles_separate_objectives_and_quota():
    y=np.array([0,1,1,1],bool);d0=np.array([0,0,0,1],bool);d1=np.array([1,1,1,0],bool)
    o=m.oracle_fixed(y,d0,d1,np.array([0,0,0,2]),np.array([0,2,5,0]),.25)
    assert o['recall_gain']==1/3 and o['baseFN_secondTP']==2
    assert o['added_small_hits']==5 and o['small_routes_used']==1


def test_probability_metric_and_small_denominator():
    y=np.array([0,1,1],bool);small=np.array([0,2,1]);ev=np.zeros((3,16))
    ev[:,0]=[.2,1,.5];ev[:,1]=[0,1,.5];ev[:,2]=[0,1,.5]
    v=m.metric(ev,y,small,np.array([0,3,1]))
    assert v['recall']==.75 and v['fpr']==.2 and v['joint_small_hit_rate']==.5


def test_bootstrap_shared_policies_give_zero_difference():
    p={'bootstrap_seed':7,'bootstrap_draws':100,'classes':['x']}
    y=np.array([0,0,1,1,1],bool);sm=np.array([0,0,1,2,1.])
    v=np.zeros((5,2,8));v[:,:,0]=np.array([0,.2,.5,1,0])[:,None];v[:,:,1]=sm[:,None]*v[:,:,0]
    out=m.bootstrap({'x':v},{'x':y},{'x':sm},p,['a','b'])
    np.testing.assert_array_equal(out[:,0],out[:,1])
    assert np.isfinite(out).all()


def test_small_loss_expected_event_matches_each_realization():
    h0=np.array([2,1,0]);h1=np.array([1,3,2]);d0=np.array([1,1,0])
    routes=np.array([[1,0,1],[0,1,0],[1,1,0]],bool)
    preds=np.array([[1,0,1],[0,1,1],[1,1,0]],bool)
    rpos=(routes*preds).mean(0);bpos=((~routes)*preds).mean(0);pred=preds.mean(0)
    formula=(d0*h0>0)*(bpos*(h0<d0*h0)+rpos*(h1<d0*h0)+(1-pred))
    brute=(preds*np.where(routes,h1,h0)<d0*h0).mean(0)
    np.testing.assert_allclose(formula,brute)


def test_gates_do_not_promote_fpr_tradeoff_or_diagnostic_budget():
    p=json.loads((m.HOME/'protocol.json').read_text())
    cell=lambda recall:dict(recall=recall,fpr=.05,joint_small_hit_rate=recall-.1,
        class_recall=[recall]*6,class_fpr=[.05]*6,seed_recall=[recall]*3)
    summary={c:{'none':cell(.7),'discrepancy_25':cell(.75),'random_25':cell(.71),'margin_25':cell(.74)} for c in p['conditions']}
    ci={f"{r['metric']}:vs:{r['comparator']}":[.001,.10] for r in p['primary_contrasts']}
    oracle={'mean_recall_gain':.05,'pooled_baseFN_secondTP':25}
    good=m.decision(summary,ci,oracle,{'support':True},p)
    assert good['status']=='ELIGIBLE_FOR_INDEPENDENT_CONFIRMATION_ONLY'
    bad=copy.deepcopy(summary);bad['bright_130']['discrepancy_25']['fpr']=.071
    assert m.decision(bad,ci,oracle,{'support':True},p)['status']=='TRADEOFF_STOP'
    assert m.decision(summary,ci,oracle,{'support':False},p)['status']=='INCONCLUSIVE_STOP'
    oracle['pooled_baseFN_secondTP']=19
    assert m.decision(summary,ci,oracle,{'support':True},p)['status']=='NO_FIXED_BRANCH_OPPORTUNITY_STOP'


def test_missing_small_or_normal_support_stops_before_division():
    p=json.loads((m.HOME/'protocol.json').read_text())
    assert not m.endpoint_support(np.array([True]*100),np.ones(100),p)['passed']
    assert not m.endpoint_support(np.array([False]*50+[True]*100),np.zeros(150),p)['passed']
    assert m.endpoint_support(np.array([False]*50+[True]*100),np.array([0]*50+[1]*100),p)['passed']
