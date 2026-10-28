import itertools
import numpy as np
import pytest
from research.diagnostics.budget_ranking import observed, integrated, subset_probability, supported, decide


@pytest.mark.parametrize('alpha',[.1,.05])
@pytest.mark.parametrize('smooth',[False,True])
def test_exact_integration_matches_exhaustive_subsets_with_ties(alpha,smooth):
    cal=np.array([0.,1.,1.,2.,3.,3.]);query=np.array([-.5,0.,1.,1.5,3.,4.])
    for n in (1,3,5,6):
        exact=np.mean([observed(cal[list(ix)],query,alpha,smooth) for ix in itertools.combinations(range(6),n)],axis=0)
        np.testing.assert_allclose(integrated(cal,query,n,alpha,smooth),exact,atol=1e-13)


def test_resolution_and_strict_ties():
    assert observed(np.arange(8),[100.],.1)[0]==0
    assert observed(np.arange(9),[100.],.1)[0]==1
    assert observed(np.arange(9),[8.],.1)[0]==0
    assert observed(np.arange(19),[100.],.05)[0]==1
    assert observed(np.arange(18),[100.],.05)[0]==0
    assert observed(np.ones(19),[1.],.05,True)[0]==pytest.approx(.05)


@pytest.mark.parametrize('N,n,alpha',[(11,9,.1),(12,10,.1),(21,19,.05),(22,20,.05)])
def test_nontrivial_deterministic_subset_integration(N,n,alpha):
    cal=np.arange(float(N));query=np.array([n-.5,N+.5])
    exact=np.mean([observed(cal[list(ix)],query,alpha) for ix in itertools.combinations(range(N),n)],axis=0)
    assert 0<exact[0]<1 and exact[1]==1
    np.testing.assert_allclose(integrated(cal,query,n,alpha),exact,atol=1e-13)


def test_budget_twenty_grid_difference():
    # Anomaly above every calibration score: both can alarm, but attainable rank grids differ.
    assert 1/(16+1)<2/(20+1)
    for alpha in (.1,.05):
        for n in (16,20):
            cal=np.arange(100.)
            q=np.array([-1.,10.,50.,99.,101.])
            x=integrated(cal,q,n,alpha)
            assert np.all(np.diff(x)>=0)
            assert np.all((x>=0)&(x<=1))


def test_decision_preserves_same_baseline_and_early_failures():
    gates=dict(max_macro_fpr=.12,max_class_fpr=.2,max_macro_fpr_gap=.02,min_tpr_gap=.03,
        min_supporting_classes=4,min_supporting_reference_seeds=2,min_deployment_reversal_fraction=.8,min_reversal_budgets=2)
    def cell(sign):
        return dict(tpr_gap=sign*.1,fpr=[.08,.08],fpr_gap=0.,class_fpr_max=[.1,.1],class_tpr_gaps=[sign*.1]*6,seed_tpr_gaps=[sign*.1]*3)
    p=dict(gates=gates,budgets=[20,40,60]);ss={};ci={};st={}
    for mode in ('deterministic','smoothed'):
        ss[mode]={'free':cell(1),**{str(b):cell(-1) for b in p['budgets']}}
        ci[mode]={'free':[.05,.15],**{str(b):[-.15,-.05] for b in p['budgets']}}
        st[mode]={str(b):1. for b in p['budgets']}
    assert decide({'ok':True},{'ok':True},ss,ci,st,p)['status']=='ELIGIBLE_FOR_INDEPENDENT_CONFIRMATION_ONLY'
    ss['smoothed']['free']=cell(-1);ci['smoothed']['free']=[-.15,-.05]
    for b in p['budgets']:ss['smoothed'][str(b)]=cell(1);ci['smoothed'][str(b)]=[.05,.15]
    assert decide({'ok':True},{'ok':True},ss,ci,st,p)['status']=='INCONCLUSIVE_STOP'
    assert decide({'ok':False},{'ok':True},ss,ci,st,p)['status']=='INVALID_STOP'
    assert decide({'ok':True},{'ok':False},ss,ci,st,p)['status']=='INCONCLUSIVE_STOP'


def test_risk_acceptability_is_not_risk_matching():
    g=dict(max_macro_fpr=.12,max_class_fpr=.2,max_macro_fpr_gap=.02,min_tpr_gap=.03,min_supporting_classes=4,min_supporting_reference_seeds=2)
    s=dict(tpr_gap=.1,fpr=[.11,.04],fpr_gap=.07,class_fpr_max=[.15,.1],class_tpr_gaps=[.1]*6,seed_tpr_gaps=[.1]*3)
    assert supported(s,[.05,.15],g)==dict(risk=False,direction=True,sign=1)


def test_synthetic_end_to_end_preserves_seed_and_deployment_axes(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts.research import run_budget_ranking as runner
    p=json.loads(runner.PROTOCOL.read_text())
    p['classes']=['synthetic'];p['calibration']['repeats']=3;p['bootstrap']['draws']=10
    samples=[dict(image=f'cal{i:03}',class_name='synthetic',role='calibration',label=0) for i in range(100)]
    samples += [dict(image=f'test{i:03}',class_name='synthetic',role='test',label=int(i>=50)) for i in range(150)]
    manifest=dict(samples=samples)
    records={}
    for config in ['ac_common448']+[f'ad_common448_k4_s{s}' for s in p['seeds']]:
        for i,sample in enumerate(samples):
            records[config,sample['image']]=dict(score=float((i%100)/100+sample['label']*.3))
    original_read=runner.read
    monkeypatch.setattr(runner,'read',lambda path:manifest if path.name=='manifest.json' else original_read(path))
    monkeypatch.setattr(runner,'load',lambda a,p:records)
    monkeypatch.setattr(runner,'check',lambda a,p:dict(status='PREFLIGHT_PASS'))
    monkeypatch.setattr(runner,'seal',lambda :{})
    inp=tmp_path/'input';inp.mkdir();(inp/'receipt.json').write_text('{}')
    out=tmp_path/'result';runner.evaluate(SimpleNamespace(input=inp,output=out),p)
    with np.load(out/'deployments.npz') as z:
        x=z['0.1_deterministic']
        assert x.shape==(4,1,3,3,2,2)
        np.testing.assert_array_equal(x[0,0,0,:,0],np.repeat(x[0,0,0,:1,0],3,axis=0))
        np.testing.assert_array_equal(x[:,:,0,:,1],x[:,:,2,:,1])
    result=json.loads((out/'summary.json').read_text())
    assert all(result['engineering'].values())
    assert result['new_gpu_forwards']==0
