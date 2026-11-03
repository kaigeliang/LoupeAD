import numpy as np
import pytest
from research.diagnostics.probe_calibration import objective,fit,apply,reference_state,references,summarize
from research.diagnostics.probe_refit import fit_ridge

CFG=dict(huber_delta=.1,optimizer=dict(maxiter=1000,maxfun=20000,maxls=40,ftol=1e-14,gtol=1e-8),gradient_accept=1e-5,bootstrap_seed=17,bootstrap_replicates=100)


def test_huber_gradient_and_unpenalized_intercept():
    f=np.array([[1.,1.],[2.,1.],[-1.,1.]])
    y=np.array([.03,2.,-1.]);theta=np.array([.2,.1]);eps=1e-6
    value,g=objective(theta,f,y,.3,'huber',.1)
    approx=[]
    for j in range(2):
        step=np.zeros(2);step[j]=eps
        approx.append((objective(theta+step,f,y,.3,'huber',.1)[0]-objective(theta-step,f,y,.3,'huber',.1)[0])/(2*eps))
    np.testing.assert_allclose(g,approx,atol=1e-8)


def test_raw_ridge_matches_previous_parameterization():
    rng=np.random.default_rng(19);x=rng.normal(size=(40,4));z=rng.normal(size=(10,4));y=rng.normal(size=40)+.5
    state=fit(x,y,np.ones(40),'raw_ridge',.1,CFG)
    np.testing.assert_allclose(apply(z,np.ones(10),state),fit_ridge(x,y,z,.1),atol=1e-12)


def test_energy_huber_zero_energy_and_scale_equivariance():
    rng=np.random.default_rng(7);x=rng.normal(size=(50,2));e=rng.uniform(.2,2,50);y=e*(.4+.1*x[:,0]);y[0]+=4
    a=fit(x,y,e,'energy_huber',.01,CFG);b=fit(x,3*y,e,'energy_huber',.01,CFG)
    np.testing.assert_allclose(apply(x,e,b),3*apply(x,e,a),atol=1e-7)
    np.testing.assert_array_equal(apply(x,np.zeros(50),a),np.zeros(50))
    before=apply(x[:1],e[:1],a);batch=apply(np.concatenate([x[:1],100*x[:1]]),np.r_[e[:1],100*e[:1]],a)
    assert before[0]==pytest.approx(batch[0])


def test_energy_reference_is_raw_mae_weighted_median():
    state=reference_state(np.array([0.,10.,20.]),np.array([1.,1.,10.]))
    assert state['energy_slope']==2.
    assert state['train_median']==10.
    r=references(np.array([0.,3.]),state)
    np.testing.assert_array_equal(r,[[0,0],[10,10],[0,6]])


def test_summary_absolute_errors_before_group_average():
    pred=np.zeros((3,2,4,3,2,4,8));ref=np.ones((3,2,3,2,4,8))*3;target=np.zeros((2,4,8))
    for k in range(3):
        sign=1 if k%2 else -1
        pred[k,:,:,0]=sign*2;pred[k,:,:,1]=sign;pred[k,:,:,2]=sign*3
    result=summarize(pred,ref,target,['a','b','c','d'],CFG)
    for mode in ('same','cross'):
        assert result['metrics'][mode]['recipes']['energy_huber']['probe_vs_simple']['relative_improvement']==.5
        assert result['metrics'][mode]['calibration_gain']['relative_improvement']==0


def test_degenerate_group_is_missing_not_infinite():
    pred=np.ones((3,2,4,3,2,4,8));pred[0,:,:,0]=0
    ref=np.ones((3,2,3,2,4,8));target=np.zeros((2,4,8))
    r=summarize(pred,ref,target,['a','b','c','d'],CFG)
    assert r['metrics']['cross']['recipes']['energy_huber']['model_group_gains'][0] is None
    import json
    json.dumps(r,allow_nan=False)
