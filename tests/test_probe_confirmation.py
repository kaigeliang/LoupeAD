"""Regression checks for the prospective fixed-group estimand."""
import numpy as np
import pytest
from research.diagnostics.probe_confirmation import apply_state,relative_gain,paired_interval,summarize


def test_fixed_state_and_invalid_scale():
    state=dict(mean=[2,3],std=[2,1],coefficient=[4,2],intercept=1)
    assert apply_state(np.array([[4.,4.]]),state).tolist()==[7.]
    with pytest.raises(ValueError):apply_state(np.ones((1,2)),dict(state,std=[0,1]))


def test_ratio_of_means_and_paired_draws():
    simple=np.array([1.,9.]);probe=np.array([.5,8.5])
    assert relative_gain(simple,probe)==pytest.approx(.1)
    draws=np.array([[0,0],[1,1],[0,1]])
    expected=np.quantile([.5,1/18,.1],[.025,.975])
    np.testing.assert_allclose(paired_interval(simple,probe,draws),expected)
    with pytest.raises(ValueError):relative_gain([0],[0])


def test_absolute_loss_before_model_average_and_direction_switch():
    pred=np.zeros((12,2,3,2,3,8));target=np.zeros((2,3,8));target[1]=10
    for mode in range(2):
        for family in range(2):
            t=target[family if mode==0 else 1-family]
            for k in range(12):
                sign=1 if k%2 else -1
                pred[k,family,0,mode]=t+sign*2
                pred[k,family,1,mode]=t+sign
                pred[k,family,2,mode]=t+sign*3
    r=summarize(pred,target,['a','b','c'],17,100)
    assert r['status']=='PROSPECTIVE_SOURCE_INCREMENT_SUPPORTED'
    assert r['replacement']=='NOT_ASSESSED'
    for mode in ('same','cross'):
        assert r['metrics'][mode]['mae']==dict(simple=2.,probe=1.,shuffle=3.)
        assert r['metrics'][mode]['ci95']==[.5,.5]
        assert r['metrics'][mode]['source_wins']==3


def test_secondary_degenerate_does_not_override_primary():
    pred=np.zeros((12,2,3,2,3,8));targets=np.zeros((2,3,8))
    pred[:,:,0,1]=2;pred[:,:,1,1]=1
    r=summarize(pred,targets,['a','b','c'],17,100)
    assert r['status']=='PROSPECTIVE_SOURCE_INCREMENT_SUPPORTED'
    assert r['metrics']['same']['relative_improvement'] is None
    assert r['metrics']['cross']['shuffle_relative'] is None
    pred[:,:,0,1]=0
    with pytest.raises(ValueError):summarize(pred,targets,['a','b','c'],17,100)
