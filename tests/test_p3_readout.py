import numpy as np
import pytest
from sklearn.metrics import roc_auc_score, average_precision_score
from research.course.p3_readout import fit_scale, local_readouts, scores, normal_threshold, weighted_metrics, paired_weights


def test_rank_strict_ties_and_insufficient_budget():
    assert normal_threshold(np.arange(50)) == 48
    assert normal_threshold(np.ones(50)) == 1
    assert not (np.ones(50)>normal_threshold(np.ones(50))).any()
    with pytest.raises(ValueError): normal_threshold([0])


def test_constant_scale_floor_is_finite_and_no_clipping():
    f=fit_scale(np.ones(50));assert f['floor_triggered'] and f['scale']==1e-6
    s,zg,zl=scores([2.],[3.],[1.],{'global':f,'local':f})
    assert zg[0]==1e6 and zl[0]==2e6 and s['P'][0]==2e6


def test_readout_floor_and_map_unchanged():
    a=np.arange(201,dtype=np.float32).reshape(3,67);before=a.copy()
    assert local_readouts(a)==(200.,199.5)
    np.testing.assert_array_equal(a,before)
    assert local_readouts(np.array([1.,2.]))==(2.,2.)


def test_weighted_bootstrap_matches_sklearn_with_ties_and_zero_weights():
    y=np.array([0,1,0,1,0,1,0,1]);s=np.array([0,0,.2,.2,.4,.8,.8,.9])
    w=paired_weights(y,30,np.random.default_rng(4));values=weighted_metrics(y,s,.4,w)
    for i,ww in enumerate(w):
        assert abs(values[i,0]-roc_auc_score(y,s,sample_weight=ww))<1e-12
        assert abs(values[i,1]-average_precision_score(y,s,sample_weight=ww))<1e-12
        assert abs(values[i,2]-np.average(s[y==0]>.4,weights=ww[y==0]))<1e-12
        assert abs(values[i,3]-np.average(s[y==1]>.4,weights=ww[y==1]))<1e-12


def test_fixed_fit_does_not_depend_on_other_queries_and_affine_invariance():
    f={'global':fit_scale(np.arange(50.)), 'local':fit_scale(np.arange(50.)*.01)}
    a,_,_=scores([.1,1.],[.2,.3],[.1,.2],f)
    b,_,_=scores([.1,1.,10000],[.2,.3,-10000],[.1,.2,10],f)
    np.testing.assert_array_equal(a['P'],b['P'][:2])
    y=np.array([0,1,0,1]);s=np.array([0,1,1,2.]);w=np.ones((1,4))
    np.testing.assert_allclose(weighted_metrics(y,s,1,w),weighted_metrics(y,(s-3)/2,-1,w))
