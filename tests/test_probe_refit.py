import numpy as np
from research.diagnostics.probe_refit import group_folds, tune_lambda, fit_ridge, summarize


def test_grouped_folds_are_balanced_and_do_not_depend_on_input_order():
    names=[f'image{i}' for i in range(24)]
    a=group_folds(names,17,4,'test');b=group_folds(names[::-1],17,4,'test')
    assert a==b and all(list(a.values()).count(k)==6 for k in range(4))


def test_nested_selection_keeps_whole_sources_and_uses_larger_lambda_on_tie():
    x=np.repeat(np.arange(6)[:,None],2,axis=0).astype(float)
    groups=np.repeat(np.array([f'g{i}' for i in range(6)]),2)
    inner={f'g{i}':i%3 for i in range(6)};seen=[]
    def checked_fit(a,y,b,penalty):
        assert set(a[:,0]).isdisjoint(set(b[:,0]))
        seen.append((len(a),len(b)))
        return fit_ridge(a,y,b,penalty)
    chosen,loss=tune_lambda(x,np.ones(12),groups,inner,[.01,.1,1,10],checked_fit)
    assert chosen==10 and loss==[0,0,0,0] and len(seen)==12


def test_summary_averages_absolute_losses_not_ensemble_predictions():
    # Predictions cancel across repeats; individual model errors must not disappear.
    target=np.zeros((4,2,24,8));pred=np.ones((4,3,2,3,3,2,24,8))
    pred[:,1]*=-1
    out=summarize(pred,target,['a','b','c','d'],[17,29,43])
    assert out['recipes']['dedup_nested']['same']['class_results']['a']['mae']['probe']==1
    assert out['exploration_flag']=='NO_CONSISTENT_EXPLORATORY_SIGNAL'


def test_outer_state_reproduces_predictions_with_training_only_scaling():
    x=np.array([[0,1],[1,1],[2,1.]]);y=np.array([1,2,4.]);z=np.array([[100,1.]])
    pred,s=fit_ridge(x,y,z,.1,return_state=True)
    assert s['mean']==[1,1] and s['std'][1]==1
    independent=(z-np.array(s['mean']))/np.array(s['std'])@np.array(s['coefficient'])+s['intercept']
    assert np.allclose(pred,independent)
