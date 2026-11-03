"""Independent CPU audit primitives; no producer imports or data access.

These helpers are prepared before results arrive. Artifact schema, hash-key
serialization and the complete gate table must be frozen before the main audit.
"""
import math
import numpy as np


def linear_quantile(values, fraction):
    a = sorted(float(x) for x in values)
    i = (len(a)-1)*fraction
    lo, hi = math.floor(i), math.ceil(i)
    return a[lo]+(i-lo)*(a[hi]-a[lo])


def robust_fit(values, floor=1e-12):
    assert len(values) == 50 and np.isfinite(values).all()
    median = linear_quantile(values, .5)
    raw_iqr = linear_quantile(values, .75)-linear_quantile(values, .25)
    return dict(median=median, raw_iqr=raw_iqr, scale=max(raw_iqr,floor), floor_used=raw_iqr<floor)


def standardized(values, fit):
    return (np.asarray(values,dtype=float)-fit['median'])/fit['scale']


def threshold49(scores):
    assert len(scores)==50 and np.isfinite(scores).all()
    return float(sorted(scores)[48])


def quota_mask(priority, tie_keys, count):
    """Priority descending; tie_keys already serialized and hashed by schema."""
    assert len(priority)==len(tie_keys) and 0<=count<=len(priority)
    assert len(set(tie_keys))==len(tie_keys)
    order=sorted(range(len(priority)),key=lambda i:(-float(priority[i]),tie_keys[i]))
    route=np.zeros(len(priority),dtype=bool);route[order[:count]]=True
    return route


def joint_outcomes(predictions, routes, base_small_hits, second_small_hits,
                   base_any_hit, second_any_hit, base_predictions):
    """Arrays [replicate,image]. Average only AFTER joint events/counts."""
    prediction=np.asarray(predictions,dtype=bool)
    route=np.asarray(routes,dtype=bool)
    assert prediction.shape==route.shape and prediction.ndim==2
    bsmall,ssmall=np.asarray(base_small_hits),np.asarray(second_small_hits)
    base_joint=np.asarray(base_predictions,dtype=bool)*bsmall
    selected_small=np.where(route,ssmall[None,:],bsmall[None,:])
    selected_any=np.where(route,np.asarray(second_any_hit)[None,:],np.asarray(base_any_hit)[None,:])
    joint_small=prediction*selected_small
    return dict(prediction=prediction.mean(0),route=route.mean(0),
                joint_small=joint_small.mean(0),
                joint_any=(prediction*selected_any).mean(0),
                small_hit_count_decrease=(joint_small<base_joint[None,:]).mean(0),
                selected_rescue=(prediction & ~np.asarray(base_predictions)[None,:] & route).mean(0),
                unselected_rescue=(prediction & ~np.asarray(base_predictions)[None,:] & ~route).mean(0),
                selected_new_negative=(~prediction & np.asarray(base_predictions)[None,:] & route).mean(0),
                unselected_new_negative=(~prediction & np.asarray(base_predictions)[None,:] & ~route).mean(0))


def rates(outcome, labels, small_regions):
    labels=np.asarray(labels,dtype=bool);regions=np.asarray(small_regions)
    small=regions>0
    assert labels.any() and (~labels).any() and small.any()
    assert not np.any(small&~labels)
    return dict(recall=float(outcome['prediction'][labels].mean()),
                fpr=float(outcome['prediction'][~labels].mean()),
                small_image_recall=float(outcome['prediction'][small].mean()),
                joint_small_hit_rate=float(outcome['joint_small'].sum()/regions.sum()),
                joint_image_hit_rate=float(outcome['joint_any'][labels].mean()),
                route_fraction=float(outcome['route'].mean()))


def self_test():
    fit=robust_fit(np.arange(50.))
    assert fit['median']==24.5 and fit['raw_iqr']==24.5
    assert threshold49(np.arange(50.))==48.
    # Monotone affine normalization must preserve none/full endpoint decisions.
    query=np.array([0.,48.,49.,50.])
    assert np.array_equal(query>48,standardized(query,fit)>threshold49(standardized(np.arange(50.),fit)))
    route=quota_mask([1.,1.,0.],['b','a','c'],1)
    assert route.tolist()==[False,True,False]
    # Product of marginal averages is not the expectation of a joint outcome.
    out=joint_outcomes([[True],[False]],[[True],[False]],[0],[2],[False],[True],[False])
    assert out['joint_small'][0]==1.
    wrong=out['prediction'][0]*(out['route'][0]*2)
    assert wrong==.5
    assert robust_fit(np.ones(50))['floor_used']
    print('REINSPECTION_INDEPENDENT_PRIMITIVES_SELF_TEST_PASS')


if __name__=='__main__': self_test()
