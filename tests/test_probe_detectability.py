"""Regression checks for geometry, sign, ties, and scientific gate semantics."""
import numpy as np
from research.diagnostics.probe_detectability import anchors, edited, canonical, ecdf_midrank, auc, spearman, local_measure
from research.diagnostics.probe_detectability_eval import decide


def test_anchors_axis_order_and_invalid_quadrant():
    keep=np.zeros((32,32),bool);keep[3:9,20:27]=True
    a=anchors(keep)
    assert [s['valid'] for s in a]==[False,True,False,False]
    assert a[1]['col']>=20 and a[1]['row']<9
    l,t,r,b=a[1]['box'];assert l>t and r-l==b-t==28


def test_native_edit_identity_scope_and_challenge_flat():
    rgb=np.full((600,800,3),128,np.uint8)
    a=anchors(np.ones((32,32),bool))[0]
    sham,_=edited(rgb,a,'sham',0,'normal');assert np.array_equal(rgb,sham)
    c,_=edited(rgb,a,'challenge',1.,'normal');assert np.array_equal(c,rgb)
    e,m=edited(rgb,a,'line',16,'normal');l,t,r,b=m['native_box']
    changed=np.any(e!=rgb,axis=2);mask=np.zeros(changed.shape,bool);mask[t:b,l:r]=True
    assert changed.any() and not np.any(changed&~mask)
    assert canonical(e).shape==(448,448,3)


def test_signed_response_and_localized_detection():
    rgb=np.full((448,448,3),100,np.uint8);e=rgb.copy();e[100:128,200:228]+=10
    base=np.full((448,448),.4);pred=base.copy();pred[100:128,200:228]=.2
    a=dict(valid=True,box=[200,100,228,128])
    m=local_measure(rgb,e,base,pred,base,pred,.1,.3,a,.2,.15)
    assert m['response']<0 and m['energy']>0
    assert not m['base_hit'] and m['target_hit'] and m['changed_pixels']==784
    m=local_measure(rgb,rgb,base,base,base,base,.1,.1,a,.2,.15)
    assert not m['informative'] and m['response'] is None


def test_tied_rank_and_nonidentifiable_statistics():
    assert ecdf_midrank([1,1,2,3],1)==.25
    assert auc([0,1],[1,1])==.5
    assert auc([0,1],[0,1])==1
    assert spearman([1,1,1],[1,2,3]) is None


def test_gate_order_does_not_convert_inconclusive_to_pass():
    t={'a':True};f={'a':False}
    assert decide(f,t,t,t)=='INVALID_STOP'
    assert decide(t,f,f,f)=='INCONCLUSIVE_STOP'
    assert decide(t,t,f,f)=='NO_GO_STOP'
    assert decide(t,t,t,f)=='INCONCLUSIVE_STOP'
    assert decide(t,t,t,t)=='STAGE_A_GO_FOR_STAGE_B_ONLY'
