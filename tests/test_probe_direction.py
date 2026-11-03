import numpy as np
from scripts.research.analyze_probe_direction import source_mean,summarize_loss,gain


def test_equal_source_weight_with_unequal_stratum_rows():
    v=np.array([[1.,100.],[3.,5.]])
    mask=np.array([[True,False],[True,True]])
    np.testing.assert_array_equal(source_mean(v,mask),[1.,4.])
    loss={k:v for k in ('simple','probe','shuffle','zero','train_mean')}
    r=summarize_loss(loss,mask)
    assert r['mae']['simple']==2.5
    assert r['relative_gain']==0
    assert r['source_count']==2


def test_empty_source_excluded_from_stratum_only_and_zero_denominator():
    v=np.array([[1.,2.],[3.,5.]])
    mask=np.array([[False,False],[True,True]])
    np.testing.assert_array_equal(source_mean(v,mask),[4.])
    assert gain(0,1) is None
    assert gain(2,1)==.5
