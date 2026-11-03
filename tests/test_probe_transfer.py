"""CPU regression contracts for the bounded transfer screen; no dataset/model calls."""
import json
import numpy as np
import pytest
from research.diagnostics.probe_transfer import anchors, edited, ridge_predict, cluster_interval, verdict
from scripts.research.run_probe_transfer import ForwardLedger


def test_forward_attempt_is_charged_before_failure_and_cap_is_hard(tmp_path):
    ledger=ForwardLedger(tmp_path/'ledger.jsonl',2)
    ledger.reserve('failed encoder attempt')
    assert json.loads(ledger.path.read_text())['n']==1
    ledger.reserve('next attempt')
    with pytest.raises(RuntimeError,match='HARD_FORWARD_CAP'):
        ledger.reserve('forbidden third')
    ledger.f.close()
    assert len(ledger.path.read_text().splitlines())==2
    with pytest.raises(RuntimeError,match='No automatic replay'):
        ForwardLedger(ledger.path,2)


def test_ridge_intercept_is_unpenalized_and_constant_feature_safe():
    x=[[0,9],[1,9],[2,9]]
    baseline=ridge_predict(x,[2,4,6],[[1,9]],.1)
    shifted=ridge_predict(x,[102,104,106],[[1,9]],.1)
    assert baseline[0]==pytest.approx(4)
    assert shifted[0]-baseline[0]==pytest.approx(100)


def test_editor_respects_native_roi_and_invalid_anchor_identity():
    rgb=np.random.default_rng(7).integers(0,256,(560,672,3),dtype=np.uint8)
    aa=anchors(np.ones((32,32),bool))
    assert len(aa)==4 and all(a['valid'] for a in aa)
    for family,amp in [('line',16),('chroma',16),('shift',.5),('flip',1)]:
        changed,meta=edited(rgb,aa[0],family,amp,'test')
        l,t,r,b=meta['native_box']
        outside=np.any(changed!=rgb,axis=2); outside[t:b,l:r]=False
        assert not outside.any()
        assert np.any(changed!=rgb)
    invalid=anchors(np.zeros((32,32),bool))[0]
    assert np.array_equal(edited(rgb,invalid,'flip',1,'test')[0],rgb)


def test_cluster_ci_equal_class_weight_not_row_weight():
    # Constant source effects in each class: unequal source count must not alter macro weight.
    ci=cluster_interval([[1]*3,[3]*7],17,100)
    assert ci==[2,2]


def test_uncertain_interval_is_not_negative_result_or_replacement_gate():
    assert verdict([-.1,.3])=='INCONCLUSIVE'
    assert verdict([.001,.002])=='PREDICTIVE_INCREMENT_SUPPORTED'
    assert verdict([-.2,0])=='NOT_SUPPORTED_CURRENT_DESIGN'
