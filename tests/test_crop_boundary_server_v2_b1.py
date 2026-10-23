"""Synthetic adapter safety tests; no real images/maps/model/GPU evaluation."""
import copy
import importlib.util
from pathlib import Path
import types
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('b1_server_v2_tested', ROOT/'scripts/crop_boundary_server_v2/evaluate_b1.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def group():
    index = [dict(class_name='capsules',seed=17,image=f'normal{i}',condition='clean',group='normal_fit') for i in range(2)]
    scores = [dict(**r,index=i,scores={a:float(i) for a in mod.ARMS}) for i,r in enumerate(index)]
    params = dict(arms={a:dict(threshold=.5) for a in mod.ARMS})
    return index,scores,params


def normal():
    return dict(status='PASS',test_forward_calls=0,protocol_sha256='p',adapter_sha256='s',
                feature_checks=[dict(image=f'normal{i}',feature_max_error=1e-6,mask_disagreement=0) for i in range(4)],
                clean_native_max_error=1e-6,
                parities=[dict(class_name=c,seed=s,normal_rows=100,score_max_error=1e-6,threshold_max_error=1e-6,decision_mismatches=0)
                          for c in ('capsules','chewinggum') for s in (17,29,43)])


def test_complete_score_matrix_passes_without_changing_parameters():
    old=group(); new=copy.deepcopy(old)
    result=mod.compare_group(*new,*old)
    assert result == dict(records=2,score_max_error=0.,threshold_max_error=0.,decision_mismatches=0)
    assert old == new


@pytest.mark.parametrize('cause', ['order','missing_arm','score','threshold','nan','decision'])
def test_incomplete_or_changed_scores_fail_closed(cause):
    old=group(); new=copy.deepcopy(old)
    a=sorted(mod.ARMS)[0]
    if cause=='order': new[0].reverse()
    elif cause=='missing_arm': del new[1][0]['scores'][a]
    elif cause=='score': new[1][0]['scores'][a]=.001
    elif cause=='threshold': new[2]['arms'][a]['threshold']=.501
    elif cause=='nan': new[1][1]['scores'][a]=float('nan')
    else:
        old[1][0]['scores'][a]=old[2]['arms'][a]['threshold']
        new[1][0]['scores'][a]=new[2]['arms'][a]['threshold']+1e-6
    with pytest.raises(ValueError): mod.compare_group(*new,*old)


def test_normal_gate_requires_full_pretest_matrix():
    r=normal(); mod.normal_gate(r,'p','s')
    for cause in ('posttest','partial','feature','keep','normal','threshold'):
        r=normal()
        if cause=='posttest': r['test_forward_calls']=1
        elif cause=='partial': r['parities'].pop()
        elif cause=='feature': r['feature_checks'][0]['feature_max_error']=2e-5
        elif cause=='keep': r['feature_checks'][0]['mask_disagreement']=1
        elif cause=='normal': r['parities'][0]['normal_rows']=99
        else:r['parities'][0]['threshold_max_error']=2e-4
        with pytest.raises(ValueError): mod.normal_gate(r,'p','s')


def test_routes_only_precise_capsules_rawmaps_and_original_masks(tmp_path):
    router=mod.InputRoots(tmp_path/'rebuilt',tmp_path/'original/evaluation/masks.npz')
    assert router/'evaluation/masks.npz' == tmp_path/'original/evaluation/masks.npz'
    assert router/'groups/capsules_s43/rawmaps.npy' == tmp_path/'rebuilt/groups/capsules_s43/rawmaps.npy'
    for p in ('../rawmaps.npy','groups/chewinggum_s17/rawmaps.npy','evaluation/index.json'):
        with pytest.raises(ValueError): router/p


def test_missing_corrupt_and_unsafe_artifacts_rejected(tmp_path):
    p=tmp_path/'a'; p.write_text('valid')
    assert mod.hash_check(p,mod.sha(p)) == mod.sha(p)
    with pytest.raises(ValueError): mod.hash_check(p,'wrong')
    with pytest.raises(ValueError): mod.hash_check(tmp_path/'missing','x')
    with pytest.raises(ValueError): mod.safe_file(tmp_path,'../outside')


def test_both_histogram_estimates_retained_without_recomputing_values():
    class Dummy:
        def __init__(self,lo,hi,n):self.n=n; self.count=0
        def add(self,*args):self.count+=1
        def result(self):return dict(pixel_ap=.5,regions=self.count)
    wrapped, records=mod.recording_metrics(types.SimpleNamespace(PixelHistogram=Dummy))
    for bins in (65536,131072):
        h=wrapped.PixelHistogram(-1,2,bins); h.add(None); assert h.result()['pixel_ap']==.5
    cells=mod.join_histograms([dict(seed=17,condition='clean',arm='HiFusion',view='end_to_end',passed=True)],records)
    assert [x['bins'] for x in cells[0]['estimates']]==[65536,131072]
    assert all(x['metrics']['regions']==1 for x in cells[0]['estimates'])
    with pytest.raises(ValueError): mod.join_histograms([{}],records[:1])


def test_original_spatial_formula_and_suppression_denominators_unchanged():
    import numpy as np
    s=importlib.util.spec_from_file_location('b1_frozen_synthetic',mod.OLD_EVALUATOR)
    old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
    maps=old.map_set(np.stack([np.ones((448,448)),np.zeros((448,448)),np.ones((448,448))]),{a:dict(iqr=1.) for a in 'WHL'})
    assert np.array_equal(maps['HiFusion'],maps['BoundaryDetect_HiMap'])
    assert maps['BoundaryWhole'][0,0]==1 and maps['BoundaryWhole'][30,30]==.5
    source=dict(edge_GT_pixels='10',edge_TP_pixels='4',edge_image='True',edge_any_hit='True',all_GT_pixels='25',all_TP_pixels='7')
    missed=old.localization_counts(source,False)
    assert missed['edge_TP_pixels']==missed['all_TP_pixels']==0
    assert missed['edge_GT_pixels']==10 and missed['all_GT_pixels']==25


def test_real_histogram_wrapper_preserves_exact_kernel_values_and_hidden_GT():
    import numpy as np
    s=importlib.util.spec_from_file_location('b1_real_metric_synthetic',mod.OLD_EVALUATOR)
    old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
    kernel=old.kernel(); wrapped,records=mod.recording_metrics(kernel)
    gt=np.array([[1,0],[0,0]],dtype=bool)
    _,n,_,weights=kernel.components(gt)
    for bins in (65536,131072):
        plain=kernel.PixelHistogram(-1.,2.,bins); observed=wrapped.PixelHistogram(-1.,2.,bins)
        for h in (plain,observed):
            h.add(np.full((2,2),-1.),gt,weights,n)
            h.add(np.full((2,2),2.),np.zeros((2,2),bool),np.array([]),0)
        expected=plain.result(); actual=observed.result()
        assert actual==expected
        assert actual['anomaly_pixels']==1 and actual['regions']==1 and actual['pixel_ap']==.125
    assert len(records)==2
