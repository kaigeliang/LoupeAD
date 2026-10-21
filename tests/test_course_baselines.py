import json
from pathlib import Path
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score,average_precision_score
from research.course.metrics import threshold,PixelHistogram
from research.course.models import ConvAE


def test_normal_order_threshold_has_declared_rank():
    # n=100, alpha=.05 -> 96th order statistic, strict > leaves 4/100.
    normal=np.arange(100,dtype=float)
    t=threshold(normal)
    assert t==95 and (normal>t).sum()==4
    with pytest.raises(ValueError):threshold([1,2],.05)


def test_pixel_metrics_match_independent_ranking_oracles_with_ties():
    scores=np.array([[.1,.3,.7,.9],[.1,.3,.7,.9]])
    gt=np.array([[0,0,1,1],[0,1,0,1]],dtype=bool)
    metric=PixelHistogram(0,1,65536);metric.add(scores,gt);r=metric.result()
    assert abs(r['pixel_auroc']-roc_auc_score(gt.ravel(),scores.ravel()))<1e-12
    assert abs(r['pixel_ap']-average_precision_score(gt.ravel(),scores.ravel()))<1e-12


def test_perfect_localization_has_unit_pro_even_with_zero_fpr_vertical_segment():
    gt=np.zeros((8,8),bool);gt[1,1]=1;gt[5:7,5:7]=1
    h=PixelHistogram(0,1);h.add(gt.astype(float),gt);r=h.result()
    assert r['regions']==2
    assert abs(r['aupro_005']-1)<1e-12 and abs(r['aupro_030']-1)<1e-12


def test_manifest_disjoint_and_nested_reference_budgets():
    root=Path(__file__).resolve().parents[1]
    m=json.loads((root/'research/outputs/course_p1p2/manifest.json').read_text())
    for cls,s in m['classes'].items():
        pools=[set(s[x]) for x in ['train','validation','calibration','test']]
        assert sum(map(len,pools))==len(set.union(*pools))
        assert len(s['calibration'])==100 and len(s['validation'])==64
        for seed,refs in s['references'].items():
            for k in [1,2,4,8]:
                assert len(refs[str(k)])==k and set(refs[str(k)])<=set(s['train'])
                assert refs[str(k)]==refs['8'][:k]


def test_reconstruction_baseline_preserves_spatial_frame():
    import torch
    model=ConvAE().eval()
    with torch.no_grad():y=model(torch.zeros(1,3,448,448))
    assert y.shape==(1,3,448,448) and torch.isfinite(y).all()


def test_registration_warps_reference_into_query_frame():
    import cv2
    from research.course.models import align_template
    rng=np.random.default_rng(18)
    ref=np.zeros((448,448,3),np.float32)
    ref[80:340,100:320]=rng.random((260,220,3),dtype=np.float32)
    ref=cv2.GaussianBlur(ref,(11,11),2)
    query=cv2.warpAffine(ref,np.array([[1,0,10],[0,1,-6]],np.float32),(448,448),borderMode=cv2.BORDER_REFLECT_101)
    aligned,rho,warp,failure=align_template(ref,query)
    assert failure is None
    assert np.mean((aligned-query)**2)<.05*np.mean((ref-query)**2)


def test_artifact_storage_change_preserves_exact_array_values(tmp_path):
    rng=np.random.default_rng(21)
    data={'map':rng.random((448,448),dtype=np.float32),'native':rng.random((32,32),dtype=np.float32)}
    np.savez_compressed(tmp_path/'compressed.npz',**data)
    np.savez(tmp_path/'stored.npz',**data)
    with np.load(tmp_path/'compressed.npz') as a,np.load(tmp_path/'stored.npz') as b:
        for name in data:assert np.array_equal(a[name],b[name])


def test_resume_completed_ad_class_needs_no_model_or_raw_images(tmp_path,monkeypatch):
    # Reproduce the live resume failure: every query is already exported, so no
    # q tensor exists and no encoder/bank work should run at all.
    import importlib.util,hashlib
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('course_runner_resume_test',root/'scripts/course/run_baselines.py')
    runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
    monkeypatch.setattr(runner,'RUN',tmp_path)
    monkeypatch.setattr(runner,'progress',lambda *a,**k:None)
    def unexpected_model():raise AssertionError('Completed class must not load a model')
    monkeypatch.setattr(runner,'load_dino',unexpected_model)
    image='candle/Data/Images/Normal/example.JPG';cid='ad_common448_k1_s17'
    folder=tmp_path/'predictions'/cid/'candle';folder.mkdir(parents=True)
    stem=hashlib.sha256(image.encode()).hexdigest()[:20]
    array=folder/f'{stem}.npz';np.savez(array,map=np.zeros((448,448),np.float32))
    (folder/f'{stem}.json').write_text(json.dumps({'map_sha256':hashlib.sha256(array.read_bytes()).hexdigest()}))
    runner.run_ad({'shots':[1],'seeds':[17]}, {'classes':{'candle':{}},'samples':[{'class_name':'candle','role':'test','image':image}]}, 'common448')
    result=json.loads((tmp_path/'ad_common448_complete.json').read_text())
    assert result['status']=='COMPLETE'


def test_parallel_official_postprocessing_is_bitwise_identical():
    import importlib.util,cv2
    from research.course.common import cpu_jobs
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('official_utils_cpu_parallel_test',root/'third_party/AnomalyDINO/src/utils.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rng=np.random.default_rng(22);jobs=[(rng.random((32,42)),) for _ in range(8)]
    def work(d):return cv2.resize(module.dists2map(d,(901,1234,3)),(448,448))
    expected=[work(*args) for args in jobs]
    actual=cpu_jobs(work,jobs,4)
    assert all(np.array_equal(a,b) for a,b in zip(actual,expected))


def test_classical_morphology_fills_holes_without_changing_ranking_map():
    from research.course.operating import operating_mask
    heat=np.zeros((12,12),np.float32);heat[3:9,3:9]=1;heat[5,5]=0;original=heat.copy()
    classical=operating_mask(heat,.5,'template_common448');modern=operating_mask(heat,.5,'ad_common448_k4_s17')
    assert classical[5,5] and not modern[5,5]
    assert np.array_equal(heat,original)
