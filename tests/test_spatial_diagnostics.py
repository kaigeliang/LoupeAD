"""Synthetic geometry, independent metric oracles, leakage and CPU-only checks."""
from pathlib import Path
import json
import os
import subprocess
import sys
from dataclasses import replace
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.diagnostics.spatial.geometry import Geometry,project_annotation
from research.diagnostics.spatial.stages import StageBundle,from_record
from research.diagnostics.spatial.baselines import ARMS,fit_normal_scale,apply_baselines
from research.diagnostics.spatial.evaluation import (ranking_metrics,pixel_metrics,normal_threshold,
    fit_thresholds,evaluate_group,Annotation,calibration_partition,require_partition,paired_pixel_bootstrap)
from research.diagnostics.spatial.synthetic import fixture


def simple(record,**changes):
    return replace(record,**changes)


def test_stage_cache_roundtrip_is_immutable_and_hash_checked(tmp_path):
    fit,_,_,_=fixture();r=fit[0];original=r.maps['prepost'].copy()
    r.export(tmp_path/'x');loaded=StageBundle.load(tmp_path/'x')
    np.testing.assert_array_equal(loaded.maps['prepost'],original)
    with pytest.raises(ValueError):loaded.maps['prepost'][0,0]=99
    with pytest.raises(FileExistsError):r.export(tmp_path/'x')
    p=tmp_path/'x/stages.npz';p.write_bytes(p.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='hash'):StageBundle.load(tmp_path/'x')


@pytest.mark.parametrize('change',[{'role':'confirmation'},{'model':'remp_ad'},
    {'metadata':{'nested':{'label':1}}},{'official_image_score':float('nan')}])
def test_invalid_records_rejected(change):
    with pytest.raises(ValueError):simple(fixture()[0][0],**change)


def test_bridge_uses_supplied_official_stages_and_preserves_layer_maps():
    from research.diagnostics.interface import DiagnosticRecord
    r=fixture('anomalyclip')[0][0]
    maps={k:v.copy() for k,v in r.maps.items()}
    maps['native_layers']=np.stack([r.maps['native'],r.maps['native']])
    upstream=DiagnosticRecord(r.model,r.sample_id,{'input_hw':[12,16]},
        {'official':.31},maps,metadata={'image_route':'independent global'})
    b=from_record(upstream,geometry=r.geometry,class_name='synthetic',role=r.role)
    np.testing.assert_array_equal(b.maps['post'],upstream.maps['post'])
    assert b.maps['native_layers'].shape==(2,3,4) and b.official_image_score==.31
    upstream.maps['post'][0,0]=100
    assert b.maps['post'][0,0]!=100


def test_bridge_accepts_existing_ac_synthetic_scoring_adapter_without_encoder():
    import torch
    from research.diagnostics.adapters import anomalyclip_encoded
    torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(17)
    image=torch.randn(1,8,generator=gen)
    patches=[torch.randn(1,10,8,generator=gen)]
    text=torch.nn.functional.normalize(torch.randn(1,2,8,generator=gen),dim=-1)
    r=anomalyclip_encoded('synthetic_bridge',image,patches,text,{'input_hw':[18,18]},18,4)
    geometry=Geometry((18,18),(18,18),(0,0,18,18),(3,3),(18,18),'crop')
    b=from_record(r,geometry=geometry,class_name='synthetic',role='development_query')
    np.testing.assert_array_equal(b.maps['post'],r.maps['post'])
    assert b.official_image_score==r.image_scores['official']


def test_geometry_preserves_component_ids_and_crop_losses():
    mask=np.zeros((4,8),bool);mask[1,1]=True;mask[1,7]=True
    g=Geometry((4,8),(4,8),(0,0,4,4),(2,2),(4,8),'original')
    p=project_annotation(mask,g)
    assert [x['component_id'] for x in p['components']]==[1,2]
    assert [x['status'] for x in p['components']]==['COVERED','NOT_COVERED']
    assert p['components'][0]['native_occupancy_mass']==.25
    assert p['full_gt'].sum()==2 and p['valid_mask'].sum()==16


def test_geometry_rectangular_resize_is_explicit_and_subpatch_occupancy_survives():
    mask=np.zeros((6,12),bool);mask[2,8]=True
    g=Geometry((6,12),(12,12),(0,0,12,12),(3,3),(12,12),'crop')
    p=project_annotation(mask,g);c=p['components'][0]
    assert c['map_mask'].shape==(12,12) and c['map_mask'].sum()==2
    assert 0<c['native_occupancy_mass']<1 and c['status']=='COVERED'
    with pytest.raises(ValueError):project_annotation(mask,replace(g,original_hw=(12,6)))
    with pytest.raises(ValueError):replace(g,crop_yxhw=(0,0,20,12)).validate()


def test_fixed_controls_preserve_constant_maps_and_official_scalar():
    fit,_,query,_=fixture();scale=fit_normal_scale(fit)
    r=simple(query[0],maps={'native':np.ones((3,4)), 'prepost':np.full((12,16),2.),'post':np.full((12,16),2.)})
    out=apply_baselines(r,scale)
    for a in ARMS:np.testing.assert_allclose(out['maps'][a],2,atol=1e-6)
    assert out['official_image_score']==r.official_image_score
    assert out['parameters']['laplacian_gain']==.25


def test_impulse_controls_measure_recovery_without_claiming_model_quality():
    fit,_,query,_=fixture();u=np.zeros((12,16));u[5,7]=3
    r=simple(query[0],maps=dict(native=np.zeros((3,4)),prepost=u,post=gaussian_filter(u,4)))
    out=apply_baselines(r,fit_normal_scale(fit));arms=out['maps']
    assert arms['no_smoothing'][5,7]==3
    assert arms['gaussian_sigma2'][5,7]>arms['official'][5,7]
    np.testing.assert_allclose(arms['fixed_half_mix'],.5*(u+r.maps['post']))
    assert out['official_image_score']==r.official_image_score


def test_bilateral_stats_are_image_weighted_and_never_fit_queries():
    fit,threshold,query,_=fixture();a=np.arange(192).reshape(12,16)
    fit=[simple(fit[0],maps=dict(native=np.zeros((3,4)),prepost=a,post=a)),
         simple(fit[1],maps=dict(native=np.zeros((3,4)),prepost=a*3,post=a*3))]
    scale=fit_normal_scale(fit)
    assert scale.scale==96
    with pytest.raises(ValueError,match='calibration_fit'):fit_normal_scale(query)
    with pytest.raises(ValueError,match='unique'):fit_normal_scale([fit[0],fit[0]])
    with pytest.raises(ValueError,match='overlap'):
        apply_baselines(simple(query[0],sample_id=fit[0].sample_id),scale)
    with pytest.raises(ValueError,match='mismatch'):
        apply_baselines(simple(threshold[0],class_name='other'),scale)


@pytest.mark.parametrize('seed',[1,17,43])
def test_ranking_metrics_match_sklearn_independent_oracle_including_ties(seed):
    from sklearn.metrics import roc_auc_score,average_precision_score
    rng=np.random.default_rng(seed);y=rng.integers(0,2,100);s=rng.integers(-2,3,100)
    m=ranking_metrics(y,s)
    assert m['auroc']==pytest.approx(roc_auc_score(y,s))
    assert m['ap']==pytest.approx(average_precision_score(y,s))


def test_ranking_degenerate_labels_do_not_fabricate_metrics():
    m=ranking_metrics([0,0],[1,2]);assert m['auroc'] is None and m['ap'] is None
    m=ranking_metrics([1,1],[1,2]);assert m['auroc'] is None and m['ap']==1


def test_aupro_region_average_is_not_pixel_recall():
    # One 1-pixel region and one 3-pixel region. Only first region precedes
    # all negatives; region-averaged PRO=.5, whereas positive-pixel recall=.25.
    score=np.array([[9,8,7,6],[5,0,0,0.]])
    first=np.zeros((2,4),bool);first[0,0]=1
    second=np.zeros((2,4),bool);second[1,1:]=1
    m=pixel_metrics([score],[first|second],[[first,second]])
    assert m['aupro']['value']==pytest.approx(.5)


@pytest.mark.parametrize('scores,expected',[([1,0,0,0],1.),([0,1,1,1],0.),([1,1,1,1],.15)])
def test_aupro_analytic_endpoints_and_tied_score_interpolation(scores,expected):
    gt=np.array([[1,0],[0,0]],bool)
    m=pixel_metrics([np.asarray(scores).reshape(2,2)],[gt],[[gt]])
    assert m['aupro']['value']==pytest.approx(expected)


def test_aupro_vertical_steps_not_backfilled_into_previous_fpr_segment():
    # FP at .25, then TP: correct integral is (.30-.25)/.30, not a
    # triangle running from FPR=0 to .25. Detect incorrect duplicate collapse.
    s=np.array([[4.,5.,3.,2.,1.]])
    gt=np.array([[1,0,0,0,0]],bool)
    assert pixel_metrics([s],[gt],[[gt]])['aupro']['value']==pytest.approx(1/6)


def test_threshold_strict_ties_and_unattainable_alpha():
    assert normal_threshold(np.arange(16),.1)==15
    assert np.isinf(normal_threshold(np.arange(16),.01))
    fit,threshold,query,anns=fixture();scale=fit_normal_scale(fit);th=fit_thresholds(threshold,scale,.01)
    result=evaluate_group(query,anns,scale,th)
    assert result['official_image']['threshold'] is None
    assert result['official_image']['threshold_status']=='UNATTAINABLE_NORMAL_SAMPLE_SIZE'
    assert result['official_image']['false_positive_images']==0
    json.dumps(result,allow_nan=False)


def test_normal_roles_disjointness_and_exact_gt_join():
    fit,threshold,query,anns=fixture();scale=fit_normal_scale(fit);th=fit_thresholds(threshold,scale)
    with pytest.raises(ValueError,match='threshold'):fit_thresholds(query,scale)
    with pytest.raises(ValueError,match='overlap'):
        fit_thresholds([simple(threshold[0],sample_id=fit[0].sample_id)],scale)
    with pytest.raises(ValueError,match='exact'):evaluate_group(query,{},scale,th)
    wrong=dict(anns);wrong[query[0].sample_id]=Annotation('wrong',np.zeros((12,16)),0)
    with pytest.raises(ValueError,match='identity'):evaluate_group(query,wrong,scale,th)
    with pytest.raises(ValueError,match='mask mismatch'):
        Annotation('x',np.zeros((12,16)),1).validate()


def test_evaluation_retains_not_covered_and_separates_native_head():
    fit,threshold,query,anns=fixture();scale=fit_normal_scale(fit);th=fit_thresholds(threshold,scale)
    result=evaluate_group(query,anns,scale,th)
    assert set(result['arms'])==set(ARMS) and result['component_count']==2
    assert len(result['native_components'])==4
    assert len(result['paired_components'])==12
    assert result['official_image']['auroc']==1
    assert result['official_image']['normal_count']==2
    assert result['official_image']['fpr_wilson95'][1]>.5
    g=Geometry((12,16),(12,16),(0,0,12,4),(3,4),(12,16),'original')
    changed=[simple(r,geometry=g) for r in query]
    cropped=evaluate_group(changed,anns,scale,th)
    assert cropped['not_covered']==2
    assert all(c['hit'] is None for c in cropped['components'])
    assert cropped['official_image']==result['official_image']


def test_partition_matches_frozen_ids_without_reading_images():
    selection=json.loads((ROOT/'research/outputs/p1_cpu_prep/selection_manifest.json').read_text())
    partition=calibration_partition(selection)
    assert len(partition)==4
    for c,d in partition.items():
        assert len(d['calibration_fit'])==len(d['calibration_threshold'])==16
        assert not set(d['calibration_fit'])&set(d['calibration_threshold'])
        assert len(d['development_query'])==24
    r=fixture()[0][0]
    with pytest.raises((ValueError,KeyError)):require_partition([r],partition)


def test_bootstrap_is_paired_by_images_and_retains_zero_delta():
    gt=np.array([[1,0],[0,0]],bool);normal=np.zeros_like(gt)
    ss=[gt.astype(float),normal.astype(float)];gts=[gt,normal];rs=[[gt],[]]
    result=paired_pixel_bootstrap({'official':ss,'same':ss},gts,rs,
                                 [np.ones_like(gt),np.ones_like(gt)],[('x',1),('x',0)],repeats=10)
    assert result['unit']=='image' and result['paired']
    assert result['delta_percentile95']['same']['aupro']['interval']==[0,0]


def test_batch_reporting_joins_roles_and_exports_reviewable_tables(tmp_path):
    from research.diagnostics.spatial.reporting import evaluate_records,export_report
    records=[];annotations={}
    for model in ['anomalydino','anomalyclip']:
        fit,threshold,query,anns=fixture(model)
        records+=fit+threshold+query;annotations.update(anns)
    report=evaluate_records(records,annotations)
    assert len(report['groups'])==2 and 'SYNTHETIC' in report['data_origin']
    export_report(report,tmp_path/'report')
    assert (tmp_path/'report/paired_components.csv').exists()
    assert len(json.loads((tmp_path/'report/evaluation.json').read_text())['groups'])==2
    with pytest.raises(ValueError,match='Duplicate'):evaluate_records(records+[records[0]],annotations)
    with pytest.raises(ValueError,match='Frozen'):
        evaluate_records([simple(records[0],metadata={})]+records[1:],annotations)


def test_same_query_ids_can_join_two_model_geometries_without_duplicate_gt():
    from research.diagnostics.spatial.reporting import evaluate_records
    records=[];annotations={}
    for model in ['anomalydino','anomalyclip']:
        fit,threshold,query,anns=fixture(model)
        for r in fit+threshold+query:
            shared=r.sample_id.replace('/'+model+'/','/shared/')
            records.append(simple(r,sample_id=shared))
            if r.role=='development_query':
                ann=anns[r.sample_id];annotations[shared]=Annotation(shared,ann.mask,ann.image_label)
    report=evaluate_records(records,annotations)
    assert len(annotations)==4 and len(report['groups'])==2
    left,right=report['groups']
    assert left['sample_ids']==right['sample_ids']


def test_cli_has_no_real_input_or_gpu_mode_and_blocks_encoder_imports(tmp_path):
    # In a fresh process, any learned model dependency would fail immediately.
    guard=tmp_path/'guard';guard.mkdir()
    (guard/'sitecustomize.py').write_text('''import sys
class Guard:
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'torch','torchvision','faiss','PIL'}:
   raise RuntimeError('FORBIDDEN_MODEL_OR_IMAGE_DEPENDENCY:'+fullname)
sys.meta_path.insert(0,Guard())
''')
    env=dict(os.environ,PYTHONPATH=str(guard),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    cmd=[sys.executable,str(ROOT/'scripts/diagnostics/check_spatial_cpu.py')]
    no_gate=subprocess.run(cmd+['--output',str(tmp_path/'refused')],env=env,capture_output=True,text=True)
    assert no_gate.returncode!=0 and 'WAIT_FOR_USER_GPU_COMMAND' in no_gate.stderr
    gpu=subprocess.run(cmd+['--synthetic-only','--execute-gpu','--output',str(tmp_path/'refused')],env=env,capture_output=True,text=True)
    assert gpu.returncode!=0 and not (tmp_path/'refused').exists()
    done=subprocess.run(cmd+['--synthetic-only','--output',str(tmp_path/'result')],env=env,capture_output=True,text=True)
    assert done.returncode==0,done.stderr
    receipt=json.loads((tmp_path/'result/receipt.json').read_text())
    assert receipt['encoder_forwards']==receipt['gpu_jobs']==receipt['real_image_decodes']==0
    assert sum(c['stage_roundtrips'] for c in receipt['checks'])==72
