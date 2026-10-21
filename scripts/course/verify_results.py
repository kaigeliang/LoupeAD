"""Requirement-level completion audit; no GPU inference or result fabrication."""
from pathlib import Path
import argparse,csv,gzip,importlib.util,math,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import roc_auc_score,average_precision_score
from PIL import Image
from research.course.common import ROOT,DATA,RUN,PROTOCOL,MANIFEST,key,read,save,sha,protocol,progress
from research.course.metrics import PixelHistogram
spec=importlib.util.spec_from_file_location('course_eval_audit',ROOT/'scripts/course/evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
OUT=ROOT/'research/outputs/course_p1p2'


def verify(final=False):
    p,m=protocol();receipt=read(OUT/'evaluation_receipt.json');assert receipt['status']=='ALL_CONFIGURATIONS_EVALUATED'
    assert not receipt['missing_class_configurations'] and not receipt['binning_review_required']
    assert receipt['complete_macro_configurations']==29 and receipt['expected_configurations']==29
    metrics=read(OUT/'metrics_by_class.json');summary=read(OUT/'summary.json');configs=ev.configurations(p)
    assert set(metrics)==set(summary)==set(configs)
    checked=0;max_image_metric_error=0.;monotonic_checks=0;max_monotonic_violation=0.
    for cid in configs:
        assert set(metrics[cid])==set(m['classes'])
        for cls in m['classes']:
            test=[s for s in m['samples'] if s['class_name']==cls and s['role']=='test'];cal=[s for s in m['samples'] if s['class_name']==cls and s['role']=='calibration']
            assert len(cal)==100
            scores=[];normals=[]
            for s in cal+test:
                a,meta=ev.load_map(cid,s,verify=True);assert a.shape==(448,448) and np.isfinite(a).all()
                assert meta['configuration']==cid and meta['class_name']==cls and meta['role']==s['role']
                assert not {'gt','label','anomaly_mask'}&set(meta['extra'])
                (normals if s['role']=='calibration' else scores).append(meta['score']);checked+=1
            expected_threshold=sorted(normals)[math.ceil((len(normals)+1)*.95)-1];value=metrics[cid][cls]
            assert value['threshold']==expected_threshold
            labels=np.asarray([s['label'] for s in test],bool);decisions=np.asarray(scores)>expected_threshold
            assert value['normal_images']==int((~labels).sum()) and value['anomaly_images']==int(labels.sum())
            assert value['false_positive_images']==int(decisions[~labels].sum())
            assert value['false_negative_images']==int((~decisions[labels]).sum())
            for name,expected in [('image_auroc',roc_auc_score(labels,scores)),('image_ap',average_precision_score(labels,scores))]:
                error=abs(value[name]-expected);max_image_metric_error=max(max_image_metric_error,error);assert error<1e-12
            for name in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_005','aupro_030','fpr','recall']:
                assert -1e-9<=value[name]<=1+1e-9
            assert value['regions']>0 and value['anomaly_pixels']>0 and value['normal_pixels']>0
        for name in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_005','aupro_030','fpr','recall']:
            assert abs(summary[cid][name]-np.mean([metrics[cid][c][name] for c in m['classes']]))<1e-12
        progress('verification',configuration=cid,prediction_artifacts_checked=checked)
    assert checked==45240
    # End-to-end nested-bank invariant, independent of annotation values.
    for track in ['common448','native_ad448']:
        for cls in m['classes']:
            samples=[s for s in m['samples'] if s['class_name']==cls and s['role'] in ['calibration','test']]
            for seed in p['seeds']:
                for s in samples:
                    previous=None;previous_score=None
                    for k in p['shots']:
                        cid=f'ad_{track}_k{k}_s{seed}';a,meta=ev.load_map(cid,s)
                        if previous is not None:
                            error=max(float((a-previous).max()),float(meta['score']-previous_score));max_monotonic_violation=max(max_monotonic_violation,error)
                            assert error<2e-5,(cid,s['image'],error);monotonic_checks+=1
                        previous=a;previous_score=meta['score']
    trained={}
    for cls,s in m['classes'].items():
        training=read(RUN/'ae'/cls/'training_complete.json');curve=read(RUN/'ae'/cls/'learning_curve.json')
        assert training['status']=='COMPLETE' and 30<=len(curve)<=150
        assert training['training_images']==len(s['train']) and training['validation_images']==64
        assert training['checkpoint_sha256']==sha(RUN/'ae'/cls/'best.pth')
        assert abs(training['best_normal_validation_mse']-min(r['validation_normal_mse'] for r in curve))<1e-12
        trained[cls]=training
    for track in ['common448','native_ad448']:
        parity=read(RUN/f'ad_{track}_parity.json');assert {x['class_name'] for x in parity}==set(m['classes'])
        assert all(x['faiss_vs_torch_max_abs']<2e-5 for x in parity)
    for track in ['common448','native_ac518']:
        parity=read(RUN/f'ac_{track}_parity.json');assert set(parity)==set(m['classes'])
        assert all(max(r['errors'].values())<2e-5 for r in parity.values())
    result=dict(status='SCORING_AND_METRICS_VERIFIED_REPORT_QA_PENDING',protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),prediction_records_and_arrays_verified=checked,macro_configurations=29,class_configurations=174,image_metric_max_abs_error=max_image_metric_error,nested_bank_map_and_score_checks=monotonic_checks,nested_bank_max_violation=max_monotonic_violation,ae_training=trained,scope='All maps and identities, calibration rank, independently recomputed image metrics, macro aggregation, nested reference monotonicity, native scoring parity, normal-only checkpoint receipts; pixel exact-oracle and visual review separate')
    if final:verify_reporting(result,p,m,metrics,summary,configs)
    save(OUT/'verification_receipt.json',result);print(result['status'],checked,'prediction records')


def verify_reporting(result,p,m,metrics,summary,configs):
    cases=read(OUT/'failure_cases.json')['cases'];assert len(cases)>=20 and len({r['image'] for r in cases})>=20
    assert all(r['review_status']=='VISUALLY_REVIEWED' and len(r['review_note'])>=20 and r['reviewed_category'] for r in cases)
    predictions={(r['configuration'],r['image']):r for r in read(OUT/'predictions.json')}
    for case in cases:
        source=predictions[case['configuration'],case['image']]
        for name in ['class_name','label','result','score','threshold','map_threshold']:assert case[name]==source[name]
        assert case['result'] in ['FP','FN']
    with (OUT/'tables/per_class_all_configurations.csv').open(newline='') as f:class_rows=list(csv.DictReader(f))
    assert len(class_rows)==174 and len({(r['configuration'],r['class_name']) for r in class_rows})==174
    for row in class_rows:
        value=metrics[row['configuration']][row['class_name']]
        for name in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_005','aupro_030','fpr','recall']:assert abs(float(row[name])-value[name])<1e-12
    with (OUT/'tables/macro_mean_std.csv').open(newline='') as f:macro_rows=list(csv.DictReader(f))
    assert len(macro_rows)==13
    for row in macro_rows:
        ids=[f'ad_{row["track"]}_k{row["shot"]}_s{s}' for s in p['seeds']] if row['method']=='ad' else [f'{row["method"]}_{row["track"]}']
        for name in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_005','aupro_030','fpr','recall']:
            values=[summary[cid][name] for cid in ids];assert abs(float(row[name+'_mean'])-np.mean(values))<1e-12
            if len(values)==3:assert abs(float(row[name+'_std'])-np.std(values,ddof=1))<1e-12
            else:assert not row[name+'_std']
    with gzip.open(OUT/'tables/per_image_predictions.csv.gz','rt',newline='') as f:
        exported=list(csv.DictReader(f))
    assert len(exported)==27840 and len({(r['configuration'],r['image']) for r in exported})==27840
    for row in exported:
        value=predictions[row['configuration'],row['image']]
        assert row['result']==value['result'] and abs(float(row['score'])-value['score'])<1e-12
        assert int(row['label'])==value['label'] and int(row['prediction'])==value['prediction']
        assert abs(float(row['threshold'])-value['threshold'])<1e-12
    with gzip.open(OUT/'tables/original_component_sensitivity.csv.gz','rt',newline='') as f:
        original_rows=list(csv.DictReader(f))
    assert len(original_rows)==read(OUT/'mask_resolution_audit.json')['totals']['original_regions']*len(configs)
    for name in ['template_common448','template_noalign_common448','ae_common448','ad_common448','ad_native_ad448','ac_common448','ac_native_ac518']:
        bench=read(RUN/f'benchmark_{name}.json');assert bench['status']=='COMPLETE' and bench['protocol_sha256']==sha(PROTOCOL)
        expected=24 if name.startswith('ad_') else 6;assert len(bench['results'])==expected
        assert all(len(r['samples'])==8 and max(s['formal_score_abs_error'] for s in r['samples'])<2e-5 for r in bench['results'])
    cost_inputs={}
    for name in ['template_common448','template_noalign_common448','ae_common448','ad_common448','ad_native_ad448','ac_common448','ac_native_ac518']:
        for row in read(RUN/f'benchmark_{name}.json')['results']:cost_inputs.setdefault(row['configuration'],[]).append(row)
    with (OUT/'tables/efficiency.csv').open(newline='') as f:cost_rows=list(csv.DictReader(f))
    assert len(cost_rows)==13 and {r['configuration'] for r in cost_rows}==set(cost_inputs)
    for row in cost_rows:
        inputs=cost_inputs[row['configuration']];assert len(inputs)==6
        expected=np.mean([s['e2e_seconds'] for r in inputs for s in r['samples']])*1000
        assert abs(float(row['mean_e2e_ms'])-expected)<1e-9
        assert abs(float(row['max_peak_allocated_mib'])-max(s['gpu_peak_bytes'] for r in inputs for s in r['samples'])/2**20)<1e-9
        assert abs(float(row['bank_mib'])-np.mean([r['bank_bytes'] for r in inputs])/2**20)<1e-9
        assert all(r[k]['other_compute_process_count']==0 for r in inputs for k in ['resource_before','resource_after'])
    original={(r['configuration'],r['image'],r['original_component_id']):r for r in read(OUT/'original_components.json')}
    for row in original_rows:
        value=original[row['configuration'],row['image'],int(row['original_component_id'])]
        for name in ['coverage','peak','equivalent_area_448','map_threshold']:assert abs(float(row[name])-value[name])<1e-12
    stress=read(OUT/'p1_stress.json');assert stress['status']=='COMPLETE' and len(stress['samples'])==576
    for row in stress['samples']:assert row['threshold']==metrics[row['configuration']][row['class_name']]['threshold']
    assert read(OUT/'pixel_oracle_validation.json')['status']=='PASS'
    visual=read(OUT/'visual_review_receipt.json');assert visual['status']=='PASS'
    assert visual['case_count']==len(cases) and visual['cases_sha256']==sha(OUT/'failure_cases.json')
    for name,expected in visual['reviewed_artifacts'].items():assert sha(OUT/name)==expected
    assert read(OUT/'duplicate_audit.json')['status']=='PASS'
    for filename in ['REPORT_READY.md','REPORT_METHODS.md','tables/primary_comparison.tex','tables/macro_mean_std.csv','tables/per_class_all_configurations.csv','tables/per_image_predictions.csv.gz','tables/efficiency.csv','tables/area_group_component_recall.csv','tables/mask_resolution_summary.csv','figures/ad_shot_curves.png','figures/ae_learning_curves.png','figures/six_class_qualitative.png','figures/baseline_pipeline.svg','figures/efficiency.png']:
        assert (OUT/filename).is_file() and (OUT/filename).stat().st_size>20,filename
    result['status']='SERVER_REQUIREMENTS_VERIFIED_LOCAL_QA_AND_PUSH_TO_CONFIRM'


def report_only():
    from research.course.audit_inventory import inventory
    snapshot=read(RUN/'base_audit_input_snapshot.json')
    assert snapshot['protocol_sha256']==sha(PROTOCOL) and snapshot['manifest_sha256']==sha(MANIFEST)
    assert inventory()==snapshot['inventory'],'Audited inputs changed; rerun full content-hash validation'
    source=RUN/'base_auditor_source.py';assert sha(source)==snapshot['base_auditor_source_sha256']
    result=read(OUT/'verification_receipt.json')
    assert result['status']=='SCORING_AND_METRICS_VERIFIED_REPORT_QA_PENDING'
    assert result['prediction_records_and_arrays_verified']==45240 and result['nested_bank_map_and_score_checks']==28080
    assert result['protocol_sha256']==sha(PROTOCOL) and result['manifest_sha256']==sha(MANIFEST)
    if snapshot['prior_receipt_sha256']:assert sha(OUT/'verification_receipt.json')!=snapshot['prior_receipt_sha256']
    p,m=protocol();metrics=read(OUT/'metrics_by_class.json');summary=read(OUT/'summary.json')
    verify_reporting(result,p,m,metrics,summary,ev.configurations(p))
    assert inventory()==snapshot['inventory'],'Audited inputs changed during report QA'
    result['unchanged_base_inputs']=snapshot
    result['report_checks_auditor_sha256']=sha(Path(__file__))
    save(OUT/'verification_receipt.json',result)
    print(result['status'],'full raw hash/metric audit reused only after unchanged input-stat inventory')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--final',action='store_true');ap.add_argument('--report-only',action='store_true');args=ap.parse_args()
    report_only() if args.report_only else verify(args.final)
