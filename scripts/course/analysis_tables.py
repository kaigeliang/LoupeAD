"""Descriptive failure and resource tables; never selects model parameters."""
from pathlib import Path
from collections import Counter, defaultdict
import csv, shutil, sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import RUN,PROTOCOL,MANIFEST,read,save,sha
OUT=ROOT/'research/outputs/course_p1p2'


def write_csv(path,rows):
    assert rows, path
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def diagnostic_tables():
    tables=OUT/'tables';tables.mkdir(exist_ok=True)
    predictions=read(OUT/'predictions.json');metrics=read(OUT/'metrics_by_class.json')
    region_rows=[]
    for filename,resolution in [('components.json','nearest_GT_448'),('original_components.json','original_GT_bilinear_map')]:
        grouped=defaultdict(list)
        for row in read(OUT/filename):grouped[row['configuration'],row['class_name'],row['size_group']].append(row)
        for (cid,cls,size),rows in sorted(grouped.items()):
            value=dict(configuration=cid,class_name=cls,resolution=resolution,size_group=size,regions=len(rows),detected_any=sum(r['detected_any'] for r in rows),mean_region_coverage=float(np.mean([r['coverage'] for r in rows])))
            value['recall_any_pixel']=value['detected_any']/len(rows)
            value['operating_recall_any_pixel']=float(np.mean([r['operating_detected_any'] for r in rows])) if resolution=='nearest_GT_448' else None
            region_rows.append(value)
    write_csv(tables/'area_group_component_recall.csv',region_rows)
    grouped=defaultdict(list)
    for row in predictions:grouped[row['configuration'],row['class_name']].append(row)
    errors=[];alignment=[]
    for (cid,cls),rows in sorted(grouped.items()):
        counts=Counter(r['result'] for r in rows)
        errors.append(dict(configuration=cid,class_name=cls,TP=counts['TP'],FP=counts['FP'],TN=counts['TN'],FN=counts['FN'],FPR=metrics[cid][cls]['fpr'],recall=metrics[cid][cls]['recall'],image_positive_without_local_positive=sum(r['prediction'] and r['thresholded_pixel_fraction']==0 for r in rows),image_negative_with_local_positive=sum(not r['prediction'] and r['thresholded_pixel_fraction']>0 for r in rows)))
        if cid=='template_common448':
            normals=[r for r in rows if not r['label']];anomalies=[r for r in rows if r['label']]
            alignment.append(dict(class_name=cls,test_images=len(rows),identity_fallbacks=sum(bool(r['extra'].get('ecc_failure')) for r in rows),normal_identity_fallbacks=sum(bool(r['extra'].get('ecc_failure')) for r in normals),anomaly_identity_fallbacks=sum(bool(r['extra'].get('ecc_failure')) for r in anomalies),mean_ecc_correlation=float(np.mean([r['extra']['ecc_rho'] for r in rows if r['extra'].get('ecc_rho') is not None])) if any(r['extra'].get('ecc_rho') is not None for r in rows) else None))
    write_csv(tables/'error_counts_and_global_local.csv',errors)
    write_csv(tables/'registration_diagnostics.csv',alignment)
    mask_audit=read(OUT/'mask_resolution_audit.json');by_class=defaultdict(list)
    for row in mask_audit['images']:by_class[row['class_name']].append(row)
    mask_rows=[]
    for cls,rows in sorted(by_class.items()):
        value=dict(class_name=cls,anomaly_images=len(rows),**{n:sum(r[n] for r in rows) for n in ['original_regions','represented_original_regions_448','lost_original_regions_448','binary_regions_448']})
        value['fraction_original_regions_lost']=value['lost_original_regions_448']/value['original_regions'];mask_rows.append(value)
    write_csv(tables/'mask_resolution_summary.csv',mask_rows)
    save(OUT/'failure_analysis_summary.json',dict(status='DESCRIPTIVE_POST_HOC_ANALYSIS',protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),area_groups='<=196, 197..784, >784 pixels; original-GT groups use equivalent area at448; any-pixel sensitivity and mean region coverage are separate, threshold from calibration-normal map maxima',global_local='Global image score and local map maxima have separately calibrated thresholds; disagreements are operational observations, not proof of a causal model defect',tables=[p.name for p in tables.glob('*.csv')]))


def efficiency_tables():
    names=['template_common448','template_noalign_common448','ae_common448','ad_common448','ad_native_ad448','ac_common448','ac_native_ac518']
    tables=OUT/'tables';folder=OUT/'benchmarks';folder.mkdir(exist_ok=True);classes=[];queries=[];groups=defaultdict(list)
    for name in names:
        source=RUN/f'benchmark_{name}.json';bench=read(source)
        assert bench['status']=='COMPLETE' and bench['protocol_sha256']==sha(PROTOCOL)
        shutil.copyfile(source,folder/source.name)
        for r in bench['results']:
            rows=r['samples'];assert len(rows)==8
            others=max(r['resource_before']['other_compute_process_count'],r['resource_after']['other_compute_process_count'])
            values=dict(configuration=r['configuration'],class_name=r['class_name'],mean_e2e_ms=1000*float(np.mean([s['e2e_seconds'] for s in rows])),mean_encoder_or_reconstruction_gpu_ms=None if rows[0]['feature_or_reconstruction_seconds'] is None else 1000*float(np.mean([s['feature_or_reconstruction_seconds'] for s in rows])),mean_scoring_kernel_gpu_ms=None if rows[0]['scoring_kernel_seconds'] is None else 1000*float(np.mean([s['scoring_kernel_seconds'] for s in rows])),peak_allocated_mib=r['summary']['gpu_peak_allocated_bytes']/2**20,bank_mib=r['bank_bytes']/2**20,bank_items=r['bank_items'],bank_build_seconds=r['bank_build_seconds'],reference_encoder_seconds=r['reference_encoder_seconds'],class_model_load_seconds=r['class_model_load_seconds'],other_gpu_processes_at_boundaries=others)
            classes.append(values);groups[r['configuration']].append(values)
            values['mean_scoring_and_map_ms']=1000*float(np.mean([s['scoring_and_map_seconds'] for s in rows]))
            values['mean_registration_ms']=1000*float(np.mean([s['registration_seconds'] for s in rows]))
            for s in rows:queries.append(dict(configuration=r['configuration'],class_name=r['class_name'],**s))
    write_csv(tables/'efficiency_by_class.csv',classes);write_csv(tables/'efficiency_queries.csv',queries)
    macro=[]
    for cid,rows in groups.items():
        assert len(rows)==6
        value=dict(configuration=cid,classes=6,queries=48)
        for n in ['mean_e2e_ms','mean_encoder_or_reconstruction_gpu_ms','mean_scoring_kernel_gpu_ms','mean_scoring_and_map_ms','mean_registration_ms','bank_mib','bank_items','bank_build_seconds','reference_encoder_seconds','class_model_load_seconds']:
            value[n]=None if rows[0][n] is None else float(np.mean([r[n] for r in rows]))
        value['max_peak_allocated_mib']=max(r['peak_allocated_mib'] for r in rows)
        value['max_other_gpu_processes_at_boundaries']=max(r['other_gpu_processes_at_boundaries'] for r in rows)
        macro.append(value)
    write_csv(tables/'efficiency.csv',macro)
    save(OUT/'efficiency_receipt.json',dict(status='COMPLETE',protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),class_configurations=len(classes),timed_queries=len(queries),macro_configurations=len(macro),device='NVIDIA RTX A6000',conditions='Batch1, float32, TF32 off, 4 torch CPU threads, 2 OpenCV threads; 2 warmups and 8 evenly spaced official test IDs per class/config; filesystem pages pre-read, fresh decode and preprocessing each query; isolated configured bank; model load and reference-bank build separate',timing_note='E2E includes decode, preprocessing, encoder/reconstruction, CPU mask/PCA/map processing and operating-mask generation. GPU substage times include explicit synchronization/transfers as implemented; their sum is not E2E. AE reconstruction stage includes error map; template has no neural encoder. GPU peak is max torch allocated, excluding context and other processes.',sampling='AD seed17 only for cost; performance mean/std uses all three seeds. Boundary GPU resource snapshots do not prove absence of every transient competing process.',files={str(p.relative_to(OUT)):sha(p) for p in folder.glob('*.json')}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    primary=['template_common448','template_noalign_common448','ae_common448','ad_common448_k4_s17','ac_common448'];lookup={r['configuration']:r for r in macro}
    fig,axes=plt.subplots(1,2,figsize=(11,4));labels=['Template + ECC','Template no-align','Conv. AE','AD K4','AnomalyCLIP'];colors=['#235789','#7a7a7a','#a54800','#21633e','#74408e']
    axes[0].barh(labels,[lookup[c]['mean_e2e_ms'] for c in primary],color=colors);axes[0].set_xlabel('Mean batch1 end-to-end latency (ms)');axes[0].invert_yaxis()
    axes[1].barh(labels,[lookup[c]['max_peak_allocated_mib'] for c in primary],color=colors);axes[1].set_xlabel('Maximum torch allocated GPU memory (MiB)');axes[1].invert_yaxis()
    fig.suptitle('Shared448: isolated configurations; 48 queries/method after warmup');fig.tight_layout();fig.savefig(OUT/'figures/efficiency.png',dpi=200);fig.savefig(OUT/'figures/efficiency.svg');plt.close(fig)


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=['diagnostics','efficiency']);args=ap.parse_args()
    diagnostic_tables() if args.action=='diagnostics' else efficiency_tables()
