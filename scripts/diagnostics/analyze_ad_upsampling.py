"""CPU-only evaluation AFTER the entire fixed pilot has exported its scores."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.ndimage import label, binary_dilation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.diagnostics.spatial.evaluation import (
    normal_threshold, ranking_metrics, wilson_interval)
from research.diagnostics.spatial.geometry import Geometry, project_annotation


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def pixel_curve(maps, gts, components):
    """One shared exact tied-score sort for ROC, AP, PRO@.05 and PRO@.30."""
    scores = np.concatenate([x.reshape(-1) for x in maps])
    ys = np.concatenate([x.reshape(-1) for x in gts])
    masses=[];regions=0
    for gt, cc in zip(gts, components):
        mass=np.zeros(gt.shape,dtype=np.float64)
        for mask in cc:
            assert mask.any()
            mass[mask]=1.0/mask.sum()
            regions+=1
        masses.append(mass.reshape(-1))
    mass=np.concatenate(masses)
    order=np.argsort(-scores,kind='stable')
    s=scores[order]; y=ys[order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(y,dtype=np.int64)[ends]
    fp=ends+1-tp
    pro=np.r_[0,np.cumsum(mass[order],dtype=np.float64)[ends]/regions]
    npos=int(ys.sum());nneg=len(ys)-npos
    fpr=np.r_[0,fp/nneg];tpr=np.r_[0,tp/npos]
    ap=float(np.sum(np.diff(np.r_[0,tp])/npos*tp/(tp+fp)))
    def area(limit):
        x0,x1=fpr[:-1],fpr[1:]
        y0,y1=pro[:-1],pro[1:]
        keep=(x1>x0)&(x0<limit)
        stop=np.minimum(x1[keep],limit)
        endy=y0[keep]+(y1[keep]-y0[keep])*(stop-x0[keep])/(x1[keep]-x0[keep])
        return float(np.sum((stop-x0[keep])*(y0[keep]+endy)*.5)/limit)
    return dict(pixel_auroc=float(np.trapz(tpr,fpr)),pixel_ap=ap,
                aupro_005=area(.05),aupro_030=area(.30),regions=regions,
                positive_pixels=npos,normal_pixels=nneg,normalized=True,
                integration='exact tied-score curve; linear FPR interpolation')


def evaluate(output):
    import cv2
    completion=json.loads((output/'completion.json').read_text())
    assert completion['status']=='GPU_SCORING_COMPLETE_AWAITING_EVALUATION'
    protocol=json.loads((output/'protocol.json').read_text())
    selection_path=ROOT/'research/outputs/p1_cpu_prep/selection_manifest.json'
    assert hashlib.sha256(selection_path.read_bytes()).hexdigest()==protocol['selection_sha256']
    selection=json.loads(selection_path.read_text())
    samples={s['image']:s for s in selection['samples']}
    scores=json.loads((output/'scores.json').read_text())
    assert len(scores)==1120 and len({(s['arm'],s['image']) for s in scores})==1120
    arms=['M0','M1','M2','M3','M4']
    result={};component_rows=[];stage_rows=[];paired=[]
    decoded=0
    start=time.monotonic()

    def array(row,name='post'):
        folder=output/row['folder']
        manifest=json.loads((folder/'record.json').read_text())
        assert manifest['sample_id']==row['image']
        path=folder/'stages.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['array_sha256']
        with np.load(path,allow_pickle=False) as z:
            value=z[name]
        assert np.isfinite(value).all()
        return value,manifest

    for cls,spec in selection['classes'].items():
        ids=spec['queries']['normal']+spec['queries']['anomaly']
        rows={(s['arm'],s['image']):s for s in scores if s['class_name']==cls}
        gt=[];cc=[];ys=[];projection=[]
        for image in ids:
            sample=samples[image]
            original,meta=array(rows['M0',image])
            if sample['mask']:
                raw=cv2.imread(str(ROOT/'data/visa_p1/raw'/sample['mask']),cv2.IMREAD_GRAYSCALE)>0
                decoded+=1
            else:
                raw=np.zeros(original.shape,bool)
            assert raw.shape==original.shape
            ids_mask,n=label(raw,np.ones((3,3)))
            gt.append(raw);cc.append([ids_mask==i for i in range(1,n+1)])
            ys.append(int(raw.any()))
            projected=project_annotation(raw,Geometry(**meta['geometry']))
            projection.append(projected)
            pre,_=array(rows['M0',image],'native_pre_mask')
            masked,_=array(rows['M0',image],'native')
            u,_=array(rows['M0',image],'prepost')
            background=projected['valid_mask']&~raw
            u_q95=float(np.quantile(u[background],.95)) if background.any() else None
            v_q95=float(np.quantile(original[background],.95)) if background.any() else None
            for comp in projected['components']:
                occupied=comp['native_occupancy']>0
                region=comp['covered_mask']
                background=projected['valid_mask']&~raw
                stage_rows.append(dict(class_name=cls,image=image,component_id=comp['component_id'],
                    status=comp['status'],original_area=comp['original_area'],
                    native_occupancy_mass=comp['native_occupancy_mass'],occupied_cells=int(occupied.sum()),
                    pre_mask_peak=float(pre[occupied].max()) if occupied.any() else None,
                    masked_peak=float(masked[occupied].max()) if occupied.any() else None,
                    fraction_occupied_cells_zeroed=float((masked[occupied]==0).mean()) if occupied.any() else None,
                    u_peak=float(u[region].max()) if region.any() else None,
                    v_peak=float(original[region].max()) if region.any() else None,
                    u_background_q95=u_q95,v_background_q95=v_q95))
        result[cls]={}
        for arm in arms:
            threshold_rows=[s for s in scores if s['class_name']==cls and s['arm']==arm and s['role']=='calibration_threshold']
            assert len(threshold_rows)==16
            image_threshold=normal_threshold([s['score'] for s in threshold_rows],.10)
            # Calibration for pixel-map hit diagnostics uses independent normal maxima.
            maxima=[float(array(s)[0].max()) for s in threshold_rows]
            map_threshold=normal_threshold(maxima,.10)
            maps=[array(rows[arm,image])[0] for image in ids]
            metrics=pixel_curve(maps,gt,cc)
            predictions=np.array([rows[arm,image]['score'] for image in ids])>image_threshold
            normals=np.array(ys)==0;anomalies=~normals
            fp=int(predictions[normals].sum());tp=int(predictions[anomalies].sum())
            image_stats=ranking_metrics(ys,[rows[arm,image]['score'] for image in ids])
            image_stats.update(threshold=image_threshold,false_positive_images=fp,normal_images=int(normals.sum()),
                fpr=fp/int(normals.sum()),fpr_wilson95=wilson_interval(fp,int(normals.sum())),
                true_positive_images=tp,anomaly_images=int(anomalies.sum()),recall=tp/int(anomalies.sum()))
            recovery=[]
            for image,m,raw,regions,projected in zip(ids,maps,gt,cc,projection):
                valid=projected['valid_mask']
                for comp in projected['components']:
                    region=comp['covered_mask']
                    ring=binary_dilation(region,iterations=3)&valid&~raw
                    mass=comp['native_occupancy_mass']
                    row=dict(class_name=cls,image=image,component_id=comp['component_id'],arm=arm,
                        status=comp['status'],original_area=comp['original_area'],native_occupancy_mass=mass,
                        size_group='le1' if mass<=1 else '1to4' if mass<=4 else 'gt4',
                        hit=bool((m[region]>map_threshold).any()) if region.any() else None,
                        peak=float(m[region].max()) if region.any() else None,
                        local_peak_minus_ring_median=float(m[region].max()-np.median(m[ring])) if region.any() and ring.any() else None)
                    recovery.append(row);component_rows.append(row)
            time_fields=['preprocessing_seconds','encoder_seconds','mask_seconds','nn_seconds','upsampling_seconds','post_seconds']
            times={k:[rows[arm,i]['timing'].get(k,0.0) for i in ids] for k in time_fields}
            total=np.sum(np.array(list(times.values())),axis=0)
            m0=[s for s in component_rows if s['class_name']==cls and s['arm']=='M0']
            index={(s['image'],s['component_id']):s for s in m0}
            pairs=[]
            for row in recovery:
                base=index[row['image'],row['component_id']]
                pairs.append(dict(class_name=cls,image=row['image'],component_id=row['component_id'],arm=arm,
                    size_group=row['size_group'],status=row['status'],
                    recovered=(row['hit'] and not base['hit']) if row['hit'] is not None else None,
                    harmed=(base['hit'] and not row['hit']) if row['hit'] is not None else None))
            paired.extend(pairs)
            subgroup={}
            for size in ['le1','1to4','gt4']:
                valid=[p for p in pairs if p['size_group']==size and p['status']=='COVERED']
                subgroup[size]=dict(components=len(valid),recovered=sum(bool(p['recovered']) for p in valid),
                                    harmed=sum(bool(p['harmed']) for p in valid))
            metrics.update(image=image_stats,map_threshold=map_threshold,
                component_groups=subgroup,not_covered=sum(c['status']=='NOT_COVERED' for c in recovery),
                leaked_background_pixels=int(sum(((m>map_threshold)&~g).sum() for m,g in zip(maps,gt))),
                timing=dict(mean_seconds={k:float(np.mean(v)) for k,v in times.items()},
                            instrumented_e2e_mean=float(np.mean(total)),instrumented_e2e_median=float(np.median(total)),
                            gpu_peak_bytes=max(rows[arm,i]['gpu_peak_bytes'] for i in ids),
                            note='cold first use retained; excludes disk cache/export and extra verification; PCA timing if present is included'),
                bank_items=rows[arm,ids[0]]['timing']['bank_items'],
                bank_bytes=rows[arm,ids[0]]['timing']['bank_bytes'])
            result[cls][arm]=metrics
            print(json.dumps(dict(class_name=cls,arm=arm,aupro005=metrics['aupro_005'],pixel_ap=metrics['pixel_ap'])),flush=True)
            save(output/'evaluation_progress.json',dict(status='RUNNING',class_name=cls,arm=arm,elapsed=time.monotonic()-start))
        save(output/'metrics_by_class.json',result)
    macro={arm:{k:float(np.mean([result[c][arm][k] for c in result]))
                for k in ['pixel_auroc','pixel_ap','aupro_005','aupro_030']} for arm in arms}
    for arm in arms:
        macro[arm]['image_auroc']=float(np.mean([result[c][arm]['image']['auroc'] for c in result]))
        macro[arm]['image_ap']=float(np.mean([result[c][arm]['image']['ap'] for c in result]))
        macro[arm]['false_positive_images']=sum(result[c][arm]['image']['false_positive_images'] for c in result)
        macro[arm]['normal_images']=48
        macro[arm]['true_positive_images']=sum(result[c][arm]['image']['true_positive_images'] for c in result)
        macro[arm]['anomaly_images']=48
        macro[arm]['instrumented_e2e_mean_seconds']=float(np.mean([result[c][arm]['timing']['instrumented_e2e_mean'] for c in result]))
    save(output/'component_stages.json',stage_rows)
    save(output/'component_results.json',component_rows)
    save(output/'component_pairs.json',paired)
    summary=dict(status='DEVELOPMENT_PILOT_EVALUATED',evidence_class='OUR_EXPERIMENT',
        decision='EXPLORATORY_RESULTS_REQUIRE_REVIEW_NO_UNIVERSAL_BENEFIT_CLAIM',macro=macro,
        scoring=completion,classes=list(result),development_queries=96,calibration_normals=128,
        gt_mask_decodes=decoded,confirmation_decodes=0,training_updates=0,
        primary_metric='four-class equal macro AUPRO@0.05; original-resolution GT',
        pixel_bootstrap='NOT_COMPUTED_IN_FIRST_BOUNDED_RUN; point estimates are exploratory',
        uncertainty='FPR Wilson intervals per class; no pixels/components treated as independent trials',
        geometry='original AD resize/crop-to-patch then stretch to original for all arms; coverage and masks separately recorded',
        high_resolution_control='672 input; native larger bank and changed mask. Cost NOT matched a priori.',
        efficiency='instrumented run on one allocated GPU; no warm steady-state claim; M3 pays shared AnyUp computation',
        evaluation_elapsed_seconds=time.monotonic()-start)
    save(output/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    evaluate(p.parse_args().output.resolve())
