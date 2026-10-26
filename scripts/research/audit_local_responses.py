#!/usr/bin/env python3
"""Independent standard-library audit of local-response summaries and gates.

No production analysis imports and no feature/mask regeneration. The audit
checks aggregation of authenticated blob/GT-match payloads, fixed-direction
contrasts, and the decision-only gate using original scalar/component assets.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

PROTOCOL_SHA = 'd5391a5d59d913c9398cb4e6e2f1603c50e99704dd51df2d9bb4fd40d8790177'
GROUPS = ('normal_FP','normal_TN','all_HF_positive_small','failure242_small',
          'failure64_all_HF_positive_small','HF_positive_large_only','HF_positive_off_GT')
DEFECT_GROUPS = ('all_HF_positive_small','failure242_small','failure64_all_HF_positive_small')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    path = Path(path)
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as stream:
        return json.load(stream)


def readcsv(path):
    path = Path(path)
    with (gzip.open(path,'rt',newline='') if path.suffix=='.gz' else path.open(newline='')) as stream:
        return list(csv.DictReader(stream))


def ident(row):
    return row['class_name'],int(row['seed']),row['condition'],row['image']


def index(items, identity):
    result={}
    for row in items:
        k=identity(row)
        require(k not in result,'Duplicate identity: '+str(k))
        result[k]=row
    return result


def close(actual, expected, label, tolerance=1e-10):
    if expected is None:
        require(actual in ('',None),'Expected null: '+label)
    elif isinstance(expected,bool):
        require(actual in (expected,str(expected),'1' if expected else '0'),'Boolean mismatch: '+label)
    elif isinstance(expected,str):
        require(actual==expected,'String mismatch: '+label)
    else:
        require(math.isfinite(float(actual)) and math.isfinite(float(expected)),'Nonfinite: '+label)
        require(abs(float(actual)-float(expected)) <= tolerance,'Numeric mismatch '+label+': '+str((actual,expected)))


def check_fields(actual, expected, label):
    for field,value in expected.items():
        require(field in actual,'Missing field: '+label+'/'+field)
        close(actual[field],value,label+'/'+field)


def quantile(values, p):
    require(values,'Quantile empty input')
    ordered=sorted(values)
    at=(len(ordered)-1)*p
    left=int(math.floor(at));right=int(math.ceil(at))
    return ordered[left]+(at-left)*(ordered[right]-ordered[left])


def distribution(values):
    if not values:
        return dict(n=0,minimum=None,q25=None,median=None,q75=None,maximum=None)
    return dict(n=len(values),minimum=min(values),q25=quantile(values,.25),
                median=statistics.median(values),q75=quantile(values,.75),maximum=max(values))


def auc(positive, negative):
    if not positive or not negative:
        return None
    # Bucket counts avoid importing the producer's broadcast comparison.
    p,n=Counter(positive),Counter(negative)
    below=0.;concordant=0.
    for value in sorted(set(p)|set(n)):
        concordant += p[value]*(below+.5*n[value])
        below += n[value]
    return concordant/(len(positive)*len(negative))


def validate_hashes(root, plan, extracted, comparison):
    for name,expected in plan['input_sha256'].items():
        require(digest(root/name)==expected,'Changed frozen source: '+name)
    ext=load(extracted/'receipt.json')
    comp=load(comparison/'receipt.json')
    require(ext['status'].startswith('PASS'),'Extraction status')
    require(comp['status']=='COMPLETE_DESCRIPTIVE_LOCAL_RESPONSE_COMPARISON','Comparison status')
    require(ext['protocol_sha256']==comp['protocol_sha256']==PROTOCOL_SHA,'Protocol mismatch')
    require(comp['extractor_receipt_sha256']==digest(extracted/'receipt.json'),'Extractor receipt mismatch')
    require(comp['analyzer_sha256']==digest(root/'scripts/research/compare_local_responses.py'),'Comparison source mismatch')
    require(ext['extractor_sha256']==digest(root/'scripts/research/extract_local_responses.py'),'Extraction source mismatch')
    require(ext['helper_sha256']==digest(root/'scripts/research/extract_rank_error_maps.py'),'Pinned helper mismatch')
    for name,sha in ext['output_sha256'].items():
        require(digest(extracted/name)==sha,'Extracted artifact mismatch: '+name)
    thread_observations=ext['runtime']['thread_observations']
    require({r['stage'] for r in thread_observations}=={'startup','first_load_views','atlas_complete'},'Runtime thread audit coverage')
    require(all(r['linux_task_count']==1 and not r['opencv_opencl'] for r in thread_observations),'Runtime thread/OpenCL violation')
    require(sum(g['strict_decision_checks'] for g in ext['groups'].values())==79920 and
            all(g['max_readout_error']==0 for g in ext['groups'].values()),'Historical scalar/decision parity scope')
    expected={'image_feature_medians.csv.gz','blob_gt_labels.csv.gz','group_coverage.csv',
              'feature_distributions.csv','feature_contrasts.csv'}
    require(set(comp['output_sha256'])==expected,'Unexpected comparison output manifest')
    for name,sha in comp['output_sha256'].items():
        require(digest(comparison/name)==sha,'Comparison artifact mismatch: '+name)
    return ext,comp


def audit_comparison(root, extracted, comparison, plan):
    ext,comp=validate_hashes(root,plan,extracted,comparison)
    images=index(load(extracted/'images.json.gz'),ident)
    matches=index(load(extracted/'matches.json.gz'),ident)
    blob_list=load(extracted/'blobs.json.gz')
    blobs=index(blob_list,lambda r:ident(r)+(r['blob_id'],))
    blobs_by=defaultdict(list)
    for k,b in blobs.items():
        require(k[:4] in images,'Unknown blob image')
        blobs_by[k[:4]].append(b)
    require(len(images)==13320 and len(matches)==11520,'Extracted image scope')
    prior=root/'research/outputs/rank_error_bridge_v1'
    paired=index([r for r in readcsv(prior/'results/paired_images.csv.gz')
                  if r['baseline']=='HiFusion' and r['candidate']=='HF_top'],ident)
    require(len(paired)==11520 and set(matches)==set(paired),'Paired image scope')
    failed={k for k,r in paired.items() if r['transition']=='TP_to_FN' and r['has_small']=='1'}
    failure_ids={k[3] for k in failed}
    require(len(failed)==242 and len(failure_ids)==64,'Prior failure selection')
    features=plan['primary_diagnosis']['features']
    require(len(features)==12 and len(set(features))==12,'Feature coverage')
    expected_labels={};expected_observations={};pop={}
    old_components=defaultdict(dict)
    for c in load(prior/'map_extract/components.json.gz'):
        old_components[ident(c)][c['component_id']]=c
    for k,prior_row in paired.items():
        bb=blobs_by[k]
        require(len(bb)==images[k]['blob_count'],'Blob count')
        gt=matches[k]
        gs=index(gt['gt_components'],lambda r:r['component_id'])
        require(set(gs)==set(old_components[k]),'GT component identity')
        for cid,g in gs.items():
            require(g['area']==old_components[k][cid]['area'] and g['small']==(g['area']<=196),'GT component area/small mismatch')
        bm=index(gt['blob_matches'],lambda r:r['blob_id'])
        require(set(bm)=={b['blob_id'] for b in bb},'Blob matching coverage')
        eligibility={};hit_pixels=Counter()
        for b in bb:
            require(set(b['features'])==set(features),'Feature schema')
            require(all(v is None or math.isfinite(v) for v in b['features'].values()),'Nonfinite feature')
            area=b['features']['area'];x0,y0,x1,y1=b['bbox_xyxy'];px,py=b['peak_xy']
            require(isinstance(area,int) and 0<area<=(x1-x0)*(y1-y0),'Invalid blob area/bbox')
            require(0<=x0<=px<x1<=448 and 0<=y0<=py<y1<=448,'Invalid peak/bbox coordinates')
            close(b['features']['area_fraction'],area/(448*448),'Blob area fraction')
            close(b['features']['bbox_fill'],area/((x1-x0)*(y1-y0)),'Blob bbox fill')
            close(b['features']['peak_border_distance'],min(px,py,447-px,447-py),'Blob peak border distance')
            require(b['validity']=={f:v is not None for f,v in b['features'].items()},'Feature validity flags')
            require(b['ring_valid']==(b['features']['ring_contrast_ratio'] is not None),'Ring validity flag')
            for f in ('border14_fraction','W_support_fraction','H_support_fraction','L_support_fraction'):
                require(0<=b['features'][f]<=1,'Invalid support fraction')
            match=bm[b['blob_id']]
            intersections=match['gt_intersections']
            require(len({x['component_id'] for x in intersections})==len(intersections),'Duplicate GT intersection')
            for x in intersections:
                require(x['component_id'] in gs,'Unknown GT intersection')
                g=gs[x['component_id']]
                require(x['area']==g['area'] and x['small']==g['small'],'Intersection GT metadata')
                require(0<x['overlap_pixels']<=min(g['area'],b['features']['area']),'Invalid overlap')
                hit_pixels[x['component_id']]+=x['overlap_pixels']
            require(sum(x['overlap_pixels'] for x in intersections)<=area,'Total GT intersection exceeds blob')
            small=any(x['small'] for x in intersections)
            large=any(not x['small'] for x in intersections)
            eligibility[b['blob_id']]=(small,large)
            expected_labels[k+(b['blob_id'],)]=dict(label=int(prior_row['label']),
                original_HF_prediction=int(prior_row['baseline_prediction']),failed242=int(k in failed),
                within64=int(k[3] in failure_ids),overlaps_small=int(small),overlaps_large=int(large),
                gt_overlap_pixels=sum(x['overlap_pixels'] for x in intersections),
                small_gt_overlap_pixels=sum(x['overlap_pixels'] for x in intersections if x['small']),
                peak_gt_component_id=match.get('peak_gt_component_id'),is_small_peak=match.get('is_small_peak'))
        require(all(hit_pixels[cid]==c['hits']['HF'] for cid,c in old_components[k].items()),'Blob-GT overlap differs from original HF component hits')
        label,prediction=int(prior_row['label']),int(prior_row['baseline_prediction'])
        allowed=[]
        if label==0:
            allowed=['normal_FP' if prediction else 'normal_TN']
        elif prediction:
            allowed=['HF_positive_large_only','HF_positive_off_GT']
            if prior_row['has_small']=='1':
                allowed.append('all_HF_positive_small')
                if k in failed:allowed.append('failure242_small')
                if k[3] in failure_ids:allowed.append('failure64_all_HF_positive_small')
        for group in allowed:
            if group in ('normal_FP','normal_TN'):
                selected=bb
            elif group in DEFECT_GROUPS:
                selected=[b for b in bb if eligibility[b['blob_id']][0]]
            elif group=='HF_positive_large_only':
                selected=[b for b in bb if eligibility[b['blob_id']]==(False,True)]
            else:
                selected=[b for b in bb if eligibility[b['blob_id']]==(False,False)]
            obs_key=(group,)+k
            medians={}
            for feature in features:
                values=[b['features'][feature] for b in selected if b['features'][feature] is not None]
                medians[feature]=statistics.median(values) if values else None
            expected_observations[obs_key]=dict(eligible_blobs=len(selected),**medians)
            pop[obs_key]=dict(pixel_empty=int(not bb),no_eligible_blob=int(not selected),
                eligible_blobs=len(selected),mixed_small_large_blobs=sum(eligibility[b['blob_id']]==(True,True) for b in selected))
    observed=index(readcsv(comparison/'image_feature_medians.csv.gz'),lambda r:(r['group'],)+ident(r))
    require(set(observed)==set(expected_observations),'Image median group coverage')
    for k,v in expected_observations.items():check_fields(observed[k],v,'image medians/'+str(k))
    labels=index(readcsv(comparison/'blob_gt_labels.csv.gz'),lambda r:ident(r)+(int(r['blob_id']),))
    require(set(labels)==set(expected_labels),'Blob label coverage')
    for k,v in expected_labels.items():check_fields(labels[k],v,'blob GT label/'+str(k))
    coverage=index(readcsv(comparison/'group_coverage.csv'),lambda r:(r['class_name'],r['condition'],str(r['seed']),r['group']))
    distributions=index(readcsv(comparison/'feature_distributions.csv'),lambda r:(r['class_name'],r['condition'],str(r['seed']),r['group'],r['feature']))
    contrasts=index(readcsv(comparison/'feature_contrasts.csv'),lambda r:(r['class_name'],r['condition'],str(r['seed']),r['defect_group'],r['feature']))
    expected_coverage=set();expected_distributions=set();expected_contrasts=set()
    for cls in plan['scope']['classes']:
        for condition in plan['scope']['conditions']:
            for seed in ('pooled','17','29','43'):
                scope=(cls,condition,seed)
                selected={g:[(k,v) for k,v in expected_observations.items() if k[0]==g and k[1]==cls and k[3]==condition
                             and (seed=='pooled' or str(k[2])==seed)] for g in GROUPS}
                for group,items in selected.items():
                    ck=scope+(group,);expected_coverage.add(ck)
                    expected=dict(observations=len(items),unique_images=len({k[4] for k,_ in items}),
                                  **{f:sum(pop[k][f] for k,_ in items) for f in ('pixel_empty','no_eligible_blob','eligible_blobs','mixed_small_large_blobs')})
                    require(ck in coverage,'Missing coverage row');check_fields(coverage[ck],expected,'coverage/'+str(ck))
                    for feature in features:
                        dk=ck+(feature,);expected_distributions.add(dk)
                        valid=[(k,v[feature]) for k,v in items if v[feature] is not None]
                        expected=dict(unique_images=len({k[4] for k,v in valid}),invalid_observations=len(items)-len(valid),
                                      **distribution([v for k,v in valid]))
                        require(dk in distributions,'Missing distribution row');check_fields(distributions[dk],expected,'distribution/'+str(dk))
                for group in DEFECT_GROUPS:
                    for feature in features:
                        ck=scope+(group,feature);expected_contrasts.add(ck)
                        positive=[v[feature] for k,v in selected[group] if v[feature] is not None]
                        negative=[v[feature] for k,v in selected['normal_FP'] if v[feature] is not None]
                        expected=dict(normal_group='normal_FP',defect_observations=len(positive),normal_observations=len(negative),
                                      directional_auc=auc(positive,negative),direction='larger predicts matched small defect; no sign selection')
                        require(ck in contrasts,'Missing contrast row');check_fields(contrasts[ck],expected,'contrast/'+str(ck))
    require(set(coverage)==expected_coverage and set(distributions)==expected_distributions and set(contrasts)==expected_contrasts,'Unexpected extra summary rows')
    return dict(status='PASS_INDEPENDENT_BLOB_AGGREGATION',extractor_receipt_sha256=digest(extracted/'receipt.json'),
        comparison_receipt_sha256=digest(comparison/'receipt.json'),images_verified=len(images),test_observations_verified=len(paired),
        test_blob_labels_verified=len(labels),all_blob_payload_rows=len(blob_list),image_feature_medians_verified=len(observed),
        coverage_rows_verified=len(coverage),distribution_rows_verified=len(distributions),fixed_direction_AUC_rows_verified=len(contrasts),
        blob_geometry_derived_features_verified=['area_fraction','bbox_fill','peak_border_distance'],
        original_HF_component_hit_pixels_verified=True,runtime_thread_observations_verified=True,
        raw_maps_recomputed=False,GT_component_geometry_recomputed=False)


def audit_gate(root, gate, plan):
    receipt=load(gate/'receipt.json')
    require(receipt['status']=='COMPLETE_FROZEN_DEVELOPMENT_REPLAY' and receipt['protocol_sha256']==PROTOCOL_SHA,'Gate receipt status/identity')
    require(receipt['analyzer_sha256']==digest(root/'scripts/research/analyze_pixel_supported_gate.py'),'Gate source mismatch')
    for name,expected in receipt['input_sha256'].items():require(digest(root/name)==expected,'Gate input mismatch: '+name)
    for name,expected in plan['input_sha256'].items():require(receipt['input_sha256'][name]==expected,'Missing frozen gate input')
    for name,expected in receipt['output_sha256'].items():require(digest(gate/name)==expected,'Gate output mismatch: '+name)
    prior=root/'research/outputs/rank_error_bridge_v1'
    source=root/'research/outputs/p3_crop_boundary_v1/evidence/crop6_v1'
    raw=index(load(prior/'map_extract/readouts.json.gz'),ident)
    components=defaultdict(list)
    for c in load(prior/'map_extract/components.json.gz'):components[ident(c)].append(c)
    pairs=index([r for r in readcsv(prior/'results/paired_images.csv.gz')
                 if r['baseline']=='HiFusion' and r['candidate']=='HF_top'],ident)
    failed={k for k,r in pairs.items() if r['transition']=='TP_to_FN' and r['has_small']=='1'}
    expected={};grouped=defaultdict(list)
    for cls in plan['scope']['classes']:
        for seed in plan['scope']['seeds']:
            folder=source/'groups'/f'{cls}_s{seed}'
            original=load(folder/'scores.json');params=load(folder/'parameters.json')['arms']['HiFusion']
            normal=[r for r in original if r['group']=='normal_threshold']
            require(len(normal)==50,'Gate calibration count')
            px=sorted(raw[ident(r)]['maps']['HF']['max'] for r in normal)[48]
            threshold=sorted(r['scores']['HiFusion'] for r in normal)[48]
            require(threshold==params['threshold'],'Gate image threshold')
            ztop=lambda k:(raw[k]['maps']['HF']['top']-params['top']['median'])/params['top']['iqr']
            top_threshold=sorted(ztop(ident(r)) for r in normal)[48]
            for r in original:
                if r['group']!='test':continue
                k=ident(r);cc=components[k];small=[c for c in cc if c['area']<=196];large=[c for c in cc if c['area']>196]
                raw_max=raw[k]['maps']['HF']['max'];pixel_positive=raw_max>px
                old=r['scores']['HiFusion']>threshold;new=old and pixel_positive
                y=int(raw[k]['label']);small_hits=sum(c['hits']['HF']>0 for c in small);large_hits=sum(c['hits']['HF']>0 for c in large)
                stratum='small_gt_hit' if small_hits else 'large_gt_hit_only' if large_hits else 'pixel_positive_no_gt_hit' if pixel_positive else 'pixel_empty'
                require(pixel_positive or not(small_hits or large_hits),'Positive GT hit in empty binary mask')
                require(new*small_hits==old*small_hits and new*large_hits==old*large_hits,'Gate lost localized component')
                state=lambda alarm:('TP' if alarm else 'FN') if y else ('FP' if alarm else 'TN')
                row=dict(label=y,baseline_prediction=int(old),candidate_prediction=int(new),transition=state(old)+'_to_'+state(new),
                    pixel_positive=int(pixel_positive),raw_max=raw_max,pixel_threshold=px,original_score=r['scores']['HiFusion'],
                    original_threshold=threshold,stratum=stratum,has_small=int(bool(small)),only_small=int(bool(cc) and not large),
                    small_local_hits=small_hits,large_local_hits=large_hits)
                expected[k]=dict(row=row,small=small,components=cc,ztop=ztop(k),top_threshold=top_threshold,
                    zmax=(raw_max-params['max']['median'])/params['max']['iqr'])
                grouped[k[:3]].append(k)
    require(len(expected)==11520 and len(grouped)==72,'Gate observation coverage')
    saved=index(readcsv(gate/'paired_observations.csv.gz'),ident)
    require(set(saved)==set(expected),'Gate paired coverage')
    for k,d in expected.items():check_fields(saved[k],d['row'],'gate observation/'+str(k))
    revoked=index(readcsv(gate/'revoked_alarm_ids.csv'),ident)
    removed={k:d for k,d in expected.items() if d['row']['baseline_prediction']!=d['row']['candidate_prediction']}
    require(set(revoked)==set(removed),'Revoked alarm identities')
    for k,d in removed.items():check_fields(revoked[k],d['row'],'revoked/'+str(k))
    cells={}
    sum_fields=('TP','FP','FN','TN','small_images','small_image_TP','only_small_images','only_small_TP','small_components',
                'small_hits','small_coverage_sum','gated_small_hits','gated_small_coverage_sum','all_components','gated_all_hits','gated_all_coverage_sum')
    for group,keys in grouped.items():
        for method,prediction in [('HiFusion','baseline_prediction'),('HF_pixel_supported','candidate_prediction')]:
            aggregate={f:0 for f in sum_fields}
            for k in keys:
                d=expected[k];r=d['row'];p=r[prediction];cc=d['components'];sm=d['small']
                outcome=('TP' if p else 'FN') if r['label'] else ('FP' if p else 'TN')
                aggregate[outcome]+=1
                aggregate['small_images']+=bool(sm);aggregate['small_image_TP']+=p*bool(sm)
                aggregate['only_small_images']+=r['only_small'];aggregate['only_small_TP']+=p*r['only_small']
                aggregate['small_components']+=len(sm);aggregate['small_hits']+=r['small_local_hits']
                aggregate['small_coverage_sum']+=math.fsum(c['hits']['HF']/c['area'] for c in sm)
                aggregate['gated_small_hits']+=p*r['small_local_hits']
                aggregate['gated_small_coverage_sum']+=p*math.fsum(c['hits']['HF']/c['area'] for c in sm)
                aggregate['all_components']+=len(cc);aggregate['gated_all_hits']+=p*(r['small_local_hits']+r['large_local_hits'])
                aggregate['gated_all_coverage_sum']+=p*math.fsum(c['hits']['HF']/c['area'] for c in cc)
            for metric,num,den in [('recall','TP',aggregate['TP']+aggregate['FN']),('fpr','FP',aggregate['FP']+aggregate['TN']),
                ('small_recall','small_image_TP',aggregate['small_images']),('only_small_recall','only_small_TP',aggregate['only_small_images']),
                ('gated_small_hit_rate','gated_small_hits',aggregate['small_components']),('gated_small_mean_coverage','gated_small_coverage_sum',aggregate['small_components'])]:
                aggregate[metric]=aggregate[num]/den if den else None
            cells[group+(method,)]=aggregate
    saved_cells=index(readcsv(gate/'cells.csv'),lambda r:(r['class_name'],int(r['seed']),r['condition'],r['method']))
    require(set(saved_cells)==set(cells),'Gate cell coverage')
    for k,v in cells.items():check_fields(saved_cells[k],v,'gate cell/'+str(k))
    summaries={}
    for scope in ['all4']+plan['scope']['conditions']:
        for method in ['HiFusion','HF_pixel_supported']:
            selected=[v for k,v in cells.items() if k[3]==method and (scope=='all4' or k[2]==scope)]
            fields=('TP','FP','FN','TN','small_images','small_image_TP','only_small_images','only_small_TP','small_components',
                    'gated_small_hits','gated_small_coverage_sum','gated_all_hits','gated_all_coverage_sum')
            aggregate={f:math.fsum(v[f] for v in selected) for f in fields}
            aggregate.update(cells=len(selected),macro_fpr=statistics.mean(v['fpr'] for v in selected),macro_recall=statistics.mean(v['recall'] for v in selected))
            for metric,num,den in [('small_image_recall','small_image_TP','small_images'),('only_small_image_recall','only_small_TP','only_small_images'),
                                  ('gated_small_hit_rate','gated_small_hits','small_components'),('gated_small_mean_coverage','gated_small_coverage_sum','small_components')]:
                aggregate[metric]=aggregate[num]/aggregate[den] if aggregate[den] else None
            summaries[scope,method]=aggregate
    saved_summaries=index(readcsv(gate/'summary.csv'),lambda r:(r['scope'],r['method']))
    require(set(saved_summaries)==set(summaries),'Gate summary coverage')
    for k,v in summaries.items():check_fields(saved_summaries[k],v,'gate summary/'+str(k))
    bounds=index(readcsv(gate/'normal_FP_upper_bounds.csv'),lambda r:(r['class_name'],int(r['seed']),r['condition']))
    require(set(bounds)==set(grouped),'Normal bound coverage')
    for group,keys in grouped.items():
        rr=[expected[k]['row'] for k in keys if expected[k]['row']['label']==0]
        empty=sum(r['baseline_prediction'] and not r['pixel_positive'] for r in rr)
        check_fields(bounds[group],dict(normal_observations=len(rr),baseline_FP=sum(r['baseline_prediction'] for r in rr),
            retained_pixel_positive_FP=sum(r['candidate_prediction'] for r in rr),removable_pixel_empty_FP_upper_bound=empty,realized_FP_removed=empty),'FP bound')

    prior_observations=index(readcsv(gate/'prior_failure_observations.csv'),ident)
    require(set(prior_observations)==failed and len(failed)==242,'Prior failure coverage')
    failure_values={}
    for k in failed:
        d=expected[k];r=d['row'];sm=d['small'];cc=d['components']
        v=dict(stratum=r['stratum'],only_small=r['only_small'],small_components=len(sm),large_components=len(cc)-len(sm),
            small_local_hits=r['small_local_hits'],large_local_hits=r['large_local_hits'],small_local_coverage_sum=math.fsum(c['hits']['HF']/c['area'] for c in sm),
            original_score=r['original_score'],top_only_score=d['ztop'],original_threshold=r['original_threshold'],top_only_threshold=d['top_threshold'],
            raw_top=raw[k]['maps']['HF']['top'],raw_max=r['raw_max'],pixel_threshold=r['pixel_threshold'],zmax=d['zmax'],max_dominates=int(d['zmax']>d['ztop']))
        check_fields(prior_observations[k],v,'prior failure/'+str(k));failure_values[k]=v
    by_image=defaultdict(list)
    for k in failed:by_image[k[3]].append(k)
    prior_images=index(readcsv(gate/'prior_failure_images.csv'),lambda r:r['image'])
    require(set(prior_images)==set(by_image) and len(by_image)==64,'Prior 64 image coverage')
    reps={r['image']:r for r in plan['prior_failure_cohort']['representatives']}
    for image,keys in by_image.items():
        counts=Counter(failure_values[k]['stratum'] for k in keys)
        require(len(keys)==reps[image]['lost_observations'],'Frozen repetition count')
        check_fields(prior_images[image],dict(class_name=keys[0][0],observations=len(keys),
            exclusive_image_stratum=next(iter(counts)) if len(counts)==1 else 'mixed_across_observations',
            only_small_observations=sum(failure_values[k]['only_small'] for k in keys),representative_seed=reps[image]['seed'],representative_condition=reps[image]['condition']),'prior image')
        require(json.loads(prior_images[image]['strata_counts'])==dict(counts),'Image strata count')
        require(json.loads(prior_images[image]['conditions'])==dict(Counter(k[2] for k in keys)),'Image condition count')
        require(json.loads(prior_images[image]['seeds'])==sorted({k[1] for k in keys}),'Image seed identities')
    strata_names=('small_gt_hit','large_gt_hit_only','pixel_positive_no_gt_hit','pixel_empty')
    strata=index(readcsv(gate/'prior_failure_strata.csv'),lambda r:(r['dimension'],r['group']))
    expected_strata=set()
    for dimension in ('class_name','condition','class_condition'):
        scopes=([(c,) for c in plan['scope']['classes']] if dimension=='class_name' else [(q,) for q in plan['scope']['conditions']]
                if dimension=='condition' else [(c,q) for c in plan['scope']['classes'] for q in plan['scope']['conditions']])
        for scope in scopes:
            selected=[k for k in failed if ((k[0],) if dimension=='class_name' else (k[2],) if dimension=='condition' else (k[0],k[2]))==scope]
            sk=(dimension,' / '.join(scope));expected_strata.add(sk)
            expected_row=dict(observations=len(selected),unique_images=len({k[3] for k in selected}),
                only_small=sum(failure_values[k]['only_small'] for k in selected),mixed=sum(not failure_values[k]['only_small'] for k in selected),
                **{s:sum(failure_values[k]['stratum']==s for k in selected) for s in strata_names},
                lost_small_component_hits=sum(failure_values[k]['small_local_hits'] for k in selected))
            check_fields(strata[sk],expected_row,'Prior strata')
    require(set(strata)==expected_strata,'Extra prior strata')
    old_lost=index(readcsv(gate/'prior_lost_small_components.csv'),lambda r:ident(r)+(int(r['component_id']),))
    expected_lost={}
    for k in failed:
        for c in expected[k]['small']:
            if c['hits']['HF']>0:
                expected_lost[k+(c['component_id'],)]=dict(area=c['area'],baseline_hit_pixels=c['hits']['HF'],top_only_raw_hit_pixels=c['hits']['HF'],
                    baseline_gated_hit=1,top_only_gated_hit=0,coverage=c['hits']['HF']/c['area'])
    require(set(old_lost)==set(expected_lost),'Prior lost component identities')
    for k,v in expected_lost.items():check_fields(old_lost[k],v,'Prior lost component')
    new_small=[k for k,d in removed.items() if d['row']['label'] and d['small']]
    baseline,candidate='HiFusion','HF_pixel_supported'
    gates=dict(total_FP_strictly_reduced=summaries['all4',candidate]['FP']<summaries['all4',baseline]['FP'],
        each_condition_macro_FPR_nonincrease=all(summaries[q,candidate]['macro_fpr']<=summaries[q,baseline]['macro_fpr']+1e-12 for q in plan['scope']['conditions']),
        each_condition_macro_recall_nondecrease=all(summaries[q,candidate]['macro_recall']>=summaries[q,baseline]['macro_recall']-1e-12 for q in plan['scope']['conditions']),
        zero_new_any_small_FN=not new_small,zero_lost_original_small_component_hits=True)
    require(receipt['gates']==gates,'Gate screen mismatch')
    require(receipt['screen']==('PASS_DESCRIPTIVE_SCREEN' if all(gates.values()) else 'NO_GO'),'Gate screen status mismatch')
    check_fields(receipt,dict(prior_failure_observations=242,prior_failure_unique_images=64,prior_lost_small_component_hits=len(expected_lost),
        test_observations=len(expected),unique_test_images=len({k[3] for k in expected}),class_seed_condition_cells=72,method_cell_rows=144,
        revoked_alarm_decisions=len(removed),revoked_unique_images=len({k[3] for k in removed}),revoked_normal_FP=sum(not d['row']['label'] for d in removed.values()),
        new_anomaly_FN=sum(d['row']['label'] for d in removed.values()),new_small_FN=len(new_small)),'Gate receipt')
    invariant=load(gate/'binary_mask_invariance.json')
    require(invariant==receipt['invariance'],'Invariance receipt binding')
    check_fields(invariant,dict(observations=11520,new_FP=0,recovered_FN=0,lost_gated_small_hits=0,lost_gated_all_hits=0),'Logical invariance')
    require(not invariant['raw_pixel_traversal_performed'],'Incorrect raw pixel audit claim')
    intervals=readcsv(gate/'paired_intervals.csv')
    require(len(intervals)==15,'Gate interval coverage')
    for row in intervals:
        require(int(row['draws'])==2000 and -1<=float(row['lower'])<=float(row['upper'])<=1e-12,'Monotone gate interval range')
    old_failure_ids={k[3] for k in failed}
    overlap=[k for k,d in removed.items() if d['row']['label'] and k[3] in old_failure_ids]
    return dict(status='PASS_INDEPENDENT_GATE_AND_FAILURE_REPLAY',gate_receipt_sha256=digest(gate/'receipt.json'),
        observations_verified=len(expected),method_cells_verified=len(cells),summary_rows_verified=len(summaries),
        prior_failure_observations_verified=242,prior_failure_images_verified=64,prior_strata_rows_verified=len(strata),
        prior_lost_component_identities_verified=len(old_lost),FP_bound_rows_verified=len(bounds),revoked_alarm_decisions=len(removed),
        revoked_normal_FP=sum(not d['row']['label'] for d in removed.values()),new_anomaly_FN=sum(d['row']['label'] for d in removed.values()),
        revoked_normal_FP_unique_images=len({k[3] for k,d in removed.items() if not d['row']['label']}),
        new_anomaly_FN_unique_images=len({k[3] for k,d in removed.items() if d['row']['label']}),
        new_small_FN=len(new_small),new_small_FN_unique_images=len({k[3] for k in new_small}),
        prior64_image_overlap=dict(new_FN_observations=len(overlap),unique_images=len({k[3] for k in overlap}),
            image_ids=sorted({k[3] for k in overlap}),prior242_exact_observation_overlap=len(set(removed)&failed),
            interpretation='Preserving the 242 selected observations does not protect all seed/condition observations of the 64 original images.'),
        screen=receipt['screen'],gates=gates,logical_binary_mask_identity_verified=True,
        raw_pixel_masks_reconstructed=False,bootstrap_recomputed=False)


def self_test():
    require(auc([1,1],[1,1])==.5 and auc([1],[2])==0. and auc([2],[1])==1.,'Fixed direction/tie AUC')
    require(auc([], [1]) is None and distribution([])['median'] is None,'Empty groups')
    require(distribution([1,5,9])==dict(n=3,minimum=1,q25=3.,median=5,q75=7.,maximum=9),'Hand quantiles')
    # A large blob count must not implicitly weight an image more than one blob.
    require(statistics.median([1,2,9])==2 and statistics.median([2,8])==5,'Nested image median')
    close('False',False,'CSV boolean false');close('True',True,'CSV boolean true')
    for image_alarm in (0,1):
        for mask in ([0,0],[1,0],[1,1]):
            gate=image_alarm*int(any(mask))
            require([gate*x for x in mask]==[image_alarm*x for x in mask],'Pointwise gate identity')
    try:close(1,2,'corrupt fixture')
    except ValueError:pass
    else:raise ValueError('Failed corruption detection')
    print('PASS: fixed AUC direction/ties, empty groups, linear quantiles, nested medians, gate identity, corruption')


def main(args):
    started=time.perf_counter()
    root=args.root.resolve();output=args.output.resolve()
    require(not output.exists(),'Never overwrite audit output')
    path=root/'research/outputs/local_response_diagnosis_v1/protocol.json'
    require(digest(path)==PROTOCOL_SHA,'Frozen protocol changed')
    plan=load(path)
    report=dict(status='PASS_INDEPENDENT_LOCAL_RESPONSE_AUDIT',protocol_sha256=PROTOCOL_SHA,
                auditor_sha256=digest(__file__),bootstrap_recomputed=False,
                limitations=['Aggregation-only audit from authenticated scalar/blob/GT-match exports; no raw-map feature recomputation.',
                             'No independent bootstrap samples or quantiles; no independence, causal or generalization claim.'])
    if args.extracted and args.comparison:
        report['blob_comparison']=audit_comparison(root,args.extracted.resolve(),args.comparison.resolve(),plan)
    if args.gate:
        report['gate']=audit_gate(root,args.gate.resolve(),plan)
    require('blob_comparison' in report or 'gate' in report,'No audit input supplied')
    report['elapsed_seconds']=time.perf_counter()-started
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({k:report[k] for k in ('status','elapsed_seconds')}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','extracted','comparison','gate','output'):parser.add_argument('--'+name,type=Path)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    else:
        require(args.root and args.output,'Root and output required')
        main(args)
