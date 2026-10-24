"""Independent portable cross-checks and descriptive summaries, no model fitting."""
import sys,csv,collections,statistics,json,gzip
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.p3_diagnosis.common import *
def rows(p):return list(csv.DictReader(p.open()))
def mean(r,k):return statistics.mean(float(x[k]) for x in r) if r else None
def median(r,k):return statistics.median(float(x[k]) for x in r) if r else None
def main():
    ar=OUT/'attribution';rr=OUT/'reference'
    for path in (ar,rr,OUT/'fallback_gallery'):
        seal=read(path/'receipt.json');assert seal['status']=='COMPLETE'
        for n,h in seal['artifacts'].items():
            if n.endswith('_distances.npz'):continue # large arrays retained on the server
            assert sha(path/n)==h,n
    gallery=read(OUT/'fallback_gallery/cases.json')
    assert gallery['source_sha256']==sha(ROOT/'scripts/p3_diagnosis/render_fallback.py')
    assert gallery['source_components_sha256']==sha(OUT/'paired_components.csv')
    # Bind today's remote metadata to the original locally sealed A-F inventories.
    af=ROOT/'research/outputs/course_p3_af_v1';seal=read(af/'artifact_manifest.json')['sha256'];historic={}
    names=['new_feature_inventory.json.gz','banks_metadata.json','scores.json.gz']
    for name in names:assert sha(af/name)==seal[name],name
    with gzip.open(af/names[0],'rt') as f:historic.update(json.load(f))
    for b in read(af/'banks_metadata.json'):historic[f"runs/course_p3_af_v1/banks/{b['class_name']}/{b['seed']}.npz"]=b['sha256']
    with gzip.open(af/'scores.json.gz','rt') as f:oldrows=json.load(f)
    for r in oldrows:historic[f"runs/course_p3_af_v1/raw/{r['seed']}/{r['class_name']}/{key(r['image']+'|'+r['condition'])}.npz"]=r['raw_sha256']
    historical_checks=0
    for path,digest in read(rr/'input_hashes.json').items():
        if not path.endswith('.npz'):continue
        rel='runs/course_p3_af_v1/'+path.split('/runs/course_p3_af_v1/')[1]
        assert historic[rel]==digest,rel;historical_checks+=1
    images=rows(ar/'image_metrics.csv');pairs=rows(ar/'paired_images.csv');components=rows(ar/'components.csv');summary=rows(ar/'paired_summary.csv')
    official=read(ENTRY/'moving_v1/evaluation_results/metrics.json');checks=0
    for r in official:
        if r['arm'] not in ['HiFusion','StaticHi','StaticLo','MovingHi','MovingLo'] or r['mode']!='independent':continue
        subset=[x for x in images if int(x['seed'])==r['seed'] and x['condition']==r['condition'] and x['arm']==r['arm']]
        assert len(subset)==150
        for metric,y,d in [('TP',1,True),('FP',0,True),('FN',1,False),('TN',0,False)]:
            assert sum(int(x['label'])==y and (x['decision']=='True')==d for x in subset)==r[metric];checks+=1
        tp=sum(int(x['pixel_TP']) for x in subset);gt=sum(int(x['gt_pixels']) for x in subset)
        assert abs(tp/gt-r['pixel_recall'])<1e-12;checks+=1
        assert abs(sum(int(x['pixel_FP']) for x in subset if x['label']=='0')/50-r['normal_fp_pixels_per_image'])<1e-12;checks+=1
    for s in summary:
        subset=[x for x in pairs if x['seed']==s['seed'] and x['condition']==s['condition'] and x['control']==s['control']]
        for name in ['rescued_FN','lost_TP','corrected_FP','introduced_FP','both_TP','both_FN','both_FP','both_TN']:
            assert sum(x['change']==name for x in subset)==int(s[name]);checks+=1
    totals=[]
    for ctrl in ['HiFusion','StaticHi','StaticLo','MovingLo']:
        subset=[x for x in pairs if x['control']==ctrl];out={'control':ctrl}
        for name in ['rescued_FN','lost_TP','corrected_FP','introduced_FP']:
            sub=[x for x in subset if x['change']==name]
            out[name]=len(sub);out[name+'_unique_images']=len({x['image'] for x in sub})
            out[name+'_rejected']=sum(x['moving_rejected']=='True' for x in sub)
        totals.append(out)
    component_summary=[]
    for arm in ['HiFusion','StaticHi','StaticLo','MovingHi','MovingLo']:
        for group in ['all','tiny','small','large','support_lt99','support_ge99','overlap_ge50','overlap_lt50','edge_ge25','edge_lt25']:
            sub=[x for x in components if x['arm']==arm and (group=='all' or x['size_bin']==group or (group=='support_lt99' and float(x['moving_support_fraction'])<.99) or (group=='support_ge99' and float(x['moving_support_fraction'])>=.99) or (group=='overlap_ge50' and float(x['moving_overlap_fraction'])>=.5) or (group=='overlap_lt50' and float(x['moving_overlap_fraction'])<.5) or (group=='edge_ge25' and float(x['moving_edge14_fraction'])>=.25) or (group=='edge_lt25' and float(x['moving_edge14_fraction'])<.25))]
            component_summary.append(dict(arm=arm,stratum=group,component_decisions=len(sub),unique_image_condition_components=len({(x['image'],x['condition'],x['component']) for x in sub}),coverage=mean(sub,'coverage'),e2e_coverage=mean(sub,'e2e_coverage'),local_pro5=mean(sub,'local_pro5'),local_bg5_coverage=mean(sub,'background_q95_coverage')))
    source=rows(rr/'patch_summary.csv');source_summary=[]
    for cls in ['chewinggum','capsules']:
        for seed in ['17','29','43']:
            for group in ['normal_fit','normal_threshold','diagnostic_defect','diagnostic_normal']:
                sub=[x for x in source if x['class_name']==cls and x['seed']==seed and ((x['role']==group) or (x['role']=='diagnostic_test' and x['stratum']==('defect_foreground' if group=='diagnostic_defect' else 'normal_foreground') and group in ['diagnostic_defect','diagnostic_normal']))]
                source_summary.append(dict(class_name=cls,seed=int(seed),group=group,images=len(sub),median_image_gap=median(sub,'gap_median'),mean_image_gap=mean(sub,'gap_mean'),median_image_relative_gap=median(sub,'relative_gap_median'),mean_ordinary_gap=mean(sub,'ordinary_gap_mean'),mean_source_excess=mean(sub,'source_excess_mean'),mean_dominant_source_share=mean(sub,'dominant_source_share')))
    contrasts=[]
    for cls in ['chewinggum','capsules']:
        for seed in (17,29,43):
            a=next(x for x in source_summary if x['class_name']==cls and x['seed']==seed and x['group']=='diagnostic_defect')
            b=next(x for x in source_summary if x['class_name']==cls and x['seed']==seed and x['group']=='normal_fit')
            contrasts.append(dict(class_name=cls,seed=seed,defect_images=a['images'],defect_minus_normal_median_gap=a['median_image_gap']-b['median_image_gap'],defect_minus_normal_relative_gap=a['median_image_relative_gap']-b['median_image_relative_gap'],defect_minus_normal_excess=a['mean_source_excess']-b['mean_source_excess']))
    csvwrite(OUT/'paired_totals.csv',totals);csvwrite(OUT/'component_summary.csv',component_summary);csvwrite(OUT/'source_summary.csv',source_summary);csvwrite(OUT/'source_contrasts.csv',contrasts)
    image_lookup={(x['seed'],x['condition'],x['image']):x for x in images if x['arm']=='MovingHi'}
    component_lookup={(x['seed'],x['condition'],x['image'],x['component']):x for x in components if x['arm']=='StaticHi'}
    buckets=collections.defaultdict(list);paired_components=[]
    for x in components:
        if x['arm']!='MovingHi':continue
        k=(x['seed'],x['condition'],x['image'],x['component']);im=image_lookup[k[:3]]
        group='rejected_whole_only' if im['moving_rejected']=='True' else 'accepted_partial_support' if float(x['moving_support_fraction'])<.99 else 'accepted_full_support'
        other=component_lookup[k];item=dict(seed=int(x['seed']),condition=x['condition'],image=x['image'],component=int(x['component']),group=group,reason=im['moving_reasons'],delta_local_pro5=float(x['local_pro5'])-float(other['local_pro5']),delta_coverage=float(x['coverage'])-float(other['coverage']))
        buckets[group].append(item);paired_components.append(item)
    net=sum(x['delta_local_pro5'] for x in paired_components)
    fallback=[]
    for group,sub in buckets.items():
        total=sum(x['delta_local_pro5'] for x in sub)
        fallback.append(dict(group=group,component_decisions=len(sub),unique_images=len({x['image'] for x in sub}),unique_image_conditions=len({(x['image'],x['condition']) for x in sub}),mean_delta_local_pro5=mean(sub,'delta_local_pro5'),sum_delta_local_pro5=total,fraction_of_total_net_change=total/net,mean_delta_coverage=mean(sub,'delta_coverage')))
    assert sum(x['component_decisions'] for x in fallback)==3834
    csvwrite(OUT/'paired_components.csv',paired_components);csvwrite(OUT/'fallback_decomposition.csv',fallback)
    lost=[x for x in pairs if x['control']=='StaticHi' and x['change']=='lost_TP'];save(OUT/'lost_detection_cases.json',lost)
    save(OUT/'portable_audit.json',dict(status='PASS',independent_scalar_count_checks=checks,historical_af_file_hash_checks=historical_checks,attribution_receipt_sha256=sha(ar/'receipt.json'),reference_receipt_sha256=sha(rr/'receipt.json'),large_source_distance_arrays='remote only; not replayed by portable audit',rows=dict(images=len(images),pairs=len(pairs),components=len(components),source_summaries=len(source))))
    print(json.dumps(dict(checks=checks,paired_totals=totals,source_contrasts=contrasts),indent=2))
if __name__=='__main__':main()
