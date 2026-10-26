"""CPU descriptive study of sealed REGION losses with actual small GT hits.

Reuses frozen GT-free blob descriptors; GT eligibility remains an explicitly
oracle diagnostic. No fitting, score modification, threshold choice or GPU.
"""
import argparse,collections,csv,gzip,hashlib,json,math,statistics
from pathlib import Path


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p)) as f:return json.load(f)
def csvread(p):
    with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p,newline='')) as f:return list(csv.DictReader(f))
def key(r):return r['class_name'],int(r['seed']),r['condition'],r['image']
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csvwrite(p,rr):
    with open(p,'x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def auc(pos,neg):return sum((x>y)+.5*(x==y) for x in pos for y in neg)/(len(pos)*len(neg))


def run(repo,spec_path,out):
    spec=read(spec_path);assert not out.exists();pins=spec['input_sha256']
    for n,h in pins.items():assert sha(repo/n)==h,n
    assert sha(__file__)==spec['source_sha256']
    region=repo/'research/outputs/multiscale_region_v1';ext=repo/'research/outputs/local_response_diagnosis_v1/map_extract'
    receipt=read(ext/'receipt.json')
    for n in ('blobs.json.gz','matches.json.gz','images.json.gz','thresholds.json'):assert sha(ext/n)==receipt['output_sha256'][n]
    pred={}
    with gzip.open(region/'prediction/predictions.jsonl.gz','rt') as f:
        for line in f:
            r=json.loads(line);pred[key(r)]=r
    meta={key(r):r for r in csvread(region/'results/paired_images.csv.gz')}
    matches={key(r):r for r in read(ext/'matches.json.gz')};images={key(r):r for r in read(ext/'images.json.gz')}
    by=collections.defaultdict(list)
    for b in read(ext/'blobs.json.gz'):by[key(b)].append(b)
    targets=[key(r) for r in csvread(region/'diagnosis/revoked_alarm_decomposition.csv') if r['has_small']=='True' and int(r['previous_small_local_hits'])>0]
    assert len(targets)==15 and len({k[3] for k in targets})==12
    fields=spec['features'];base_fields=fields[:-1]
    for k,bb in by.items():
        assert len(bb)==images[k]['blob_count']
        for b in bb:
            assert list(b['features'])==base_fields
            x,y=b['peak_xy'];near=0
            for seed in (17,29,43):
                if seed==k[1]:continue
                near+=any(math.dist((x,y),z['peak_xy'])<=14 for z in by.get((k[0],seed,k[2],k[3]),[]))
            b['features']['other_seed_nearby_fraction']=near/2
    def peak(bb):return sorted(bb,key=lambda b:(-b['features']['peak_over_pixel_threshold'],b['blob_id']))[0]
    def small_blobs(k):
        mm=matches[k]['blob_matches'];ids={m['blob_id'] for m in mm if any(g['small'] for g in m['gt_intersections'])}
        return [b for b in by[k] if b['blob_id'] in ids]
    def vector(bb):
        return {f:statistics.median([b['features'][f] for b in bb if b['features'][f] is not None]) if any(b['features'][f] is not None for b in bb) else None for f in fields}
    def controls(k,policy):
        return sorted(z for z in pred if z[:3]==k[:3] and meta[z]['label']=='0' and pred[z]['decisions']['HF'] and by[z] and
          (policy=='all_normal_FP_with_local_support' or (not pred[z]['decisions']['REGION'] and pred[z]['p_values']['REGION']==3/51)))
    cases=[];comparisons=[];pairs=[];values=[];coverage=[];component_ids=set()
    for number,k in enumerate(targets,1):
        q=pred[k];matched=small_blobs(k);assert matched
        local_components={x['component_id'] for m in matches[k]['blob_matches'] for x in m['gt_intersections'] if x['small']}
        assert len(local_components)==int(meta[k]['small_local_hits'])
        for cid in local_components:component_ids.add(k+(cid,))
        top=peak(by[k]);actual=peak(matched)
        rec=dict(case=number,class_name=k[0],seed=k[1],condition=k[2],image=k[3],blob_count=len(by[k]),matched_small_blob_count=len(matched),lost_small_components=len(local_components),
                 peak_blob_id=top['blob_id'],peak_blob_overlaps_small=top['blob_id'] in {b['blob_id'] for b in matched},matched_blob_id=actual['blob_id'],matched_peak_xy=actual['peak_xy'],blind_peak_xy=top['peak_xy'],
                 REGION_score=q['scores']['REGION'],REGION_p=q['p_values']['REGION'],REGION_witness=q['witness'],raw_index=q['raw_index'],GT_row=matches[k]['GT_row'])
        cases.append(rec)
        for selector in ('blind_peak','oracle_matched_small'):
            v=vector([top] if selector=='blind_peak' else matched)
            values.append(dict(case=number,selector=selector,**{x:rec[x] for x in ('class_name','seed','condition','image')},**v))
            for policy in spec['control_policies']:
                cc=controls(k,policy);coverage.append(dict(case=number,selector=selector,policy=policy,normal_observations=len(cc),normal_unique_images=len({z[3] for z in cc})))
                for feature in fields:
                    neg=[vector([peak(by[z])] if selector=='blind_peak' else by[z])[feature] for z in cc]
                    neg=[x for x in neg if x is not None]
                    if v[feature] is None or not neg:continue
                    comparisons.append(dict(case=number,class_name=k[0],seed=k[1],condition=k[2],image=k[3],selector=selector,policy=policy,feature=feature,target_value=v[feature],normal_median=statistics.median(neg),normal_n=len(neg),directional_auc=auc([v[feature]],neg)))
        cc=controls(k,'all_normal_FP_with_local_support')
        if cc:
            z=min(cc,key=lambda z:(abs(math.log(peak(by[z])['features']['peak_over_pixel_threshold']/top['features']['peak_over_pixel_threshold'])),z[3]))
            nb=peak(by[z]);pairs.append(dict(case=number,target_key=k,normal_key=z,normal_blob=nb,normal_raw_index=pred[z]['raw_index'],normal_GT_row=matches[z]['GT_row'],normal_REGION_alarm=pred[z]['decisions']['REGION'],normal_REGION_p=pred[z]['p_values']['REGION'],
                absolute_log_peak_ratio_gap=abs(math.log(nb['features']['peak_over_pixel_threshold']/top['features']['peak_over_pixel_threshold']))))
    assert len(component_ids)==19
    aggregate=[]
    for selector in ('blind_peak','oracle_matched_small'):
        for policy in spec['control_policies']:
            for cls in ('all','capsules','cashew','fryum'):
                for feature in fields:
                    rr=[r for r in comparisons if r['selector']==selector and r['policy']==policy and r['feature']==feature and (cls=='all' or r['class_name']==cls)]
                    original=collections.defaultdict(list)
                    for r in rr:original[(r['class_name'],r['image'])].append(r['directional_auc'])
                    aa=[statistics.mean(v) for v in original.values()]
                    if aa:aggregate.append(dict(selector=selector,policy=policy,class_name=cls,feature=feature,target_observations=len(rr),target_originals=len(aa),original_equal_weight_directional_auc=statistics.mean(aa),original_min=min(aa),original_max=max(aa)))
    # Severity-matched blind-peak comparison is diagnostic, no feature-based matching.
    paired=[]
    for pair in pairs:
        case=cases[pair['case']-1];k=tuple(pair['target_key']);tb=peak(by[k]);nb=pair['normal_blob']
        for feature in fields:
            a,b=tb['features'][feature],nb['features'][feature]
            paired.append(dict(case=case['case'],class_name=k[0],image=k[3],normal_image=pair['normal_key'][3],feature=feature,target=a,normal=b,difference=None if a is None or b is None else a-b))
    out.mkdir(parents=True);write(out/'cases.json',cases);write(out/'visual_pairs.json',pairs)
    for name,rr in [('case_features.csv',values),('control_coverage.csv',coverage),('feature_contrasts.csv',comparisons),('feature_summary.csv',aggregate),('severity_matched_differences.csv',paired)]:csvwrite(out/name,rr)
    write(out/'receipt.json',dict(status='DESCRIPTIVE_CACHE_ANALYSIS_COMPLETE',spec_sha256=sha(spec_path),source_sha256=sha(__file__),target_observations=15,target_originals=12,lost_components=19,all_cases_same_p=3/51,
        blind_peak_hits_small=sum(c['peak_blob_overlaps_small'] for c in cases),blind_peak_misses_small=sum(not c['peak_blob_overlaps_small'] for c in cases),visual_pairs=len(pairs),GPU_calls=0,encoder_calls=0,classifier_fit=False,new_thresholds=False,
        extra_seed_feature_budget='uses three historical reference-bank runs; not free under one-bank inference',GT_eligibility_selection=True,independent_confirmation=False,
        artifacts={p.name:sha(p) for p in out.iterdir()}))
    print(json.dumps(dict(cases=cases,coverage=coverage[:4]),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('repo','spec','output'):p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();run(a.repo,a.spec,a.output)
