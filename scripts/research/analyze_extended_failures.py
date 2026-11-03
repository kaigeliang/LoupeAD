"""Read frozen new-six-class details, replay decisions and empirical normal ranks.

Usage: python analyze_extended_failures.py CACHE COMPACT_ROOT OUTPUT.json
No model calls, threshold fitting, or independent-holdout claim.
"""
import hashlib,json,sys
from pathlib import Path
cache,compact,out=map(Path,sys.argv[1:])
classes=['macaroni1','macaroni2','pcb1','pcb2','pcb3','pcb4']
configs=['template_common448','ae_common448','ac_common448']+[f'ad_common448_k4_s{s}' for s in [17,29,43]]
rows=[];groups=[];sources=[];cohorts={}
for cls in classes:
    by={};components={}
    for config in configs:
        path=Path('metrics')/config/(cls+'.json');file=cache/path
        sha=hashlib.sha256(file.read_bytes()).hexdigest();c=json.loads((compact/path).read_text())
        assert sha==c['detail_sha256'];detail=json.loads(file.read_text())
        assert detail['metrics']==c['metrics'];pred=detail['predictions']
        assert len(pred)==len({r['image'] for r in pred})
        by[config]={r['image']:r for r in pred};components[config]={}
        for x in detail['components']:components[config].setdefault(x['image'],[]).append(x)
        fp=fn=0
        for r in pred:
            assert int(r['score']>r['threshold'])==r['prediction']
            fp+=r['prediction']==1 and r['label']==0
            fn+=r['prediction']==0 and r['label']==1
        assert fp==detail['metrics']['false_positive_images'] and fn==detail['metrics']['false_negative_images']
        sources.append(dict(path=str(path),sha256=sha))
    assert all(set(by[c])==set(by[configs[0]]) for c in configs)
    normal={c:sorted(r['score'] for r in by[c].values() if not r['label']) for c in configs}
    cr=[]
    for image in sorted(by[configs[0]]):
        label=by[configs[0]][image]['label'];observations=[]
        assert all(by[c][image]['label']==label for c in configs)
        for config in configs:
            r=by[config][image];cc=components[config].get(image,[])
            # Empirical operating cost, not a learned threshold or probability.
            comparators=[x for name,x in by[config].items() if not x['label'] and name!=image]
            count=sum(x['score']>=r['score'] for x in comparators)
            import bisect
            rank=len(normal[config])-bisect.bisect_left(normal[config],r['score'])-(not label)
            assert count==rank
            observations.append(dict(config=config,score=r['score'],threshold=r['threshold'],alert=bool(r['prediction']),
                normal_at_or_above=count,normal_comparators=len(comparators),normal_cost=count/len(comparators),
                gt_components=len(cc),gt_any_hit=any(x['detected_any'] for x in cc) if label else None,
                gt_all_hit=all(x['detected_any'] for x in cc) if cc else None,
                empty_threshold_map=r['thresholded_pixel_fraction']==0))
        ad=observations[-3:]
        row=dict(category=cls,image=image,label=label,observations=observations,
            all_six_miss=bool(label and not any(x['alert'] for x in observations)),
            ad_persistent_miss=bool(label and not any(x['alert'] for x in ad)),
            ad_seed_disagreement=len({x['alert'] for x in ad})>1,
            oracle_best_normal_cost=min(x['normal_cost'] for x in observations))
        cr.append(row);rows.append(row)
    aa=[r for r in cr if r['label']];nn=[r for r in cr if not r['label']]
    groups.append(dict(category=cls,anomaly_n=len(aa),normal_n=len(nn),
        all_six_miss=sum(r['all_six_miss'] for r in aa),ad_persistent_miss=sum(r['ad_persistent_miss'] for r in aa),
        ad_seed_disagreement_anomaly=sum(r['ad_seed_disagreement'] for r in aa),
        ad_seed_disagreement_normal=sum(r['ad_seed_disagreement'] for r in nn),
        common_miss_cost_above_10pct=sum(r['all_six_miss'] and r['oracle_best_normal_cost']>.1 for r in aa)))
hard=sorted([r for r in rows if r['all_six_miss']],key=lambda r:(-r['oracle_best_normal_cost'],r['image']))
result=dict(status='FROZEN_DETAILS_REPLAY_VERIFIED',sources=sources,groups=groups,rows=rows,
    common_miss_priority=[dict(image=r['image'],oracle_best_normal_cost=r['oracle_best_normal_cost']) for r in hard],
    decision_checks=sum(len(r['observations']) for r in rows),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    boundaries=['All development; no new independent holdout.','Image alerts and component any-hit are distinct.',
        'Normal costs are test-cohort diagnostics; minimum across models is an oracle, never deployable selection.',
        'Component fields replay saved448 evaluation only; no fresh map/GT reconstruction.',
        'Zero forward/training/threshold fitting; original results unchanged.'])
with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(dict(groups=groups,common_misses=len(hard),priority=result['common_miss_priority'][:12],decision_checks=result['decision_checks']),indent=2))
