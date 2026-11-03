import csv,gzip,json,collections,hashlib
from pathlib import Path
root=Path('research/outputs');join=root/'defect_type_diagnosis_v1/image_join.json';src=root/'course_p1p2/tables/per_image_predictions.csv.gz'
j=json.loads(join.read_text());q=[x for x in j if x['label']==1 and len(x['misses'])==6];configs=q[0]['misses'];rows=list(csv.DictReader(gzip.open(src,'rt')));idx={(r['configuration'],r['image']):r for r in rows};normal=collections.defaultdict(list)
for r in rows:
 if r['configuration'] in configs and r['label']=='0':normal[r['configuration'],r['class_name']].append(float(r['score']))
out=[]
for x in q:
 costs={}
 for a in configs:
  score=float(idx[a,x['image']]['score']);ns=normal[a,x['class_name']];count=sum(s>=score for s in ns)
  assert count==len(ns)-__import__('bisect').bisect_left(sorted(ns),score)
  costs[a]={'normal_count':len(ns),'normal_scores_at_least_defect':count,'fraction':count/len(ns)}
 out.append(dict(image=x['image'],types=x['types'],oracle_min_normal_alarm_fraction=min(v['fraction'] for v in costs.values()),costs=costs))
out.sort(key=lambda x:(-x['oracle_min_normal_alarm_fraction'],x['image']))
d={'status':'POSTHOC_FAILURE_PRIORITY_DIAGNOSTIC','input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [join,src]},'definition':'For strict score>threshold, detecting a defect requires threshold below its score; all normal scores >= defect score must also alarm. Report empirical same-class normal fractions. Minimum across6 configurations is an outcome-aware oracle bound, never a deployment selector.','scope':'28 baseline-common image misses, six fixed configurations, historical exposed development; exact normal score ranking only, no new model/threshold fitting or localization claim','rows':out,'summary':{'common_misses':len(out),'oracle_cost_above_10percent':sum(x['oracle_min_normal_alarm_fraction']>.1 for x in out),'oracle_cost_at_least_10percent':sum(x['oracle_min_normal_alarm_fraction']>=.1 for x in out)},'limitations':['Empirical normal fractions are not calibrated population FPR estimates.','Only six historical configurations, not all current methods.','Image score overlap does not prove feature representation lacks evidence.','Types are metadata, not causal mechanisms.','A separate higher-priority failure direction is not yet selected; do not restart withdrawn semantic annotation or old stopped experiments.']}
(root/'crossworktree_direction_audit_v1/common_miss_rank_priority.json').write_text(json.dumps(d,indent=2)+'\n');print(d['summary'])
