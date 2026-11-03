"""Independently replay threshold decisions and paired counts from frozen score rows."""
import argparse,json
from pathlib import Path
from collections import Counter
from common import ROOT, OUT, save_json, sha256

p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=args.run.resolve()
plan=json.loads((ROOT/'research/outputs/crossscreen_error_audit_v1/plan.json').read_text())
selection=json.loads((OUT/'selection_manifest.json').read_text())
labels={x['image']:x['label']=='anomaly' for x in selection['samples'] if x['role']=='development_query'}
record=json.loads((run/'decisions.json').read_text());summary=json.loads((run/'summary.json').read_text())
if len(record)!=288 or len({(r['class'],r['seed'],r['image']) for r in record})!=288: raise ValueError('RECORD_COUNT_FAIL')
indexed={(r['class'],r['seed'],r['image']):r for r in record};all_candidates=[];checks=0
for spec in plan['screens']:
    data=json.loads((ROOT/spec['scores']).read_text());base_arm=spec['baseline_arm'];arm=spec['candidate_arm']; all_candidates.append(spec['id'])
    values={}
    for row in data:
        if row['k']==4 and row['arm'] in (base_arm,arm):
            k=(row['class_name'],row['seed'],row['role'],row['arm'],row['image'])
            if k in values:raise ValueError('DUPLICATE_SCORE')
            values[k]=row['score']
    counts=Counter()
    for key,r in indexed.items():
        cls,seed,image=key
        t={}
        for a in (base_arm,arm):
            xs=[v for (c,s,role,aa,i),v in values.items() if c==cls and s==seed and aa==a and role=='calibration']
            if len(xs)!=32:raise ValueError('CALIBRATION_COUNT')
            t[a]=max(xs)
        base=values[(cls,seed,'development_query',base_arm,image)]>t[base_arm]
        pred=values[(cls,seed,'development_query',arm,image)]>t[arm]
        if spec.get('combine_with_base_or'):pred=pred or base
        if base!=r['baseline'] or pred!=r['predictions'][spec['id']] or labels[image]!=(r['label']=='anomaly'):raise ValueError('DECISION_MISMATCH')
        y=labels[image]
        counts.update({'rescued_fn':int(y and not base and pred),'lost_tp':int(y and base and not pred),
                       'new_fp':int(not y and not base and pred),'removed_fp':int(not y and base and not pred),
                       'fn':int(y and not pred),'fp':int(not y and pred)})
        checks+=1
    for k,v in counts.items():
        if abs(v/3-summary['summary_per_48_by_arm'][spec['id']][k])>1e-12:raise ValueError('COUNT_MISMATCH')
union=Counter()
for key,r in indexed.items():
    pred=any(r['predictions'][a] for a in all_candidates)
    if pred!=r['predictions']['union_of_all_fixed_screens']: raise ValueError('UNION_MISMATCH')
    y=labels[key[2]];base=r['baseline']
    union.update({'rescued_fn':int(y and not base and pred),'lost_tp':int(y and base and not pred),
                  'new_fp':int(not y and not base and pred),'removed_fp':int(not y and base and not pred),
                  'fn':int(y and not pred),'fp':int(not y and pred)})
for k,v in union.items():
    if abs(v/3-summary['summary_per_48_by_arm']['union_of_all_fixed_screens'][k])>1e-12:raise ValueError('UNION_COUNT_MISMATCH')
persistent=[x for x in labels if labels[x] and all(not r['baseline'] for r in record if r['image']==x)]
if len(persistent)!=summary['persistent_baseline_miss_count']:raise ValueError('PERSISTENT_COUNT_MISMATCH')
result={'status':'PASS','score_decisions_verified':checks,'union_decisions_verified':len(record),'persistent_misses':len(persistent),
        'auditor_sha256':sha256(__file__),'scope':'Independently recomputes saved thresholds, binary decisions and paired counts from scores. Does not recompute bootstrap intervals, encodings or saved-score provenance.'}
save_json(run/'independent_audit.json',result);print(json.dumps(result,indent=2))
