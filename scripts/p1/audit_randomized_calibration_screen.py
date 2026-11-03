"""Independent exact-rational audit of randomized-rank screen output."""
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
base = ROOT / 'research/outputs/randomized_calibration_screen_v1'
score_path = ROOT / 'research/outputs/source_consensus_screen_v1/attempt01/scores.json'
selection_path = ROOT / 'research/outputs/p1_cpu_prep/selection_manifest.json'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data=json.loads((base/'result.json').read_text())
    records=json.loads(score_path.read_text())
    selection=json.loads(selection_path.read_text())
    labels={r['image']:r['label'] for r in selection['samples']}
    cal=defaultdict(list); queries={}
    for r in records:
        if r['arm']!='global_1nn' or r['k']!=4: continue
        key=(r['class_name'],r['seed'])
        if r['role']=='calibration': cal[key].append(r['score'])
        elif r['role']=='development_query': queries[(r['class_name'],r['image'],r['seed'])]=r['score']
    assert len(cal)==12 and all(len(v)==32 for v in cal.values()) and len(queries)==288
    pred={(r['class'],r['image'],r['seed']):r for r in data['probabilities']}
    assert len(pred)==288 and pred.keys()==queries.keys()
    max_error=0.0; metrics=defaultdict(lambda:defaultdict(Fraction))
    for key,score in queries.items():
        cls,image,seed=key
        ordered=sorted(cal[(cls,seed)])
        upper,lower=ordered[-1],ordered[-2]
        baseline=Fraction(int(score>upper)); aggressive=Fraction(int(score>lower))
        mix=Fraction(7,20)*baseline+Fraction(13,20)*aggressive
        row=pred[key]; assert row['label']==labels[image] and row['score']==score
        for arm,value in [('rank32',baseline),('rank31',aggressive),('mixture',mix)]:
            max_error=max(max_error,abs(row['probabilities'][arm]-float(value)))
            error=value if labels[image]=='normal' else 1-value
            metrics[(cls,seed)][(labels[image],arm)]+=error
    for row in data['metrics']:
        values=metrics[(row['class'],row['seed'])]
        max_error=max(max_error,abs(row['expected_fp']-float(values[('normal',row['arm'])])),
                      abs(row['expected_fn']-float(values[('anomaly',row['arm'])])))
    fn=sum((metrics[(c,s)][('anomaly','rank32')]-metrics[(c,s)][('anomaly','mixture')]) for c,s in metrics)/3
    fp=sum((metrics[(c,s)][('normal','mixture')]-metrics[(c,s)][('normal','rank32')]) for c,s in metrics)/3
    assert abs(float(fn)-data['expected_fn_reduction_per_48'])<1e-12
    assert abs(float(fp)-data['expected_fp_increase_per_48'])<1e-12 and max_error<1e-12
    receipt={'status':'PASS','query_seed_rows':len(queries),'calibration_groups':len(cal),'metric_rows':len(data['metrics']),
             'max_absolute_error':max_error,'expected_fn_reduction_exact':str(fn),'expected_fp_increase_exact':str(fp),
             'scope':'Independent exact rational arithmetic over the same saved development scores; does not establish exchangeability, conditional validity, or independent data.',
             'result_sha256':sha(base/'result.json'),'auditor_sha256':sha(Path(__file__))}
    (base/'independent_audit.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__': main()
