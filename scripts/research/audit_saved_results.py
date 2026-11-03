import argparse, ast, csv, hashlib, json, math, struct, zipfile
from collections import defaultdict
from pathlib import Path

parser = argparse.ArgumentParser(description='CPU-only replay of archived class counts and an exploratory interval sensitivity check; no model or new bootstrap.')
parser.add_argument('--project-root', type=Path, required=True, help='Parent of the documented experiment worktrees')
parser.add_argument('--output', type=Path, required=True, help='New audit output directory; refuses overwrite')
args = parser.parse_args()
base = args.project_root
out = args.output
out.mkdir(parents=True, exist_ok=False)
checks = 0
tables = {}
sources = {}
for name in ['course_p3_readout_v1', 'course_p3_hotspot_v1', 'course_p3_crossmodel_v1', 'course_p3_af_v1', 'course_p3_rhpm_v1', 'course_p3_rdr_v1']:
    p = base / 'aiaa3201-few-shot-anomaly-detection/research/outputs' / name / 'per_class.csv'
    rows = list(csv.DictReader(p.open()))
    groups = defaultdict(list)
    for r in rows:
        tp, tn, fp, fn = [float(r[k]) for k in ['TP','TN','FP','FN']]
        for key, val in [('recall', tp/(tp+fn)), ('fpr',fp/(fp+tn))]:
            assert abs(float(r[key])-val) < 1e-10, (name, r, key)
            checks += 1
        groups[(r.get('configuration','pooled_seeds'),r.get('condition','clean'),r['arm'])].append(r)
    tables[name] = {':'.join(k):{'cells':len(v), **{m:sum(float(r[m]) for r in v)/len(v) for m in ['recall','fpr','image_auroc']}, **{m:sum(int(r[m]) for r in v) for m in ['FP','FN']}} for k,v in groups.items()}
    sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()

p = base/'selective-reinspection/research/outputs/selective_reinspection_v1/run/results'
manifest = json.loads((p/'files.json').read_text())
for name, sha in manifest.items():
    assert hashlib.sha256((p/name).read_bytes()).hexdigest() == sha
    checks += 1
sources[str(p/'bootstrap.npz')] = manifest['bootstrap.npz']
with zipfile.ZipFile(p/'bootstrap.npz') as z:
    raw=z.read('values.npy')
assert raw[:6]==b'\x93NUMPY'
major=raw[6]
width=2 if major==1 else 4
length=int.from_bytes(raw[8:8+width],'little')
header=ast.literal_eval(raw[8+width:8+width+length].decode().strip())
assert header['descr']=='<f8' and not header['fortran_order']
assert header['shape']==(5000,11,4)
arr=struct.unpack('<'+'d'*(5000*11*4), raw[8+width+length:])
summary=json.loads((p/'summary.json').read_text())
policies=summary['policies']
assert len(policies)==11 and policies[:5]==['none','full','discrepancy_25','margin_25','random_25']
sources[str(p/'summary.json')]=manifest['summary.json']
def quantile(vals,q):
    a=sorted(vals); x=(len(a)-1)*q; lo=math.floor(x); hi=math.ceil(x)
    return a[lo]+(a[hi]-a[lo])*(x-lo)
sensitivity=[]
for left,right in [('discrepancy_25','none'),('discrepancy_25','random_25'),('discrepancy_25','margin_25'),('margin_25','none'),('margin_25','random_25')]:
    i,j=policies.index(left),policies.index(right)
    vals=[100*(arr[b*44+i*4]-arr[b*44+j*4]) for b in range(5000)]
    sensitivity.append({'comparison':left+' - '+right,'metric':'clean macro recall pp','point':100*(summary['metrics']['clean'][left]['recall']-summary['metrics']['clean'][right]['recall']), 'exploratory_unadjusted_95CI':[quantile(vals,.025),quantile(vals,.975)]})
result={'type':'READ_ONLY_RETROSPECTIVE_AUDIT','new_model_forward':0,'new_bootstrap_draws':0,'checks':checks,'sources_sha256':sources,'table_count':len(tables),'rows':sum(sum(g['cells'] for g in t.values()) for t in tables.values()),'aggregates':tables,'reinspection_sensitivity':sensitivity,'limitations':['Counts/aggregates replay from saved class tables, not raw-score or mask reconstruction.', 'Exploratory 95% intervals reuse existing 5000 fixed bootstrap draws; no new prespecified success claim, multiplicity or selection adjustment, calibration/route/ref/class uncertainty coverage.','Original formal STOP and protocols remain unchanged.']}
(out/'numerical_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:result[k] for k in ['checks','table_count','rows','reinspection_sensitivity']},ensure_ascii=False,indent=2))
