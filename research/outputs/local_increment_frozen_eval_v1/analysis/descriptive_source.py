import csv,gzip,json,sys,hashlib
from pathlib import Path

root=Path(sys.argv[1]); ev=root/'attempt01/evaluation'
rows=list(csv.DictReader(gzip.open(ev/'per_image.csv.gz','rt')))
for r in rows:
    for k in ('alarm','support_GT','GT_assessable','peak_valid','any_incomplete_support'):
        r[k]=r[k]=='True'
    r['label']=int(r['label'])
keys={(r['id'],r['condition'],r['arm']):r for r in rows}
ids=sorted({r['id'] for r in rows}); conds=sorted({r['condition'] for r in rows if r['condition']!='clean'})
controls=('official','ordinary_max','raw_two_layer','raw_max','synthetic_max','shuffled_max')
common=[]
for control in controls:
    for label in (0,1):
        subset=[i for i in ids if keys[i,'clean',control]['label']==label and
                keys[i,'clean',control]['alarm']==bool(label) and
                keys[i,'clean','protected_max']['alarm']==bool(label)]
        a=[keys[i,c,'protected_max'] for i in subset for c in conds]
        b=[keys[i,c,control] for i in subset for c in conds]
        common.append(dict(control=control,label=label,sources=len(subset),
            candidate_errors=sum(r['alarm']!=bool(label) for r in a),
            control_errors=sum(r['alarm']!=bool(label) for r in b),
            error_unit='six paired digital conditions per common clean-correct source'))
changes=json.loads((ev/'changes.json').read_text())
non_gt=[]
for c in changes:
    r=c['row']; q=c['control_row']
    if c['candidate']=='protected_max' and c['control'] in controls[:3] and r['label'] and r['alarm'] and not q['alarm'] and not r['support_GT']:
        non_gt.append(dict(id=r['id'],condition=r['condition'],control=c['control'],
                           GT_assessable=r['GT_assessable'],incomplete_support=r['any_incomplete_support'],
                           classification='unassessable' if not r['GT_assessable'] else 'nonGT_not_automatically_background'))
normal_changes=[]
for c in changes:
    r=c['row']
    if c['candidate']=='protected_max' and c['control'] in controls[:3] and r['label']==0:
        normal_changes.append(dict(id=r['id'],condition=r['condition'],control=c['control'],
            type='new_FP' if r['alarm'] else 'removed_FP',incomplete_support=r['any_incomplete_support']))
out=dict(status='DESCRIPTIVE_POST_SEAL_NO_SELECTION',common_clean_correct=common,
         primary_nonGT_rescues=non_gt,primary_normal_changes=normal_changes,
         inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ev/'per_image.csv.gz',ev/'changes.json')},
         script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(root/'descriptive_analysis.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(common_clean_correct=common,nonGT_rescues=non_gt,normal_changes=len(normal_changes)),indent=2))
