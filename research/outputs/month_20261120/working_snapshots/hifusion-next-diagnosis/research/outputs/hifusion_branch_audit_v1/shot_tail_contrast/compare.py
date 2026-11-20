"""Compare the single foreground-contrast candidate with both frozen baselines."""
import csv
import json
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
runtime=here.parents[3].parents[1]/'outputs/related_baselines_20261117/course_runtime'
def read(p):
    return json.loads(p.read_text())
sub=read(runtime/'subspace_tai_results.json')
pixels=read(here/'relative_pixel_results.json')
base=read(runtime/'hifusion_matched_pixel_results.json')
assert base['manifest_sha256']==pixels['manifest_sha256']==sub['manifest_sha256']
images=list(csv.DictReader((here/'cells.csv').open()))
metrics=['auroc','recall','fpr','pixel_auroc','pixel_ap','aupro_030']
out=[]
for k in (1,2,4,8):
    for metric in metrics:
        if metric in metrics[:3]:
            def avg(arm):
                rows=[x for x in images if int(x['k'])==k and x['arm']==arm]
                assert len(rows)==36
                return mean(float(x[metric]) for x in rows)
            h,c=avg('original'),avg('foreground_contrast')
        else:
            h,c=[r['summary']['visa12'][str(k)][metric]['mean'] for r in (base,pixels)]
        s=sub['summary']['visa12'][str(k)]['image_auroc' if metric=='auroc' else metric]['mean']
        out.append([k,metric,100*h,100*c,100*s,100*(c-s)])
with (here/'comparison.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['k','metric','HiFusion_pct','foreground_contrast_pct','SubspaceAD_pct','candidate_minus_subspace_pp']);w.writerows(out)
print('pixel discretization flags',sum(r['bin_review_required'] for r in pixels['cells']))
for row in out:
    print(row[0],row[1],*[round(n,2) for n in row[2:]])
