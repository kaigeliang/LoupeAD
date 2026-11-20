"""Aggregate paired class and seed cells and compare to the two reported baselines."""
from pathlib import Path
from statistics import mean
import csv
import json
here=Path(__file__).resolve().parent
runtime=here.parents[3].parents[1]/'outputs/related_baselines_20261117/course_runtime'
def read(f):
    return json.loads((runtime/f).read_text())
base_image=read('hifusion_matched_image_results.json')
base_pixel=read('hifusion_matched_pixel_results.json')
sub=read('subspace_tai_results.json')
assert base_image['manifest_sha256']==base_pixel['manifest_sha256']==sub['manifest_sha256']
rows=list(csv.DictReader((here/'cells.csv').open()))
assert len({(r['category'],r['seed']) for r in rows})==len(rows)==36
out=[]
for key in ['image_auroc','recall','fpr','pixel_auroc','pixel_ap','aupro_030']:
    a=(base_pixel if key.startswith(('pixel','aupro')) else base_image)['summary']['visa12']['1'][key]['mean']
    b=mean(float(r[key]) for r in rows)
    s=sub['summary']['visa12']['1'][key]['mean']
    out.append([key,100*a,100*b,100*s,100*(b-a),100*(b-s)])
with (here/'summary.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['metric','HiFusion_pct','two_patch_pct','SubspaceAD_pct','delta_vs_HiFusion_pp','delta_vs_SubspaceAD_pp']);w.writerows(out)
for k,*values in out:
    print(k,*[round(x,3) for x in values])
print('largest histogram difference',max(float(r['bin_delta']) for r in rows))
