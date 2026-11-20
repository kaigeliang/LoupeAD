"""Report the two feature-swap arms alongside matched course results."""
import csv
import json
from pathlib import Path
from statistics import mean

here=Path(__file__).resolve().parent
runtime=here.parents[3].parents[1]/'outputs/related_baselines_20261117/course_runtime'
def read(f):
    return json.loads((runtime/f).read_text())
orig=read('subspace_tai_results.json')
hf_im=read('hifusion_matched_image_results.json')
hf_px=read('hifusion_matched_pixel_results.json')
assert orig['manifest_sha256']==hf_im['manifest_sha256']==hf_px['manifest_sha256']
arms=[list(csv.DictReader((here/f'cells_{i}.csv').open())) for i in (0,1)]
for a in arms:
    assert len(a)==len({(r['category'],r['seed']) for r in a})==36
    print('max bin discrepancy',max(float(r['bin_delta']) for r in a))
with (here/'comparison.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['metric','SubspaceAD_G_pct','SubspaceAD_S_pct','SubspaceAD_S_HF8views_pct','HiFusion_S_4crop_pct'])
    for key in ['image_auroc','recall','fpr','pixel_auroc','pixel_ap','aupro_030']:
        hf=hf_px if key in ['pixel_auroc','pixel_ap','aupro_030'] else hf_im
        row=[orig['summary']['visa12']['1'][key]['mean'],*[mean(float(r[key]) for r in a) for a in arms],hf['summary']['visa12']['1'][key]['mean']]
        w.writerow([key,*[100*v for v in row]])
        print(key,*[round(100*v,3) for v in row])
