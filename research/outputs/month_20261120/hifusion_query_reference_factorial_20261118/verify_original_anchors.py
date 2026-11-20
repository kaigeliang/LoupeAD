"""Post-evaluation compare original Hi arm to existing independent score metrics."""
import argparse,json,os
from pathlib import Path
home=Path.home();base=home/'projects/related_baselines_setup_20261117/query_reference_factorial_20261118';old=home/'projects/related_baselines_setup_20261117/course_runtime/hifusion_matched_budget';ap=argparse.ArgumentParser();ap.add_argument('--k',type=int,choices=[1,2,4,8],required=True);k=ap.parse_args().k
new=json.loads((base/f'k{k}_metrics/results.json').read_text());im=json.loads((old/'image_results.json').read_text());pix=json.loads((old/'pixel_results.json').read_text());r=new['records'];report=[]
for n in (x for x in r if x['arm']=='original_hi_full'):
 a=next(x for x in im['cells'] if x['class']==n['class'] and x['seed']==n['seed'] and x['k']==k)
 b=next(x for x in pix['cells'] if x['class']==n['class'] and x['seed']==n['seed'] and x['k']==k)
 ds={x:abs(n[x]-a[x]) for x in ('image_auroc','threshold')};ds.update({x:abs(n[x]-b['metrics'][x]) for x in ('pixel_auroc','pixel_ap','aupro_030')})
 assert max(ds['image_auroc'],ds['threshold'])<2e-6,(n['class'],n['seed'],ds)
 report.append({'class':n['class'],'seed':n['seed'],'abs_differences':ds})
assert len(report)==36
res={'status':'PASS_IMAGE','scope':'36 class/seed cells; original Hi no-extra-fit re-render; pixel histogram range is fixed [0,2] versus original per-cell range, so pixel differences are diagnostic, not exact parity','max_abs':{k:max(r['abs_differences'][k] for r in report) for k in report[0]['abs_differences']},'records':report}
out=base/f'k{k}_metrics/original_hi_anchor_audit.json';assert not out.exists();out.write_text(json.dumps(res,indent=2)+'\n');print(json.dumps({k:v for k,v in res.items() if k!='records'}))
