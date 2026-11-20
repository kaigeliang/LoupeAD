"""Paired per-class/seed DictAS versus frozen HiFusion original full-bank arm."""
import json,csv,statistics,argparse
from pathlib import Path
import numpy as np
home=Path.home();root=home/'projects/related_baselines_setup_20261117';base=root/'strong_baselines_20261118';ref=root/'query_reference_factorial_20261118';a=argparse.ArgumentParser();a.add_argument('--k',type=int,choices=[1,2,4,8],required=True);k=a.parse_args().k
x=json.loads((base/f'dictas_k{k}_metrics/results.json').read_text());y=json.loads((ref/f'k{k}_metrics/results.json').read_text());assert x['manifest_sha256']==y['manifest_sha256'];records=[]
for r in x['cells']:
 q=next(z for z in y['records'] if z['class']==r['class'] and z['seed']==r['seed'] and z['arm']=='original_hi_full');row={'class':r['class'],'seed':r['seed'],'k':k}
 for metric in ['pixel_ap','pixel_auroc','aupro_030']:
  row['dictas_'+metric]=r[metric];row['hifusion_'+metric]=q[metric];row['dictas_minus_hifusion_'+metric]=r[metric]-q[metric]
 row['dictas_image_auroc_author_test_normalized']=r['image_auroc_author_transductive'];row['hifusion_image_auroc']=q['image_auroc'];records.append(row)
assert len(records)==36;out=base/f'dictas_k{k}_metrics';p=out/'paired_hifusion.csv';assert not p.exists()
with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
classes=sorted(set(r['class'] for r in records));effects={};rng=np.random.default_rng(20261118);index=rng.integers(0,12,(10000,12))
for metric in ['pixel_ap','pixel_auroc','aupro_030']:
 arr=np.array([statistics.mean(r['dictas_minus_hifusion_'+metric] for r in records if r['class']==c) for c in classes]);boot=arr[index].mean(axis=1);effects[metric]={'mean':float(arr.mean()),'class_bootstrap_percentile_95':[float(z) for z in np.quantile(boot,[.025,.975])],'classes_positive':int((arr>0).sum())}
result={'status':'PAIRED_SELF_CHECK_REQUIRED','k':k,'manifest_sha256':x['manifest_sha256'],'effects_dictas_minus_hifusion':effects,'interval':'10000 paired class resamples after averaging seed0/1/2; conditional on evaluated images and reference selections','limitations':'different model/training/geometry; Hist ranges DictAS [0,1.0001] HiFusion [0,2.0001]; image DictAS test-normalized is transductive','source_cells':len(records)};(out/'paired_hifusion_summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
