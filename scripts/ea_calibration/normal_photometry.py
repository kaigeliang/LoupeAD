"""Read only original normal calibration RGB; no masks, test images or encoder."""
import argparse,hashlib,json,csv
from pathlib import Path
import numpy as np
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
params=json.loads((a.repo/'research/outputs/course_p3_crossmodel_v1/parameters/primary.json').read_text())
budget=json.loads((a.repo/'research/outputs/p3_direction_d041/normal_budget_plan.json').read_text())
expected={r['path']:r['sha256'] for r in json.loads((a.base/'data/visa_course/materialization.json').read_text())['files']}
ids=sorted({i for cc in params.values() for c,v in cc.items() for i in v['normal_fit']+v['normal_threshold']+budget['classes'][c]['additional_threshold_ids']})
rows=[]
for i in ids:
 f=a.base/'data/visa_course/raw'/i;h=hashlib.sha256(f.read_bytes()).hexdigest();assert h==expected[i]
 x=np.asarray(Image.open(f).convert('RGB'),dtype=np.float64)/255;lum=x@np.array([.2126,.7152,.0722]);q=np.quantile(lum,[.1,.5,.9]);rows.append(dict(image=i,sha256=h,luminance_mean=float(lum.mean()),luminance_p10=q[0],luminance_median=q[1],luminance_p90=q[2],luminance_std=float(lum.std()),bright_clipped_fraction=float((x*1.3>=1).any(axis=2).mean())))
with a.out.open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows),'normal images; no encoder; hashes match')
