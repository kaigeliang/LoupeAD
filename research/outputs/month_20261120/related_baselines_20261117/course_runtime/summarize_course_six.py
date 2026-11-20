"""Compute mandated six-class summaries from sealed per-cell result files."""
import json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
six={'candle','capsules','cashew','chewinggum','fryum','pipe_fryum'}
for name in sys.argv[1:]:
 p=root/name;doc=json.loads(p.read_text());assert doc['manifest_sha256']=='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c';cells=doc['cells'];image='image_results' in name;hf=name.startswith('hifusion');arms=sorted({a for x in cells for a in x['arms']}) if image and hf else sorted({x['arm'] for x in cells}) if hf else ['AnomalyDINO'];fields=('image_auroc','image_ap','recall','fpr') if image else ('pixel_auroc','pixel_ap','aupro_030');summary={}
 for k in (1,2,4,8):
  summary[str(k)]={}
  for arm in arms:
   summary[str(k)][arm]={}
   for field in fields:
    vals=[]
    for seed in (0,1,2):
     xs=[x for x in cells if x['class'] in six and x['k']==k and x['seed']==seed and (not hf or image or x['arm']==arm)];assert len(xs)==6
     if image and hf:xs=[x['arms'][arm] for x in xs]
     if not image:xs=[x['metrics'] for x in xs]
     vals.append(float(np.mean([x['tp']/x['positives'] if field=='recall' else x['fp']/x['negatives'] if field=='fpr' else x[field] for x in xs])))
    summary[str(k)][arm][field]={'mean':float(np.mean(vals)),'std_sample':float(np.std(vals,ddof=1)),'seeds':vals}
 dest=root/(p.stem+'_course6.json');assert not dest.exists();dest.write_text(json.dumps({'source':p.name,'classes':sorted(six),'summary':summary},indent=2)+'\n');print('COURSE_SIX_COMPLETE',dest,flush=True)
