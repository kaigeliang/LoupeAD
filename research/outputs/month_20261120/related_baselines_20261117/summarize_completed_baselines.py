"""Aggregate available baseline result cells; labels already evaluated elsewhere."""
import csv
import json
import statistics
from pathlib import Path

root=Path(__file__).resolve().parent
rt=root/'course_runtime'
m=json.loads((root/'course_manifest.json').read_text())
groups={'course6':{'candle','capsules','cashew','chewinggum','fryum','pipe_fryum'},'visa12':set(m['classes'])}
expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
sources={
 'Template Difference / no alignment':('template_course_results.json','template_course_results.json'),
 'AnomalyDINO / course-adapted':('anomalydino_native_image_results.json','anomalydino_native_pixel_results.json'),
 'WinCLIP / Anomalib native crop':('winclip_native_course_results.json','winclip_native_course_results.json'),
 'SubspaceAD / native':('subspace_native_course_results.json','subspace_native_course_results.json'),
}
results=[];missing=[]
for method,(fi,fp) in sources.items():
 if not (rt/fi).exists() or not (rt/fp).exists():missing.append(method);continue
 im=json.loads((rt/fi).read_text());pix=json.loads((rt/fp).read_text())
 assert im['manifest_sha256']==pix['manifest_sha256']==expected
 ic={(r['class'],r['seed'],r['k']):r for r in im['cells']}
 pc={(r['class'],r['seed'],r['k']):r for r in pix['cells']}
 assert len(ic)==len(pc)==144 and ic.keys()==pc.keys()
 for group,names in groups.items():
  for k in m['shots']:
   for field in ('image_auroc','pixel_auroc','pixel_ap','aupro_030','recall','fpr'):
    per=[]
    for seed in m['seeds']:
     vals=[]
     for cls in sorted(names):
      a,b=ic[cls,seed,k],pc[cls,seed,k]
      if field=='recall':v=a['tp']/a['positives']
      elif field=='fpr':v=a['fp']/a['negatives']
      elif field=='image_auroc':v=a[field]
      else:v=b.get('metrics',b.get('pixels'))[field]
      vals.append(v)
     per.append(statistics.mean(vals))
    results.append({'method':method,'group':group,'k':k,'metric':field,'mean':statistics.mean(per),
      'std_sample':statistics.stdev(per),'seed0':per[0],'seed1':per[1],'seed2':per[2],
      'condition':'see method protocol; differing input geometries are not strictly matched'})
out=root/'baseline_metrics_latest.csv'
with out.open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
print(json.dumps({'written':str(out),'rows':len(results),'missing_results':missing},indent=2))
