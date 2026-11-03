"""Descriptive saved-table ranking sensitivity; not label-only causality.
Usage: --root REPO --out NEW_FILE. Uses all common448 configurations.
"""
import argparse,csv,gzip,hashlib,json,itertools
from pathlib import Path
from collections import defaultdict

def main(a):
 base=a.root/'research/outputs/course_p1p2';table=base/'tables/area_group_component_recall.csv';rows=list(csv.DictReader(table.open()));pred=base/'tables/per_image_predictions.csv.gz';normals=[r for r in csv.DictReader(gzip.open(pred,'rt')) if r['label']=='0'];configs=sorted({r['configuration'] for r in rows if 'common448' in r['configuration']});resolutions=['nearest_GT_448','original_GT_bilinear_map'];metrics={};counts={}
 for cfg,res in itertools.product(configs,resolutions):
  rr=[r for r in rows if r['configuration']==cfg and r['resolution']==res];classes=sorted({r['class_name'] for r in rr});assert len(classes)==6
  per=[]
  for cls in classes:
   ss=[r for r in rr if r['class_name']==cls];n=sum(int(r['regions']) for r in ss);hit=sum(int(r['detected_any']) for r in ss);cov=sum(int(r['regions'])*float(r['mean_region_coverage']) for r in ss)/n;per.append(dict(class_name=cls,regions=n,hits=hit,recall=hit/n,coverage=cov))
  metrics[cfg,res]=dict(recall=sum(v['recall'] for v in per)/6,coverage=sum(v['coverage'] for v in per)/6,per_class=per);counts[cfg,res]=sum(v['regions'] for v in per)
 # Reconstruct original macro metrics independently from component-level rows.
 original=base/'tables/original_component_sensitivity.csv.gz';groups=defaultdict(list)
 for r in csv.DictReader(gzip.open(original,'rt')):
  if r['configuration'] in configs:groups[r['configuration'],r['class_name']].append(r)
 for cfg in configs:
  for c in metrics[cfg,resolutions[1]]['per_class']:
   rr=groups[cfg,c['class_name']];assert len(rr)==c['regions'];assert sum(r['detected_any']=='True' for r in rr)==c['hits'];assert abs(sum(float(r['coverage']) for r in rr)/len(rr)-c['coverage'])<1e-12
 reversals={};rankings={}
 for metric in ('recall','coverage'):
  rev=[]
  for x,y in itertools.combinations(configs,2):
   d0=metrics[x,resolutions[0]][metric]-metrics[y,resolutions[0]][metric];d1=metrics[x,resolutions[1]][metric]-metrics[y,resolutions[1]][metric]
   if d0*d1<0:rev.append(dict(a=x,b=y,nearest_delta=d0,original_delta=d1))
  reversals[metric]=rev;rankings[metric]={res:[dict(configuration=c,value=metrics[c,res][metric]) for c in sorted(configs,key=lambda c:(-metrics[c,res][metric],c))] for res in resolutions}
 controls=[]
 for cfg in configs:
  nn=[r for r in normals if r['configuration']==cfg];assert len(nn)==360;controls.append(dict(configuration=cfg,n=360,image_fp=sum(int(r['prediction']) for r in nn),map_positive_images=sum(float(r['thresholded_pixel_fraction'])>0 for r in nn),mean_positive_fraction=sum(float(r['thresholded_pixel_fraction']) for r in nn)/360))
 out=dict(status='PASS_DESCRIPTIVE_ONLY',configs=len(configs),pairs_per_metric=len(configs)*(len(configs)-1)//2,aggregation='All size bins combined within class, then equal mean over six classes; raw coverage, not template operating closing.',rankings=rankings,reversals=reversals,normal_controls=controls,normal_control_scope='Original448 decisions only, unchanged by GT relabeling. Native-upsampled normal area/FPR not computed.',verification='Original side reaggregated from raw component table; nearest side saved aggregate only. No fresh maps or GT decoded.',limits=['Both component topology and map interpolation differ; not a label-only experiment','Same development images, three AD seeds not independent','Thresholded component recall/coverage, not PixelAP or AUPRO model ranking','No bootstrap or generalization claim'],sources={str(p.relative_to(a.root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [table,pred,original,a.root/'scripts/course/evaluate.py']},new_forwards=0)
 with a.out.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
 print(json.dumps({k:len(v) for k,v in reversals.items()}));print('configs',len(configs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
