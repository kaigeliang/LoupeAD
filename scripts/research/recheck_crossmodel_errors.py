"""Read-only replay of common448 original decisions, not a new fusion experiment."""
import argparse,csv,gzip,hashlib,json
from collections import Counter
from pathlib import Path

def main(a):
 source=a.root/'research/outputs/course_p1p2/tables/per_image_predictions.csv.gz'
 rows=list(csv.DictReader(gzip.open(source,'rt')));configs=['ac_common448']+[f'ad_common448_k4_s{s}' for s in (17,29,43)];idx={c:{} for c in configs}
 for r in rows:
  if r['configuration'] not in idx:continue
  assert r['image'] not in idx[r['configuration']];assert int(r['prediction'])==int(float(r['score'])>float(r['threshold']));idx[r['configuration']][r['image']]=r
 ac=idx[configs[0]];assert len(ac)==960;out=[];summary=[]
 for seed,c in zip((17,29,43),configs[1:]):
  ad=idx[c];assert set(ac)==set(ad)
  for im in sorted(ac):
   x,y=ac[im],ad[im];assert (x['label'],x['class_name'])==(y['label'],y['class_name']);out.append(dict(seed=seed,image=im,class_name=x['class_name'],label=int(x['label']),ac=int(x['prediction']),ad=int(y['prediction'])))
  for cls in ['ALL']+sorted({r['class_name'] for r in ac.values()}):
   sub=[r for r in out if r['seed']==seed and (cls=='ALL' or r['class_name']==cls)];n=Counter((r['label'],r['ac'],r['ad']) for r in sub)
   d=dict(seed=seed,class_name=cls,abnormal=sum(r['label'] for r in sub),normal=sum(1-r['label'] for r in sub),both_detect=n[1,1,1],only_ac_detect=n[1,1,0],only_ad_detect=n[1,0,1],both_miss=n[1,0,0],both_fp=n[0,1,1],only_ac_fp=n[0,1,0],only_ad_fp=n[0,0,1],both_tn=n[0,0,0]);d.update(ad_fn=d['only_ac_detect']+d['both_miss'],ad_fp=d['only_ad_fp']+d['both_fp'],or_fn=d['both_miss'],or_fp=d['only_ac_fp']+d['only_ad_fp']+d['both_fp'])
   # Independent set-intersection reconstruction, separate from Counter aggregation.
   aset={r['image'] for r in sub if r['ac']};dset={r['image'] for r in sub if r['ad']};positive={r['image'] for r in sub if r['label']};negative={r['image'] for r in sub if not r['label']}
   assert d['both_miss']==len(positive-(aset|dset));assert d['or_fp']==len(negative&(aset|dset));assert d['only_ac_detect']==len((aset-dset)&positive);assert d['only_ac_fp']==len((aset-dset)&negative);summary.append(d)
 a.out.mkdir(parents=True,exist_ok=False)
 for name,rr in [('pairs.csv',out),('cross_table.csv',summary)]:
  with (a.out/name).open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
 files=[source,a.root/'docs/COURSE_REPRODUCTION.md',a.root/'research/outputs/course_p3_crossmodel_v1/RUN_CONCLUSION.md',a.root/'research/outputs/course_p3_crossmodel_v1/completion_receipt.json',a.root/'research/outputs/p3_crossmodel_design_20261022/crossmodel_overlap.json']
 result=dict(status='PASS_DESCRIPTIVE_REPLAY',sources={str(f.relative_to(a.root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=len(out),unique_images=len(ac),groups=len(summary),totals=[s for s in summary if s['class_name']=='ALL'],verification='Decision parity and independent set/Counter reconstruction; same agent, no fresh inference or pixel-map replay.',comparability=['Same 960 public VisA test images, six classes, common448 RGB; model-specific normalization','Original frozen model-specific normal-only thresholds; no threshold or score refit','AC zero target references but external MVTec prompt supervision and target-normal threshold data; AD K4 references and three selections','Repeated AC and test images across seeds are not independent samples','Original baseline heads differ from D040 calibrated P heads; never mix their numerical results'],decision='Complementarity already studied in D039/D040. Do not restart generic AC-AD fusion or claim a novel direction.',new_forwards=0,training=0)
 (a.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result['totals']))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
