import json,hashlib,time
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import gaussian_filter
root=Path('/data/disk1/home/kgliang033/runs/reference_full_cohort_v1_20261030/reconstructed')
bp=root/'case_bundle.json'; bh=hashlib.sha256(bp.read_bytes()).hexdigest()
assert bh=='a0b93bea49353de31a0cfb9dab6d67eeaedb8086ccc12453953025b2f3894d5b'
b=json.loads(bp.read_text());assert len(b['cases'])==710
rows=[];start=time.monotonic()
for c in b['cases']:
 assert time.monotonic()-start<600
 p=root/c['npz'];assert hashlib.sha256(p.read_bytes()).hexdigest()==c['npz_sha256']
 with np.load(p) as z:
  d=np.where(z['keep'].reshape(-1).astype(bool),z['distances_by_ref'][:4].min(0).reshape(-1),0).astype(float)
  support=z['gt_frac32'].reshape(-1)>0;gt=z['gt448'].astype(bool)
 top=np.argsort(-d,kind='stable')[:10];score=float(d[top].mean())
 assert abs(score-c['score4_historical'])<1e-12
 m=gaussian_filter(cv2.resize(d.reshape(32,32),(448,448),interpolation=cv2.INTER_LINEAR),4).astype(np.float32)
 pix=m>c['map_threshold4'];erased=np.where(support,0,d);ablated=float(np.partition(erased,1014)[-10:].mean())
 rows.append(dict(image=c['image'],class_name=c['class_name'],seed=c['seed'],label=c['label'],score=score,image_alarm=score>c['threshold4'],map_nonempty=bool(pix.any()),gt448_present=bool(gt.any()),gt448_hit=bool((pix&gt).any()),top10_gt_support_count=int(support[top].sum()) if c['label'] else None,top10_gt_support_score_share=float(d[top][support[top]].sum()/d[top].sum()) if c['label'] and d[top].sum()>0 else None,gt_support_readout_erasure_still_alarm=bool(ablated>c['threshold4']) if c['label'] else None,gt_support_readout_erasure_score=ablated if c['label'] else None))
summary=[]
for cls,seed in sorted({(r['class_name'],r['seed']) for r in rows}):
 rr=[r for r in rows if (r['class_name'],r['seed'])==(cls,seed)];nn=[r for r in rr if not r['label']];tp=[r for r in rr if r['label'] and r['image_alarm']];miss=[r for r in tp if not r['gt448_hit']]
 summary.append(dict(class_name=cls,seed=seed,n=len(rr),normal_n=len(nn),normal_fp=sum(r['image_alarm'] for r in nn),normal_map_positive=sum(r['map_nonempty'] for r in nn),tp=len(tp),tp_no_gt448_hit=len(miss),tp_no_hit_empty=sum(not r['map_nonempty'] for r in miss),tp_no_hit_nonempty=sum(r['map_nonempty'] for r in miss),tp_no_hit_zero_top10_support=sum(r['top10_gt_support_count']==0 for r in miss),tp_no_hit_alarm_survives_gt_readout_erasure=sum(r['gt_support_readout_erasure_still_alarm'] for r in miss)))
out=dict(status='DESCRIPTIVE_ARRAY_REPLAY_COMPLETE_NOT_CAUSAL',bundle_sha256=bh,arrays_hashed=len(rows),seconds=time.monotonic()-start,summary=summary,rows=rows)
Path('/tmp/cv_alarm_evidence_result.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(summary))
