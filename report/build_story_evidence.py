"""Audit existing paired decisions for writing; no inference, fit, or new experiment."""
from pathlib import Path
import csv, hashlib, json
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'research/outputs/course_p3_joint_calibration_v1/evaluation01'
OUT=ROOT/'report/generated'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
receipt=json.loads((P/'receipt.json').read_text())
for name,h in receipt['artifacts'].items():
 if (P/name).exists(): assert sha(P/name)==h,(name,'hash mismatch')
rows=list(csv.DictReader((P/'predictions.csv').open()))
keys=['label','small_regions','small_hits','any_hit','hits','JOINT203','EA203']
for r in rows:
 for k in keys:r[k]=int(r[k])
assert len({(r['class_name'],r['seed'],r['condition'],r['image']) for r in rows})==len(rows)
conds=['clean','dim_070','bright_130','shift_12_m8'];out=[]
for cond in conds:
 rr=[r for r in rows if r['condition']==cond]
 losses=[r for r in rr if r['EA203'] and not r['JOINT203']]
 gains=[r for r in rr if not r['EA203'] and r['JOINT203']]
 x=dict(condition=cond,normal_decisions=sum(not r['label'] for r in rr),anomaly_decisions=sum(r['label'] for r in rr),fp_old=sum(not r['label'] and r['EA203'] for r in rr),fp_new=sum(not r['label'] and r['JOINT203'] for r in rr),new_small_image_misses=sum(r['label'] and r['small_regions']>0 for r in losses),lost_small_region_hits=sum(r['small_hits'] for r in losses),gained_small_region_hits=sum(r['small_hits'] for r in gains),old_small_region_hits=sum(r['small_hits']*r['EA203'] for r in rr),new_small_region_hits=sum(r['small_hits']*r['JOINT203'] for r in rr))
 x['net_small_region_hits']=x['new_small_region_hits']-x['old_small_region_hits']
 assert x['net_small_region_hits']==x['gained_small_region_hits']-x['lost_small_region_hits']
 out.append(x)
assert [x['new_small_image_misses'] for x in out]==[38,40,39,32]
assert [x['lost_small_region_hits'] for x in out]==[19,17,20,19]
assert [x['net_small_region_hits'] for x in out]==[18,18,59,10]
unique={r['image'] for r in rows if r['small_regions']>0 and r['EA203'] and not r['JOINT203']}
assert len(unique)==58
with (OUT/'repair_transitions.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n");w.writeheader();w.writerows(out)
limits=['Repeated seed/condition decisions, not independent images or regions.','small_hits is archived threshold-mask any-hit in GT connected components; not IoU-qualified recovery.','Image gating is an explicitly evaluated reporting convention, not proof an actual deployment discards maps.','Only existing CSV arithmetic and receipt hashes checked; no raw-map reevaluation or new metric performance measured.','Paired recall/FPR intervals versus EA203 in the original artifacts cross zero for every condition.']
result={'status':'EXISTING_PAIRED_ROWS_VERIFIED','date':'2026-11-02','new_experiments':False,'rows':len(rows),'unique_images':len({r['image'] for r in rows}),'unique_new_small_miss_images':58,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [P/'receipt.json',P/'predictions.csv',P/'intervals.csv',ROOT/'scripts/joint_calibration/evaluate.py']},'by_condition':out,'limitations':limits}
(OUT/'story_evidence_verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'rows':len(rows),'unique_images':result['unique_images'],'by_condition':out},indent=2))

# Saved-data supplement: distinguish decision flips from loss of an existing hit.
import gzip
component_path=ROOT/'research/outputs/course_p3_af_v1/components.csv.gz'
with gzip.open(component_path,'rt') as f:
 component_reader=csv.DictReader(f); component_fields=component_reader.fieldnames
 components={ (r['class_name'],r['seed'],r['condition'],r['image']):r
              for r in component_reader if r['arm']=='Amulti' }
for r in rows:
 if not r['label']:
  assert all(r[k]==0 for k in ['small_regions','small_hits','hits','any_hit'])
  continue
 c=components[(r['class_name'],r['seed'],r['condition'],r['image'])]
 for k in ['small_regions','small_hits','hits']:
  assert int(c[k])==r[k],(r['image'],k)
 assert int(c['gt_any_hit'])==r['any_hit']
extra=[]
for cond in conds:
 rr=[r for r in rows if r['condition']==cond]
 a=[r for r in rr if r['label']];n=[r for r in rr if not r['label']]
 loss=[r for r in a if r['EA203'] and not r['JOINT203']]
 small_loss=[r for r in loss if r['small_regions']>0]
 z={'condition':cond,'anomaly_denominator':len(a),'normal_denominator':len(n),
    'anomaly_alert_transitions':{f'{old}{new}':sum(r['EA203']==old and r['JOINT203']==new for r in a) for old in [0,1] for new in [0,1]},
    'normal_alert_transitions':{f'{old}{new}':sum(r['EA203']==old and r['JOINT203']==new for r in n) for old in [0,1] for new in [0,1]},
    'small_image_alert_losses':len(small_loss),
    'small_image_alert_losses_without_prior_small_hit':sum(r['small_hits']==0 for r in small_loss),
    'small_image_alert_losses_with_prior_small_hit':sum(r['small_hits']>0 for r in small_loss),
    'always_output_small_hits_old_and_new':sum(r['small_hits'] for r in a),
    'always_output_hit_changes':0,
    'image_nfr_all_images':(len(loss)+sum(not r['EA203'] and r['JOINT203'] for r in n))/len(rr)}
 assert sum(z['anomaly_alert_transitions'].values())==len(a)
 assert sum(z['normal_alert_transitions'].values())==len(n)
 extra.append(z)
loss_rows=[r for r in rows if r['label'] and r['small_regions'] and r['EA203'] and not r['JOINT203']]
supplement={'status':'SAVED_ROW_SUPPLEMENT_VERIFIED','date':'2026-11-02',
 'scope':'No inference, training, threshold search or raw-map metric evaluation.',
 'inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [component_path,P/'predictions.csv']},
 'component_schema':component_fields,'matched_anomaly_rows':sum(r['label'] for r in rows),'verified_zero_gt_normal_rows':sum(not r['label'] for r in rows),'by_condition':extra,
 'unique_images_with_small_alert_loss':len({r['image'] for r in loss_rows}),
 'unique_images_with_lost_preexisting_small_hit':len({r['image'] for r in loss_rows if r['small_hits']>0}),
 'interpretation':['Transition 10 means old alert, new no-alert; 01 means the reverse.',
 'NFR is old-correct to new-incorrect divided by all image decisions; normal and anomaly transitions are both included.',
 'Always-output equality follows from fixed maps and archived hit counts, not a newly measured AUPIMO score.',
 'Component table contains per-image counts, not component IDs, areas, intersection pixels or IoU; these fields cannot reconstruct IAP, PL or AUPIMO.',
 'No new independent cohort or method replication is established by this supplement.']}
(OUT/'cache_evidence_supplement.json').write_text(json.dumps(supplement,indent=2)+'\n')
print(json.dumps(supplement,indent=2))
