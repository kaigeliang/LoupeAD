from pathlib import Path
import json,csv,hashlib
import numpy as np
base=Path('/Users/kaigeliang/course/y3/cv/project/product-attributed-rescue/research/outputs/product_attributed_rescue_v1')
r=base/'results/evaluation'; own=Path('/tmp/cv-product-attribution-ab004')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((r/'cards/manifest.json').read_text())
comments={
 ('capsules/Data/Images/Normal/303.JPG',1):'The candidate highlight is at the right boundary of a vertical capsule in the lower-left group, rather than the earlier upper-background dark point. Normal-image false alarm; estimated-product sensitivity does not establish a defect.',
 ('capsules/Data/Images/Normal/525.JPG',1):'The candidate highlight lies on/near the surface boundary of a lower-left capsule. The normal image still receives a false alarm despite high product sensitivity.',
 ('capsules/Data/Images/Normal/525.JPG',2):'Same normal source and similar lower-left capsule surface/boundary highlight as seed1; a repeated source, not a second independent image.',
 ('capsules/Data/Images/Anomaly/008.JPG',1):'Candidate cell is in the same upper-middle capsule region as the small green GT overlay. Exact positive GT overlap is established by the array audit; the overlay is annotation, not a model contour. Defect subtype is not inferred.',
 ('capsules/Data/Images/Anomaly/087.JPG',1):'Candidate cell is on the central capsule near the small bright mark and GT overlay. This is a newly detected source-seed relative to rawdual; annotation-assisted visual check, not blind recognition.',
 ('cashew/Data/Images/Anomaly/010.JPG',0):'Candidate response is near the central inner indentation/GT-marked small low-contrast area. Exact positive overlap is supported by audited arrays; no claim of full defect coverage.',
 ('cashew/Data/Images/Anomaly/064.JPG',0):'The raw hotspot is the small bright speck at the far-left background edge. Candidate weighting suppresses this background response below its own threshold, while GT-marked points on the cashew remain undetected. Suppressing a wrong rescue is not detecting the actual defect.',
 ('capsules/Data/Images/Anomaly/038.JPG',0):'The candidate retains a response at the upper-left capsule end near GT, but it falls below its calibrated threshold. This is an original GT-supported rescue lost by the candidate.'
}
visual=[]
for m in manifest:
 key=m['id'],m['seed']
 if key in comments:
  assert sha(r/'cards'/m['file'])==m['sha256']
  visual.append(dict(**m,review=comments[key],evidence='AI direct view of saved card; not human annotation'))
assert len(visual)==8
rows=list(csv.DictReader((r/'per_image.csv').open()));key=lambda x:(x['id'],int(x['seed']))
def supported(arm):return {key(x) for x in rows if x['arm']==arm and x['label']=='1' and x['changed']=='True' and x['GT_supported']=='True'}
raw=supported('raw_two_layer');cand=supported('product_gradient')
assert len(raw)==6 and len(cand)==3 and not(raw&cand)
tokens=list(csv.DictReader((r/'mechanism_tokens.csv').open()));diag=json.loads((r/'mechanism_diagnosis.json').read_text())
for group in diag['gradient_groups']:
 selected=[x for x in tokens if x['class_name']==group['class_name'] and x['label']==group['label'] and (group['location']=='all' or (float(x['location_fraction'])>=.5)==(group['location']=='estimated_product'))]
 assert len(selected)==group['n'] and len({x['id'] for x in selected})==group['unique_images']
 for field,out in [('alpha','alpha_quantiles'),('shifted_alpha','wrong_quantiles')]:
  assert np.array_equal(np.quantile([float(x[field]) for x in selected],[.1,.5,.9]),group[out])
receipt=json.loads((own/'audit/receipt.json').read_text())
result=dict(status='B_REVIEW_PASS_FIXED_RECIPE_NO_GO',auditor_sha256=sha(own/'audit_product_attribution.py'),audit_receipt_sha256=sha(own/'audit/receipt.json'),
 audit=dict(checks=receipt['checks'],numeric_comparisons=receipt['numeric_comparisons'],elapsed_seconds=receipt['elapsed_seconds'],new_encoder_forwards=0,new_VJP=0),
 result=receipt['result']['arms'],paired_GT=dict(new=sorted(cand-raw),lost=sorted(raw-cand),retained=sorted(raw&cand)),
 visual_reviews=visual,posthoc_summary_check=dict(groups=18,all_counts_unique_source_counts_and_alpha_sham_quantiles_from_CSV_exact=True,independent_GT_reprojection=False,independent_samples=False),
 conclusion='The fixed product-gradient ratio fails both the no-new-FP and additional-GT-rescue gate. It suppresses known background responses but leaves product-surface normal hotspots and loses six existing GT-supported rescues while adding three different ones.',
 interpretive_limits=['This does not prove the original features or all gradient-based methods inseparable; it rejects the tested top2 sensitivity ratio and calibration recipe on this historically exposed two-class development cohort.',
 'High normal and GT alpha within estimated support are descriptive repeated-token/seed observations, not an independent statistical separation test or causal proof.',
 'Qualification passes validate local finite differences on four fixed normal sources; main saved absolute gradient mass is not independently redifferentiated.',
 'Estimated RGB support is not semantic object ground truth; green GT annotation and model heatmaps were kept conceptually separate.',
 'GT-supported means at least one above-threshold cell has positive projected GT overlap, not necessarily precise localization of all defect pixels.',
 'All four location_top2 new normal false alarms occur in capsules seed0, where threshold falls from 0.25506018798284336 to 0.15911764916087334; this comparison includes calibration-tail effects, not only a spatial selector.'],
 input_sha256={str(p.relative_to(base)):sha(p) for p in [r/'per_image.csv',r/'cards/manifest.json',r/'mechanism_diagnosis.json',r/'mechanism_tokens.csv',r/'summary.json']})
(own/'final_review.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print(own/'final_review.json',sha(own/'final_review.json'))
