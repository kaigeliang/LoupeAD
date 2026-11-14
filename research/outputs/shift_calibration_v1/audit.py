#!/usr/bin/env python3
"""Independent scalar arithmetic audit of the sealed calibration and test comparisons."""
import json,pathlib,hashlib
R=pathlib.Path(__file__).resolve().parent;O=R.parent/'p3_crop_boundary_v1/evidence/crop6_v1'
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
s=read(R/'calibration_seal.json');p=read(R/'protocol.json');a=read(R/'results.json');inputs=read(R/'normal_input.json');assert s['protocol_sha256']==sha(R/'protocol.json') and s['normal_input_sha256']==sha(R/'normal_input.json');assert len(s['parities'])==18 and max(x['error'] for x in s['parities'])<=.0002
labels={(x['class_name'],x['image'],x['condition']):x['label'] for x in read(O/'evaluation/index.json')};checks=0
for c in p['classes']:
 cal=read(R/f'{c}_calibration.json');assert sha(R/f'{c}_calibration.json')==s['calibration_file_hashes'][f'{c}_calibration.json']
 for seed in p['seeds']:
  seed=str(seed);rows=cal[seed]['rows'];assert len(rows)==50 and len({x['image'] for x in rows})==50
  for x in rows:assert x['clean']==inputs[c]['groups'][seed]['clean_scores'][x['image']]
  grouped=[max(z['clean'],z['plus'],z['minus']) for z in rows];clean=[z['clean'] for z in rows];assert sorted(clean)[48]==cal[seed]['old_threshold'];assert sorted(grouped)[48]==cal[seed]['new_threshold']>=cal[seed]['old_threshold'];assert s['thresholds'][c][seed]=={'old':cal[seed]['old_threshold'],'new':cal[seed]['new_threshold']};checks+=1
  scores=read(O/'groups'/f'{c}_s{seed}'/'scores.json')
  for cond in ('clean','dim_070','bright_130','shift_12_m8'):
   target=next(x for x in a['cells'] if x['class']==c and x['seed']==int(seed) and x['condition']==cond); records=[x for x in scores if x['group']=='test' and x['condition']==cond];old=cal[seed]['old_threshold'];new=cal[seed]['new_threshold'];counts={'old':{'TP':0,'FP':0,'TN':0,'FN':0},'new':{'TP':0,'FP':0,'TN':0,'FN':0}};lost=[];removed=[]
   for z in records:
    y=labels[(c,z['image'],cond)];score=z['scores']['HiFusion'];before=score>old;after=score>new
    for arm,v in [('old',before),('new',after)]:counts[arm][('TP' if v else 'FN') if y else ('FP' if v else 'TN')]+=1
    if before and not after:(lost if y else removed).append(z['image'])
   for arm in counts:
    for k,v in counts[arm].items():assert target[arm][k]==v
   assert target['lost_tp_images']==lost and target['removed_fp_images']==removed;checks+=1
report={'status':'PASS','scope':'18 threshold cells and 72 image-level test cells, every prediction and transition recomputed with independent scalar implementation; validates saved scores not neural forward, geometry, or physical source independence','checks':checks,'calibration_seal_sha256':sha(R/'calibration_seal.json'),'results_sha256':sha(R/'results.json')}
(R/'audit_receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
