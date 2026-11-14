#!/usr/bin/env python3
"""Seal normal-only inputs for a grouped shift calibration experiment."""
import hashlib,json,pathlib
ROOT=pathlib.Path(__file__).resolve().parent
OLD=ROOT.parent/'p3_crop_boundary_v1/evidence/crop6_v1'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=load(OLD/'assets/manifest.json');oldprotocol=load(OLD/'protocol.json');seeds=(17,29,43); output={}
for cls,s in manifest['classes'].items():
 assert len(s['normal_threshold'])==50
 refs={str(seed):s['references'][str(seed)] for seed in seeds}
 groups={}
 for seed in seeds:
  d=OLD/'groups'/f'{cls}_s{seed}';rows=load(d/'scores.json');params=load(d/'parameters.json');clean={r['image']:r['scores']['HiFusion'] for r in rows if r['group']=='normal_threshold' and r['condition']=='clean'}
  assert set(clean)==set(s['normal_threshold']) and len(clean)==50
  groups[str(seed)]={'parameters':params,'clean_scores':clean,'source_scores_sha256':sha(d/'scores.json'),'source_params_sha256':sha(d/'parameters.json')}
 paths=set(s['normal_threshold'])|{p for rr in refs.values() for p in rr}
 assert not paths.intersection(s['test'])
 hashes={p:oldprotocol['input_files']['assets/rgb/'+p] for p in sorted(paths)}
 output[cls]={'references':refs,'normal_threshold':s['normal_threshold'],'image_sha256':hashes,'groups':groups}
assert len(output)==6 and sum(len(v['normal_threshold']) for v in output.values())==300
protocol={'purpose':'groupwise-max shift augmented normal calibration, HiFusion original crop6','classes':sorted(output),'seeds':list(seeds),'reference_budget':4,'fit_images':50,'threshold_images':50,'transform':'identity, (+12,-8), (-12,+8) pixels in 448-equivalent source coordinates; nearest, reflect101','rule':'max of three image scores per original normal; 49th ascending of 50 group maxima; strict >','old_rule':'49th ascending of 50 clean scores; strict >','held_in':'(+12,-8) is identical to historical shifted test condition; inverse and clean included; no claim of unseen-shift generalization','readout':'old normal-fit scales, zscore parameters and banks unchanged','evaluation':'sealed historic six-class scores: clean, dim, bright, shift; report pooled counts and class macro FPR/recall and paired FN/FP transitions, no refit','risk':'threshold only increases; cannot improve FN or AUROC; normal 5% tail coverage not guaranteed','source_files':{x:sha(OLD/x) for x in ['pilot_core.py','geometry.py','protocol.json','assets/manifest.json']},'gt_or_test_read_by_producer':False,'weight_sha256':'b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'}
for name,obj in [('normal_input.json',output),('protocol.json',protocol)]:
 p=ROOT/name
 if p.exists():raise SystemExit(f'refusing overwrite {p}')
 p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
print('sealed',sha(ROOT/'normal_input.json'),sha(ROOT/'protocol.json'))
