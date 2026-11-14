#!/usr/bin/env python3
"""Evaluate sealed normal-only thresholds against previously frozen crop6 scores."""
import hashlib,json,pathlib,collections
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent;OLD=ROOT.parent/'p3_crop_boundary_v1/evidence/crop6_v1'
def load(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def main():
 p=load(ROOT/'protocol.json');seal=load(ROOT/'calibration_seal.json');assert seal['status']=='SEALED' and seal['protocol_sha256']==sha(ROOT/'protocol.json') and seal['normal_input_sha256']==sha(ROOT/'normal_input.json')
 plan=load(ROOT/'evaluation_plan.json');assert plan['evaluator_sha256']==sha(ROOT/'evaluate.py') and plan['protocol_sha256']==sha(ROOT/'protocol.json')
 for path,h in plan['test_inputs'].items():assert sha(OLD/path)==h, path
 for name,h in seal['calibration_file_hashes'].items():assert sha(ROOT/name)==h
 gt=load(OLD/'evaluation/index.json');lookup={(x['class_name'],x['image'],x['condition']):x['label'] for x in gt};assert len(lookup)==len(gt)
 records=[];summaries={};classes=p['classes'];seeds=p['seeds'];conditions=['clean','dim_070','bright_130','shift_12_m8']
 for cls in classes:
  for seed in seeds:
   rows=load(OLD/'groups'/f'{cls}_s{seed}'/'scores.json'); params=load(OLD/'groups'/f'{cls}_s{seed}'/'parameters.json'); t=seal['thresholds'][cls][str(seed)];old=t['old'];new=t['new'];assert abs(old-params['arms']['HiFusion']['threshold'])<1e-12 and new>=old-1e-12
   for cond in conditions:
    test=[r for r in rows if r['group']=='test' and r['condition']==cond];assert len(test)>0
    y=np.array([lookup[(cls,r['image'],cond)] for r in test],dtype=bool);v=np.array([r['scores']['HiFusion'] for r in test]);a=v>old;b=v>new
    assert y.any() and (~y).any() and np.all(~b|a)
    def calc(z):
     tp=int((z&y).sum());fp=int((z&~y).sum());return {'TP':tp,'FN':int(y.sum())-tp,'FP':fp,'TN':int((~y).sum())-fp,'recall':tp/int(y.sum()),'fpr':fp/int((~y).sum())}
    records.append({'class':cls,'seed':seed,'condition':cond,'old':calc(a),'new':calc(b),'removed_fp_images':[test[i]['image'] for i in np.where(a&~b&~y)[0]],'lost_tp_images':[test[i]['image'] for i in np.where(a&~b&y)[0]],'old_threshold':old,'new_threshold':new})
 for cond in conditions:
  subset=[r for r in records if r['condition']==cond];assert len(subset)==18
  summaries[cond]={}
  for arm in ('old','new'):
   cell=[r[arm] for r in subset];summaries[cond][arm]={'macro_fpr':float(np.mean([z['fpr'] for z in cell])),'macro_recall':float(np.mean([z['recall'] for z in cell])),**{k:sum(z[k] for z in cell) for k in ('TP','FN','FP','TN')}}
  summaries[cond]['removed_fp']=sum(len(r['removed_fp_images']) for r in subset);summaries[cond]['lost_tp']=sum(len(r['lost_tp_images']) for r in subset)
 out={'scope':'six historical development classes, K4, three reference seeds, same test images repeatedly exposed; existing +12/-8 test transform included in calibration transform family','protocol_sha256':sha(ROOT/'protocol.json'),'calibration_seal_sha256':sha(ROOT/'calibration_seal.json'),'evaluation_index_sha256':sha(OLD/'evaluation/index.json'),'summaries':summaries,'cells':records}
 (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
