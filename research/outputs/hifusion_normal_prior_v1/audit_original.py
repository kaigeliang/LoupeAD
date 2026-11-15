#!/usr/bin/env python3
"""Independent scalar check on original-six image results and 36 sample maps."""
import hashlib,json,pathlib
import numpy as np
R=pathlib.Path(__file__).resolve().parent;SOURCE=pathlib.Path('/mnt/data/kaigeliang/p3_native_crop6_v1_20261023');load=lambda p:json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
s=load(R/'original_scores_sealed.json');seal=load(R/'original_scores_seal.json');res=load(R/'original_results.json');assert sha(R/'original_scores_sealed.json')==seal['scores_sha256'] and len(res['cells'])==72
index=load(SOURCE/'evaluation/index.json');gt={(r['class_name'],r['image'],r['condition']):int(r['label']) for r in index};checks=0;errors=[]
for cls,groups in s.items():
 for seed,z in groups.items():
  for cond in ('clean','dim_070','bright_130','shift_12_m8'):
   cell=next(r for r in res['cells'] if (r['class'],r['seed'],r['condition'])==(cls,int(seed),cond));ids=[i for i,row in enumerate(z['index']) if row['group']=='test' and row['condition']==cond];y=[gt[(cls,z['index'][i]['image'],cond)] for i in ids]
   for arm,key,tkey in [('candidate','candidate_scores','candidate_threshold'),('HiFusion','old_scores','old_threshold'),('Whole','whole_scores','whole_threshold')]:
    vals=[z[key][i] for i in ids];cal=sorted(z[key][50:100])[48];assert abs(cal-z[tkey])<1e-12;neg=sorted([v for v,l in zip(vals,y) if not l],reverse=True);pos=[v for v,l in zip(vals,y) if l];auc=sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg));assert abs(auc-cell['arms'][arm]['normal_cal']['auroc'])<1e-12
    for mode,t in [('normal_cal',z[tkey]),('fixed_test_5fp',(neg[4]+neg[5])/2)]:
     count={'TP':0,'FP':0,'TN':0,'FN':0}
     for v,l in zip(vals,y):count[('TP' if v>t else 'FN') if l else ('FP' if v>t else 'TN')]+=1
     assert all(cell['arms'][arm][mode][k]==v for k,v in count.items());checks+=1
   hi=[z['old_scores'][i]>z['old_threshold'] for i in ids];new=[z['candidate_scores'][i]>z['candidate_threshold'] for i in ids];tr={'gained_tp':sum(l and not a and b for l,a,b in zip(y,hi,new)),'lost_tp':sum(l and a and not b for l,a,b in zip(y,hi,new)),'new_fp':sum(not l and not a and b for l,a,b in zip(y,hi,new)),'removed_fp':sum(not l and a and not b for l,a,b in zip(y,hi,new))};assert tr==cell['transitions_vs_HiFusion']
  raw=np.load(SOURCE/'groups'/f'{cls}_s{seed}'/'rawmaps.npy',mmap_mode='r');scale=load(SOURCE/'groups'/f'{cls}_s{seed}'/'parameters.json')['scales'];fit=np.stack([(.5*raw[i,0]/scale['W']['iqr']+.5*raw[i,1]/scale['H']['iqr']).astype(np.float32) for i in range(50)]);v=np.sort(fit,axis=0);q=44.1;i=int(q);template=((1-(q-i))*v[i].astype(np.float64)+(q-i)*v[i+1].astype(np.float64)).astype(np.float32)
  for label in (0,1):
   j=next(i for i,row in enumerate(z['index']) if row['group']=='test' and row['condition']=='clean' and gt[(cls,row['image'],'clean')]==label);a=(.5*raw[j,0]/scale['W']['iqr']+.5*raw[j,1]/scale['H']['iqr']).astype(np.float32);d=np.maximum(a-template,0);order=np.sort(d.ravel().astype(np.float64));top=order[-(order.size//100):].mean();maximum=order[-1];tp=z['candidate_top_fit'];mp=z['candidate_peak_fit'];score=max((top-tp['median'])/tp['iqr'],(maximum-mp['median'])/mp['iqr']);e=abs(score-z['candidate_scores'][j]);assert e<2e-5;errors.append(float(e))
result={'status':'PASS','image_confusion_checks':checks,'cells':72,'sampled_maps':len(errors),'sampled_score_max_abs_error':max(errors),'scope':'independent scalar ROC and all image decisions, thresholds, transitions; sorted quantile/map on 36 examples; no encoder or full pixel ranking recomputation','results_sha256':sha(R/'original_results.json'),'score_seal_sha256':sha(R/'original_scores_seal.json')};(R/'original_audit_receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
