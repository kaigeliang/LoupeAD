#!/usr/bin/env python3
"""Independent scalar image decision audit and sampled map/readout recomputation."""
import hashlib,json,os,pathlib,sys
import numpy as np
R=pathlib.Path(__file__).resolve().parent;P=R.parent.parent.parent;A=pathlib.Path(os.environ.get('HIFUSION_ARCHIVE','/Users/kaigeliang/datasets/visa12-hifusion-server-archive-20261114/payload'));F=R.parent/'p3_crop_boundary_v1/evidence/crop6_v1';sys.path.insert(0,str(F));import pilot_core as core
load=lambda p:json.loads(pathlib.Path(p).read_text())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def pair_auc(y,s):
 pos=[v for b,v in zip(y,s) if b];neg=[v for b,v in zip(y,s) if not b];return sum((p>n)+.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
m=load(P/'research/course/visa12_v1/manifest.json');labels={(x['class_name'],x['image']):int(x['label']) for x in m['samples']}; scores=load(R/'scores_sealed.json');res=load(R/'results.json');seal=load(R/'score_seal.json');assert sha(R/'scores_sealed.json')==seal['scores_sha256'];assert len(res['cells'])==18;checks=0;map_errors=[]
for cell in res['cells']:
 c=cell['class'];seed=cell['seed'];z=scores[c][str(seed)];images=z['images'];ids=images[100:];y=[labels[c,i] for i in ids];n=len(ids);assert n==len(y) and sum(y)==100
 for arm,key,threshold in [('candidate','candidate_scores',z['candidate_threshold']),('HiFusion','old_scores',z['old_threshold']),('Whole','whole_scores',z['whole_threshold'])]:
  vals=z[key][100:];assert len(vals)==n and len(z[key])==n+100;cal=sorted(z[key][50:100])[48];assert abs(cal-threshold)<1e-12;auc=pair_auc(y,vals);assert abs(auc-cell['arms'][arm]['normal_cal']['auroc'])<1e-12
  for mode in ('normal_cal','fixed_test_5fp'):
   neg=sorted((v for v,l in zip(vals,y) if not l),reverse=True);assert neg[4]!=neg[5];t=threshold if mode=='normal_cal' else (neg[4]+neg[5])/2;got={'TP':0,'FP':0,'TN':0,'FN':0}
   for v,l in zip(vals,y):got[('TP' if v>t else 'FN') if l else ('FP' if v>t else 'TN')]+=1
   assert all(cell['arms'][arm][mode][k]==v for k,v in got.items());checks+=1
 hi=[v>z['old_threshold'] for v in z['old_scores'][100:]];new=[v>z['candidate_threshold'] for v in z['candidate_scores'][100:]];t={'gained_tp':sum(l and not a and b for l,a,b in zip(y,hi,new)),'lost_tp':sum(l and a and not b for l,a,b in zip(y,hi,new)),'new_fp':sum(not l and not a and b for l,a,b in zip(y,hi,new)),'removed_fp':sum(not l and a and not b for l,a,b in zip(y,hi,new))};assert t==cell['transitions_vs_HiFusion']
 # Two full maps per class/seed, including a normal and anomaly; independently sort top1%.
 raw=np.load(A/c/f'raw_s{seed}.npy',mmap_mode='r');scale=load(A/c/'scores.json')['seeds'][str(seed)]['parameters']['scales'];fm=np.stack([(.5*raw[i,0]/scale['W']['iqr']+.5*raw[i,1]/scale['H']['iqr']).astype(np.float32) for i in range(50)]);sortedmaps=np.sort(fm,axis=0);t=44.1;lo=int(t);template=((1-(t-lo))*sortedmaps[lo].astype(np.float64)+(t-lo)*sortedmaps[lo+1].astype(np.float64)).astype(np.float32)
 for label in (0,1):
  j=next(i for i,l in enumerate(y) if l==label);ii=j+100;map0=(.5*raw[ii,0]/scale['W']['iqr']+.5*raw[ii,1]/scale['H']['iqr']).astype(np.float32);candidate=np.maximum(map0-template,0);vals=np.sort(candidate.ravel().astype(np.float64));top=float(vals[-(vals.size//100):].mean());peak=float(vals[-1]);tp=z['candidate_top_fit'];mp=z['candidate_peak_fit'];sc=max((top-tp['median'])/tp['iqr'],(peak-mp['median'])/mp['iqr']);err=abs(sc-z['candidate_scores'][ii]);assert err<2e-5,(c,seed,label,err);map_errors.append(err)
report={'status':'PASS','image_confusion_checks':checks,'cells':18,'sampled_map_checks':len(map_errors),'sampled_score_max_abs_error':max(map_errors),'scope':'scalar ROC and all image TP/FP/FN/TN thresholds and transitions; independent sorted quantile and sorted top readout on 36 sample maps; checks existing scores and cached maps, does not rerun encoder or full pixel ranking','results_sha256':sha(R/'results.json'),'score_seal_sha256':sha(R/'score_seal.json')}
(R/'audit_receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
