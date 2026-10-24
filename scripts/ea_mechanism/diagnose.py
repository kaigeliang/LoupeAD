"""Normal-only exact global/local decomposition across all six classes."""
import sys,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *
B=ROOT/'research/outputs/course_p3_ea_mechanism_v1'
def main():
 out=B/'diagnosis01';assert not out.exists();out.mkdir()
 params=read(CM/'parameters/primary.json')
 original=ROOT/'research/outputs/course_p3_readout_v1/scalar_features.json.gz'
 raw={(r['configuration'],r['image']):r for r in gz(original) if r['role']!='test'}
 extra={(r['configuration'],r['image']):r for r in read(OUT/'scores02/scalar_features.json') if r['role']=='additional_threshold'}
 pr=ROOT/'research/outputs/course_p3_brightness_probe_v1'
 changed={(r['configuration'],r['image']):r for r in read(pr/'scores01/scalar_features.json')}
 probe={(r['class_name'],r['seed'],r['image'],r['condition']):r for r in read(pr/'scores01/scores.json')}
 normal={(r['class_name'],r['seed'],r['image']):r for r in read(OUT/'scores02/scores.json') if r['role']=='additional_threshold'}
 cm={(r['configuration'],r['image']):r for r in gz(CM/'scores/primary.json.gz')}
 budget=read(ROOT/'research/outputs/p3_direction_d041/normal_budget_plan.json')
 paired=[];tails=[];scales=[];check_count=0
 def z(r,p):return ((r['global_score']-p['fit']['global']['median'])/p['fit']['global']['scale'],(r['local_max']-p['fit']['local']['median'])/p['fit']['local']['scale'])
 for cid,cc in params.items():
  seed=int(cid.split('_s')[-1])
  for cls,p in cc.items():
   for e in ('AC','AD'):
    ep=p['experts'][e];cfg='ac_common448' if e=='AC' else cid;scale=ep['alignment']['scale']
    scales.append(dict(class_name=cls,seed=seed,expert=e,global_IQR=ep['fit']['global']['scale'],local_IQR=ep['fit']['local']['scale'],expert_IQR=scale,global_raw_to_fusion=1/(2*scale*ep['fit']['global']['scale']),local_raw_to_fusion=1/(2*scale*ep['fit']['local']['scale'])))
    for image in p['normal_fit']:
     g0,l0=z(raw[cfg,image],ep)
     for cond in ('dim_070','bright_130'):
      g,l=z(changed[cfg,image+'|'+cond],ep);dg=g-g0;dl=l-l0
      # Exact Shapley decomposition for two inputs of max; no fitted weights.
      sg=.5*((max(g,l0)-max(g0,l0))+(max(g,l)-max(g0,l)))
      sl=.5*((max(g0,l)-max(g0,l0))+(max(g,l)-max(g,l0)))
      delta=(max(g,l)-max(g0,l0))/(2*scale);selected_delta=dg if g0>=l0 else dl;bonus=(max(g,l)-max(g0,l0)-selected_delta)/(2*scale)
      assert abs(delta-(sg+sl)/(2*scale))<1e-10 and bonus>=-1e-10;check_count+=2
      paired.append(dict(class_name=cls,seed=seed,expert=e,image=image,condition=cond,clean_zg=g0,clean_zl=l0,delta_zg=dg,delta_zl=dl,delta_fusion=delta,global_shapley=sg/(2*scale),local_shapley=sl/(2*scale),branch_switched=(g0>=l0)!=(g>=l),switch_bonus=bonus,mean_channel_delta=(dg+dl)/(4*scale),gap_delta=(abs(g-l)-abs(g0-l0))/(4*scale)))
   ids=p['normal_threshold']+budget['classes'][cls]['additional_threshold_ids']
   scores={i:(cm[cid,i]['scores']['E_mean'] if i in p['normal_threshold'] else normal[cls,seed,i]['scores']['E_mean']) for i in ids};ordered=sorted(ids,key=lambda i:(scores[i],i));rank={i:j+1 for j,i in enumerate(ordered)}
   for i in ids:
    rr={}
    for e in ('AC','AD'):
     ep=p['experts'][e];cfg='ac_common448' if e=='AC' else cid;g,l=z((raw if i in p['normal_threshold'] else extra)[cfg,i],ep);a=ep['alignment'];rr[e]=dict(g=g,l=l,u=(max(g,l)-a['median'])/a['scale'])
    assert abs((rr['AC']['u']+rr['AD']['u'])/2-scores[i])<1e-8;check_count+=1
    for e in ('AC','AD'):
     r=rr[e];tails.append(dict(class_name=cls,seed=seed,expert=e,image=i,source='old50' if i in p['normal_threshold'] else 'extra153',rank203=rank[i],upper_tail=rank[i]>=196,fusion_score=scores[i],aligned_contribution=r['u']/2,zg=r['g'],zl=r['l'],global_wins=r['g']>=r['l'],channel_gap=abs(r['g']-r['l']),expert_dominates=r['u']>=rr['AD' if e=='AC' else 'AC']['u']))
 # Verify paired contributions against independently exported E_mean changes.
 paired_idx={(r['class_name'],r['seed'],r['image'],r['condition'],r['expert']):r for r in paired}
 for k,r in probe.items():
  delta=sum(paired_idx[k+(e,)]['delta_fusion'] for e in ('AC','AD'));before=cm[f'ad_common448_k4_s{k[1]}',k[2]]['scores']['E_mean'];assert abs(delta-(r['scores']['E_mean']-before))<1e-8;check_count+=1
 summary=[];tail_summary=[];asym=[]
 for cls in sorted({r['class_name'] for r in paired}):
  for e in ('AC','AD'):
   for cond in ('dim_070','bright_130'):
    rr=[r for r in paired if (r['class_name'],r['expert'],r['condition'])==(cls,e,cond)]
    summary.append(dict(class_name=cls,expert=e,condition=cond,n=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ('delta_fusion','global_shapley','local_shapley','branch_switched','switch_bonus','mean_channel_delta','gap_delta')}))
   rr=[r for r in tails if r['class_name']==cls and r['expert']==e]
   for tail in (False,True):
    a=[r for r in rr if r['upper_tail']==tail];tail_summary.append(dict(class_name=cls,expert=e,upper_tail=tail,n=len(a),global_win_fraction=float(np.mean([r['global_wins'] for r in a])),dominant_expert_fraction=float(np.mean([r['expert_dominates'] for r in a])),median_channel_gap=float(np.median([r['channel_gap'] for r in a])),mean_contribution=float(np.mean([r['aligned_contribution'] for r in a]))))
   rr=[r for r in paired if r['class_name']==cls and r['expert']==e and r['condition']=='dim_070'];sums={k:[] for k in ('delta_fusion','global_shapley','local_shapley','switch_bonus','mean_channel_delta','gap_delta')}
   for d in rr:
    q=paired_idx[(cls,d['seed'],d['image'],'bright_130',e)]
    for k in sums:sums[k].append(d[k]+q[k])
   asym.append(dict(class_name=cls,expert=e,**{k:float(np.mean(v)) for k,v in sums.items()}))
 for name,rr in [('paired_decomposition',paired),('normal_tail_channels',tails),('scale_amplification',scales),('response_summary',summary),('tail_summary',tail_summary),('asymmetry_summary',asym)]:table(out/(name+'.csv'),rr)
 inputs=[original,CM/'parameters/primary.json',CM/'scores/primary.json.gz',OUT/'scores02/scalar_features.json',OUT/'scores02/scores.json',pr/'scores01/scalar_features.json',pr/'scores01/scores.json',ROOT/'research/outputs/p3_direction_d041/normal_budget_plan.json']
 save(out/'receipt.json',dict(status='NORMAL_ONLY_DIAGNOSTIC_VERIFIED',identity_checks=check_count,paired_expert_rows=len(paired),normal_tail_expert_rows=len(tails),new_GPU_forwards=0,new_candidate=False,labels_used=False,original_scalar_file_contains_test_rows='read container, immediately filter role!=test; no test rows analyzed',source_sha256=sha(Path(__file__)),inputs={str(p.relative_to(ROOT)):sha(p) for p in inputs},artifacts={p.name:sha(p) for p in out.iterdir()}))
 print('checks',check_count)
 for r in summary:
  if r['condition']=='bright_130':print(r)
if __name__=='__main__':main()
