"""Fit only on fit50 and seal rank196/203 before parsing test scores."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.joint_calibration.core import *
def main():
 freeze_check();out=B/'normal01';assert not out.exists();out.mkdir()
 params=read(CM/'parameters/primary.json');raw={(r['configuration'],r['image']):r for r in gz(ROOT/'research/outputs/course_p3_readout_v1/scalar_features.json.gz') if r['role']!='test'};extra={(r['configuration'],r['image']):r for r in read(OUT/'scores02/scalar_features.json') if r['role']=='additional_threshold'};budget=read(ROOT/'research/outputs/p3_direction_d041/normal_budget_plan.json');models={};scores=[];thresholds={}
 for cid,cc in params.items():
  seed=int(cid.split('_s')[-1])
  for cls,p in cc.items():
   key=f'{cls}_{seed}';models[key]={}
   for e in ('AC','AD'):
    cfg='ac_common448' if e=='AC' else cid;ep=p['experts'][e];bank=np.array([vector(raw[cfg,i]['global_score'],raw[cfg,i]['local_max'],ep) for i in p['normal_fit']]);loo=distance(bank,bank,np.arange(50));rms=float(np.sqrt(np.mean(loo**2)));assert rms>1e-6,('DEGENERATE',cls,seed,e)
    models[key][e]=dict(bank=bank.tolist(),median=float(np.median(loo)),rms=rms,fit_ids=p['normal_fit'],loo_scores=loo.tolist())
   vals=[]
   for i in p['normal_threshold']+budget['classes'][cls]['additional_threshold_ids']:
    db=raw if i in p['normal_threshold'] else extra;v={}
    for e in ('AC','AD'):
     cfg='ac_common448' if e=='AC' else cid;r=db[cfg,i];v[e]=predict(vector(r['global_score'],r['local_max'],p['experts'][e]),models[key][e])
    score=(v['AC']+v['AD'])/2;vals.append(score);scores.append(dict(class_name=cls,seed=seed,image=i,score=score,AC=v['AC'],AD=v['AD']))
   assert len(vals)==203;thresholds[key]=rank_threshold(vals,196)
 save(out/'models.json',models);save(out/'thresholds.json',thresholds);table(out/'scores.csv',scores)
 save(out/'receipt.json',dict(status='NORMAL_MODEL_AND_THRESHOLDS_SEALED',plan_sha256=sha(B/'plan.json'),source_commit=__import__('subprocess').check_output(['git','rev-parse','HEAD'],text=True).strip(),test_rows_used=0,GT_used=False,encoder_forwards=0,artifacts={p.name:sha(p) for p in out.iterdir()}))
 print('SEALED',len(scores),'normal scores',len(thresholds),'thresholds')
if __name__=='__main__':main()
