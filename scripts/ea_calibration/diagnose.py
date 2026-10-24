"""Describe the old normal threshold tail without selecting a new threshold."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *

def main():
    check();out=OUT/'diagnosis';out.mkdir();rows=gz(AF/'scores.json.gz');params=read(CM/'parameters/primary.json');tail=[];summary=[]
    rng=np.random.default_rng(20261024);draws=rng.integers(0,50,(2000,50))
    for cls in read(AF/'thresholds.json'):
        for seed in SEEDS:
            par=params[f'ad_common448_k4_s{seed}'][cls];byid={r['image']:r for r in rows if r['class_name']==cls and r['seed']==seed and r['condition']=='clean'}
            for arm in ('E_mean','AD_P'):
                ids=par['normal_threshold'];vals=np.array([byid[i]['scores'][arm] for i in ids]);tau=rank_threshold(vals,49);assert abs(tau-par['thresholds'][arm])<2e-5
                bt=np.sort(vals[draws],axis=1)[:,48];q=np.quantile(bt,[.025,.5,.975]);fit=np.array([byid[i]['scores'][arm] for i in par['normal_fit']]);iqr=np.diff(np.quantile(fit,[.25,.75]))[0]
                summary.append(dict(class_name=cls,seed=seed,arm=arm,threshold=tau,normal_fit_IQR=iqr,bootstrap_low=q[0],bootstrap_median=q[1],bootstrap_high=q[2],interval_width_fit_IQR=(q[2]-q[0])/iqr,threshold_rank48=rank_threshold(vals,48),threshold_rank50=rank_threshold(vals,50)))
                for ix in np.argsort(vals)[-5:]:
                    r=byid[ids[ix]];ap=r['scores']['AC_P'];dp=r['scores']['AD_P'];a=par['experts']['AC']['alignment'];d=par['experts']['AD']['alignment'];ua=(ap-a['median'])/a['scale'];ud=(dp-d['median'])/d['scale']
                    tail.append(dict(class_name=cls,seed=seed,arm=arm,image=ids[ix],score=vals[ix],AC_aligned=ua,AD_aligned=ud))
    table(out/'normal_tail.csv',tail);table(out/'threshold_sensitivity.csv',summary)
    save(out/'receipt.json',dict(status='DESCRIPTIVE_ONLY',bootstrap_draws=2000,new_threshold_selected=False,uses_test_labels=False,artifacts={p.name:sha(p) for p in out.iterdir()}))
    print(json.dumps([r for r in summary if r['class_name']=='capsules'],indent=2))
if __name__=='__main__':main()
