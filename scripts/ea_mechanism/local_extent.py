"""Check whether normal upper-tail local peaks persist in top1%-area readout."""
import sys,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.ea_calibration.common import *
B=ROOT/'research/outputs/course_p3_ea_mechanism_v1';out=B/'extent01';assert not out.exists();out.mkdir()
params=read(CM/'parameters/primary.json');raw={(r['configuration'],r['image']):r for r in gz(ROOT/'research/outputs/course_p3_readout_v1/scalar_features.json.gz') if r['role']!='test'};extra={(r['configuration'],r['image']):r for r in read(OUT/'scores02/scalar_features.json') if r['role']=='additional_threshold'}
tails=list(csv.DictReader((B/'diagnosis01/normal_tail_channels.csv').open()));detail=[];summary=[]
for cid,cc in params.items():
 seed=int(cid.split('_s')[-1])
 for cls,p in cc.items():
  for e in ('AC','AD'):
   cfg='ac_common448' if e=='AC' else cid;rr=[r for r in tails if r['class_name']==cls and int(r['seed'])==seed and r['expert']==e]
   records=[(raw if r['source']=='old50' else extra)[cfg,r['image']] for r in rr];maxs=np.array([r['local_max'] for r in records]);top=np.array([r['top1'] for r in records]);fit=np.array([raw[cfg,i]['top1'] for i in p['normal_fit']]);med=float(np.median(fit));scale=float(np.diff(np.quantile(fit,[.25,.75]))[0]);assert scale>0
   for r,m,t in zip(rr,maxs,top):
    rank=float(np.mean(top<=t));detail.append(dict(class_name=cls,seed=seed,expert=e,image=r['image'],upper_tail=r['upper_tail']=='True',local_wins=r['global_wins']=='False',local_max=m,top1=t,top1_over_max=float(t/m),top1_z=(t-med)/scale,top1_percentile203=rank,top1_in_upper8=rank>=196/203))
for cls in sorted({r['class_name'] for r in detail}):
 for e in ('AC','AD'):
  for tail in (False,True):
   rr=[r for r in detail if (r['class_name'],r['expert'],r['upper_tail'])==(cls,e,tail)]
   summary.append(dict(class_name=cls,expert=e,upper_tail=tail,n=len(rr),top1_upper8_count=sum(r['top1_in_upper8'] for r in rr),median_top1_percentile=float(np.median([r['top1_percentile203'] for r in rr])),median_top1_over_max=float(np.median([r['top1_over_max'] for r in rr])),median_top1_z=float(np.median([r['top1_z'] for r in rr]))))
table(out/'details.csv',detail);table(out/'summary.csv',summary)
save(out/'receipt.json',dict(status='DESCRIPTIVE_VERIFIED',rows=len(detail),GT_used=False,new_GPU=0,interpretation='Top1% persistence describes readout breadth; no connectedness/location or defect evidence',source_sha256=sha(Path(__file__)),artifacts={p.name:sha(p) for p in out.iterdir()}))
for r in summary:
 if r['expert']=='AC' and r['upper_tail']:print(r)
