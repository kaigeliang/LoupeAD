"""Normal-only paired synthetic diagnostics; no parameter selection."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import save,key
from scripts.course.run_p3_rhpm import OUT,WORK,gzread
from research.course.p3_rhpm_v1 import STATES

def main():
 rows=gzread(OUT/'synthetic_diagnostics.json.gz');idx={(r['seed'],r['image'],r['kind']):r for r in rows};out=[]
 for r in rows:
  if r['kind']=='clean':continue
  seed,image,kind=r['seed'],r['image'],r['kind'];base=idx[seed,image,'clean']
  block=int(key(image),16)%4;y=4+(block//2)*16;x=4+(block%2)*16
  area=np.zeros((32,32),bool);area[y:y+8,x:x+8]=1
  with np.load(WORK/'synthetic'/f'{key(str(seed)+"|"+image+"|"+kind)}_scores.npz') as z, np.load(WORK/'synthetic'/f'{key(str(seed)+"|"+image+"|clean")}_scores.npz') as clean:
   for arm in ['C0','C1','C2','C3','C4','C5','C6']:
    out.append(dict(class_name=r['class_name'],seed=seed,image=image,kind=kind,arm=arm,global_score_delta=r['top'][arm]-base['top'][arm],region_mean_delta=float((z[arm]-clean[arm])[area].mean()),outside_mean_delta=float((z[arm]-clean[arm])[~area].mean())))
 summary=[]
 for kind in ['global','local','copy']:
  for arm in ['C0','C1','C2','C3','C4','C5','C6']:
   rr=[r for r in out if r['kind']==kind and r['arm']==arm]
   summary.append(dict(kind=kind,arm=arm,records=len(rr),**{k:float(np.mean([r[k] for r in rr])) for k in ['global_score_delta','region_mean_delta','outside_mean_delta']}))
 save(OUT/'synthetic_summary.json',dict(status='COMPLETE',summary=summary,interpretation='paired score shifts from known normal-only interventions; no real anomaly improvement claim; includes mask changes; not used to tune parameters'))
if __name__=='__main__':main()
