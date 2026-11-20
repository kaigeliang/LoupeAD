"""Pair new large-whole results with previously sealed equal-protocol anchors."""
import json,statistics
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
old=json.loads((p.parent/'hifusion_query_reference_factorial_20261118/k4_results.json').read_text());new=json.loads((p/'visa_results.json').read_text());assert old['manifest_sha256']==new['manifest_sha256'];assert new['status']=='COMPLETE_SELF_CHECK_REQUIRED'
classes=sorted({x['class'] for x in new['records']});assert len(classes)==12
arms={}
for side in new['scales']:arms[f'whole_{side}']={(x['class'],x['seed']):x for x in new['records'] if x['side']==side}
for arm in ('q0r0','original_lo_full','original_hi_full'):arms[arm]={(x['class'],x['seed']):x for x in old['records'] if x['arm']==arm}
keys={(c,s) for c in classes for s in (0,1,2)};assert all(set(x)==keys for x in arms.values())
rng=np.random.default_rng(20261118);ix=rng.integers(0,len(classes),size=(10000,len(classes)));pairs={};perclass={}
for side in new['scales']:
 a=f'whole_{side}'
 for ctrl in ('q0r0','original_hi_full'):
  name=a+'_minus_'+ctrl;x=np.array([statistics.mean(arms[a][c,s]['pixel_ap']-arms[ctrl][c,s]['pixel_ap'] for s in (0,1,2)) for c in classes]);pairs[name]={'mean':float(x.mean()),'class_bootstrap_95':[float(v) for v in np.quantile(x[ix].mean(1),[.025,.975])],'scope':'class resampling after averaging paired seeds; conditional on test images and references'};perclass[name]=dict(zip(classes,map(float,x)))
(p/'visa_paired.json').write_text(json.dumps({'status':'COMPLETE_SELF_CHECK_REQUIRED','pairs':pairs,'per_class':perclass},indent=2)+'\n')
