"""Compare sealed original-host vs TAI float32 normal-only smoke outputs."""
import argparse
import json
import sys
from pathlib import Path
base=Path('/mnt/data/kaigeliang/subspace_course_parallel_20261117');hiad=Path('/mnt/data/kaigeliang/hiad_course_20261117')
sys.path[:0]=[str(base/'source/extra_deps'),str(base/'source/deps'),str(hiad/'compat_site'),str(hiad/'extra_site')]
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('k',type=int,choices=[1,8]);args=ap.parse_args()
tai=base/f'outputs/crosshost_f32_k{args.k}';assert json.loads((tai/'complete.json').read_text())['status']=='SCORES_COMPLETE'
actual=sorted((tai/'adapted').rglob('raw448/q*.npz'));prior=sorted((base/f'source/ref_f32_k{args.k}').glob('q*.npz'));assert len(actual)==len(prior)==2
records=[]
for a,b in zip(actual,prior):
 assert a.stem==b.stem
 with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
  u=x['anomaly_map'];v=y['anomaly_map'];assert u.shape==v.shape==(448,448) and u.dtype==v.dtype==np.float32
  diff=np.abs(u-v);records.append({'image':a.stem,'score_abs':abs(float(x['score'])-float(y['score'])),
   'map_abs':float(diff.max()),'map_mean_abs':float(diff.mean()),'map_differing_pixels':int(np.count_nonzero(diff))})
status='PASS' if all(r['score_abs']<2e-5 and r['map_abs']<.001 for r in records) else 'FAIL'
out=base/f'outputs/crosshost_f32_compare_k{args.k}.json';assert not out.exists()
out.write_text(json.dumps({'status':status,'scope':f'candle K{args.k} seed0, 2 normal calibration queries; float32 TAI vs original server',
 'score_tolerance':2e-5,'map_tolerance':.001,'results':records,'note':'This validates float32 map export, not the previously failed float16 exports.'},indent=2)+'\n')
print('CROSSHOST_F32_'+status,args.k,json.dumps(records),flush=True)
