"""Recover TAI smoke comparison after controller import failure; no inference."""
import argparse
import json
import sys
from pathlib import Path
base=Path('/mnt/data/kaigeliang/subspace_course_parallel_20261117')
hiad=Path('/mnt/data/kaigeliang/hiad_course_20261117')
sys.path[:0]=[str(base/'source/extra_deps'),str(base/'source/deps'),str(hiad/'compat_site'),str(hiad/'extra_site')]
import numpy as np
ap=argparse.ArgumentParser();ap.add_argument('k',type=int,choices=[1,8]);ap.add_argument('--aligned-opencv',action='store_true');args=ap.parse_args()
suffix='_opencv410' if args.aligned_opencv else ''
out=base/f'outputs/smoke_k{args.k}{suffix}';cell=out/f'cells/candle_s0_k{args.k}'
identity=json.loads((cell/'identity.json').read_text())
assert len(identity['references'])==args.k and len(identity['query_ids'])==2
assert 'Label-free export complete' in (cell/'adapted.log').read_text(errors='replace')
files=sorted((cell/'adapted').rglob('raw448/q*.npz'));refs=sorted((base/f'source/ref_k{args.k}').glob('q*.npz'))
assert len(files)==len(refs)==2
records=[]
for a,b in zip(files,refs):
 assert a.stem==b.stem
 with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
  ds=abs(float(x['score'])-float(y['score']))
  u=x['anomaly_map'].astype(np.float32);v=y['anomaly_map'].astype(np.float32);diff=np.abs(u-v)
  dm=float(np.max(diff))
  records.append({'image':a.stem,'score_abs':ds,'map_abs':dm,'map_mean_abs':float(diff.mean()),
                  'map_differing_pixels':int(np.count_nonzero(diff)),'map_pixels':int(diff.size),
                  'max_relative_abs':float((diff/(np.abs(v)+1e-6)).max())})
receipt=out/'receipt.json'
if receipt.exists():raise RuntimeError(f'Refusing overwrite {receipt}')
status='PASS' if all(r['score_abs']<2e-5 and r['map_abs']<.001 for r in records) else 'FAIL'
receipt.write_text(json.dumps({'status':status,'scope':f'candle K{args.k} seed0, 2 normal calibration images; TAI vs original server',
 'results':records,'score_tolerance':2e-5,'map_tolerance':.001,
 'note':'Prediction process completed; original controller lacked parent numpy path. Comparison independently recovered from saved outputs.'},indent=2)+'\n')
print('TAI_SMOKE_'+status,args.k,json.dumps(records),flush=True)
