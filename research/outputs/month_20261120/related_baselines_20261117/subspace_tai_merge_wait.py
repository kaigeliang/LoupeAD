"""Merge four sealed, disjoint TAI SubspaceAD shards; then evaluate once."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

base=Path('/mnt/data/kaigeliang/subspace_course_parallel_20261117')
expected='b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c'
start=time.monotonic()
while True:
 missing=[]
 for i in range(4):
  seal=base/f'outputs/shard{i}/complete.json'
  if not seal.exists():
   missing.append(i)
   x=subprocess.run(['tmux','has-session','-t',f'cv_subspace_tai_shard{i}_20261117'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
   if x.returncode:raise SystemExit(f'Shard {i} ended without seal; no evaluation started.')
 if not missing:break
 if time.monotonic()-start>14*86400:raise SystemExit('Shard wait timed out; no evaluation started.')
 time.sleep(30)
records=[];keys=set()
merged=base/'merged'
if merged.exists():raise SystemExit('Merged directory exists; refusing overwrite.')
merged.mkdir();(merged/'cells').mkdir()
for i in range(4):
 shard=base/f'outputs/shard{i}';d=json.loads((shard/'complete.json').read_text())
 assert d['status']=='SCORES_COMPLETE' and d['manifest_sha256']==expected and len(d['cells'])==36
 for r in d['cells']:
  key=(r['class'],r['seed'],r['k']);assert key not in keys;keys.add(key)
  name=f"{r['class']}_s{r['seed']}_k{r['k']}";cell=shard/'cells'/name
  identity=json.loads((cell/'identity.json').read_text());assert (identity['class'],identity['seed'],identity['k'])==key
  assert (cell/'complete.json').exists()
  (merged/'cells'/name).symlink_to(cell,target_is_directory=True)
  records.append({**r,'shard':i})
assert len(keys)==144
(merged/'complete.json').write_text(json.dumps({'status':'SCORES_COMPLETE','manifest_sha256':expected,'cells':records},indent=2)+'\n')
print('ALL_SHARDS_SEALED; starting evaluation',flush=True)
hiad=Path('/mnt/data/kaigeliang/hiad_course_20261117')
python=str(hiad/'.venv/bin/python')
os.environ['PYTHONPATH']=f'{base}/source/extra_deps:{base}/source/deps:{base}/source/code:{base}/source/code/src:{hiad}/compat_site:{hiad}/extra_site'
os.execv(python,[python,'-u',str(base/'source/subspace_tai_evaluate.py'),'--method','subspace'])
