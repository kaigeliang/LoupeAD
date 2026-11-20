"""Launch isolated SubspaceAD matrix only after normal-only K8 smoke passes."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

root=Path.home()/'projects/related_baselines_setup_20261117/course_runtime'
receipt=root/'subspace_course_smoke_k8/smoke_receipt.json'
start=time.monotonic()
while not receipt.exists():
    p=subprocess.run(['ps','-eo','args'],capture_output=True,text=True,check=True)
    active=any('cv_subspace_course_run_v2.py --smoke-k8' in x and 'subspace_wait_smoke.py' not in x for x in p.stdout.splitlines())
    if not active:raise SystemExit('K8 smoke ended without PASS receipt; full matrix not started.')
    if time.monotonic()-start>3600:raise SystemExit('K8 smoke wait exceeded 1 hour; full matrix not started.')
    time.sleep(30)
d=json.loads(receipt.read_text())
if d.get('status')!='PASS':raise SystemExit('K8 smoke did not pass; full matrix not started.')
print('K8_SMOKE_PASS; starting isolated full SubspaceAD matrix.',flush=True)
runner=root/'subspace_course_run.py'
os.execv(sys.executable,[sys.executable,'-u',str(runner)])
