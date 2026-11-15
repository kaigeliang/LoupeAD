#!/usr/bin/env python3
"""Bounded local transport/controller for this one run; no training or tuning."""
from pathlib import Path
import subprocess,time,tempfile,json,shutil,sys,hashlib
R=Path(__file__).resolve().parent
REMOTE='/mnt/data/kaigeliang/hifusion_context_halo_20261115'
KG='runs/hifusion_context_halo_20261115'
PY='/mnt/data/kaigeliang/football/e2espot-event18/.venv/bin/python'
PROTOCOL_SHA=hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest()
def command(args,timeout=120):
 return subprocess.run(args,check=True,text=True,capture_output=True,timeout=timeout).stdout
def state(stage,**data):
 (R/'migration_controller_state.json').write_text(json.dumps({'stage':stage,'time_unix':time.time(),**data},indent=2)+'\n');print(stage,flush=True)
def main():
 state('WAITING_FOR_KG_GPU_SEAL');start=time.monotonic()
 while time.monotonic()-start<6000:
  out=command(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','kliang-server',f'if test -f ~/{KG}/failure.json; then echo FAILED; elif test -f ~/{KG}/gpu_seal.json; then echo READY; else echo RUNNING; fi'])
  if 'FAILED' in out:raise RuntimeError('kg GPU attempt failed; see failure.json')
  if 'READY' in out:break
  time.sleep(30)
 else:raise RuntimeError('kg GPU seal wait timeout')
 state('TRANSFERRING_SEALED_GRIDS');tmp=Path(tempfile.mkdtemp(prefix='hifusion-kg-transfer-'))
 try:
  command(['ssh','kliang-server',f'cd ~/{KG} && tar czf kg_grids.tar.gz chewinggum candle gpu_seal.json cross_machine_parity.json'],300)
  command(['scp',f'kliang-server:{KG}/kg_grids.tar.gz',str(tmp/'kg_grids.tar.gz')],600)
  command(['scp',str(tmp/'kg_grids.tar.gz'),f'TAI:{REMOTE}/kg_grids.tar.gz'],600)
  command(['ssh','TAI',f'cd {REMOTE} && test ! -e chewinggum && test ! -e candle && tar xzf kg_grids.tar.gz'],300)
  state('TAI_CPU_CALIBRATION_EVALUATION_AUDIT')
  command(['ssh','TAI',f'cd {REMOTE} && timeout 60m {PY} migration_calibrate.py > migration_calibrate.log 2>&1 && timeout 60m {PY} evaluate_run.py > evaluation.log 2>&1 && timeout 15m {PY} migration_audit.py --root {REMOTE} --expected-protocol-sha256 {PROTOCOL_SHA} > independent_scalar_audit.json 2> independent_scalar_audit.stderr'],8200)
  names=['score_seal.json','gpu_seal.json','results.json','independent_scalar_audit.json']
  for name in names:command(['scp',f'TAI:{REMOTE}/{name}',str(R/name)],120)
  state('COMPLETED_REVIEW_REQUIRED',result=str(R/'results.json'))
 finally:shutil.rmtree(tmp)
if __name__=='__main__':
 try:main()
 except Exception as e:state('FAILED',error=repr(e));raise
