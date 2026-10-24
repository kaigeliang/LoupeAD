"""Server-resident one-shot queue, separately authorized on 2026-10-24."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/data/disk1/home/kgliang033/projects/aiaa3201-ea-calibration')
SOURCE = '405790c83a3302b37085845ce4b6b3a6b36f7c28'
GPU = 'GPU-33996de9-eec4-e94b-5ce9-97e14150f401'
FOLDER = ROOT / 'runs/execution'

def command(args):
    return subprocess.check_output(args,cwd=ROOT,text=True,timeout=20).strip()

def state(status,**kwargs):
    value=dict(status=status,pid=os.getpid(),updated_unix=time.time(),poll_seconds=60,
               source_commit=SOURCE,queue_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**kwargs)
    temporary=FOLDER/'queue_state.tmp'
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(FOLDER/'queue_state.json')
    print(json.dumps(value),flush=True)

def main():
    FOLDER.mkdir(parents=True,exist_ok=True)
    with (FOLDER/'queue.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('QUEUE_ALREADY_RUNNING',flush=True);return 73
        errors=0
        while True:
            if (FOLDER/'started.json').exists() or (ROOT/'runs/scores01').exists():
                state('STOP_EXISTING_RUN',reason='Never restart an existing execution');return 73
            try:
                assert command(['git','rev-parse','HEAD'])==SOURCE,'SOURCE_CHANGED'
                assert not command(['git','status','--porcelain']),'TRACKED_OR_UNTRACKED_SOURCE_CHANGE'
                gpu=command(['nvidia-smi','--query-gpu=uuid,utilization.gpu,memory.free','--format=csv,noheader,nounits'])
                identity,util,free=[x.strip() for x in gpu.split(',')]
                assert identity==GPU,'GPU_IDENTITY_CHANGED'
                processes=command(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader,nounits'])
                errors=0
            except (subprocess.SubprocessError,OSError) as exc:
                errors+=1;state('CHECK_ERROR',error=str(exc),consecutive_errors=errors)
                if errors>=5:return 1
                time.sleep(60);continue
            except AssertionError as exc:
                state('STOP_INTEGRITY',reason=str(exc));return 1
            if processes or int(util)>5 or int(free)<14000:
                state('WAITING_GPU',gpu_uuid=identity,utilization=int(util),free_MiB=int(free),processes=processes)
                time.sleep(60);continue
            # The frozen launcher independently checks three times and owns the run lock.
            with (FOLDER/'launcher.log').open('a') as log:
                child=subprocess.Popen(['bash','scripts/ea_calibration/launch.sh'],cwd=ROOT,
                                       stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                state('LAUNCH_GUARD',launcher_pid=child.pid)
                while child.poll() is None:
                    if (FOLDER/'started.json').exists():
                        state('RUNNING',launcher_pid=child.pid)
                    time.sleep(10)
            if child.returncode==75 and not (FOLDER/'started.json').exists():
                state('WAITING_GPU',reason='GPU became busy during launch guard')
                time.sleep(60);continue
            state('FINISHED' if child.returncode==0 else 'STOP_EXECUTION_ERROR',exit_code=child.returncode)
            return child.returncode

if __name__=='__main__':
    raise SystemExit(main())
