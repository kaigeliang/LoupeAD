"""Run the frozen pipeline after an already active complete-share download.
No new training; any failed stage halts. Does not restart inference.
"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from mpdd_confirmation import sha,write

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--download-pid',type=int,required=True);a=ap.parse_args();code=a.run/'code'
    launch=dict(started=time.time(),status='WAITING_FOR_DOWNLOAD',source=str(a.source),code_hashes={p.name:sha(p) for p in code.iterdir() if p.is_file()},training_steps=0)
    write(a.run/'pipeline_launch.json',launch)
    try:
        while not (a.run/'data/download_manifest.json').exists():
            os.kill(a.download_pid,0);time.sleep(20)
        for stage in ['qualify','infer','evaluate']:
            # Snapshot files must stay unchanged while this run is active.
            for p,h in launch['code_hashes'].items():assert sha(code/p)==h,p
            if stage=='infer':
                snap=subprocess.check_output(['nvidia-smi'],text=True)
                owners=subprocess.check_output(['ps','-eo','user,pid,args'],text=True)
                write(a.run/'gpu_launch_snapshot.json',dict(nvidia_smi=snap,process_owners=[x for x in owners.splitlines() if 'python' in x]))
                free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0]);assert free>10240,free
            write(a.run/'pipeline_status.json',dict(stage=stage,status='RUNNING',time=time.time()))
            if stage=='evaluate':cmd=[sys.executable,str(code/'evaluate_mpdd.py'),'--run',str(a.run)]
            else:cmd=[sys.executable,str(code/'mpdd_confirmation.py'),'--stage',stage,'--run',str(a.run),'--source',str(a.source),'--protocol',str(code/'protocol.json')]
            subprocess.run(cmd,check=True,timeout=3900 if stage=='infer' else 1800)
        write(a.run/'pipeline_status.json',dict(status='COMPLETE',time=time.time()))
    except Exception as e:
        write(a.run/'pipeline_status.json',dict(status='STOPPED',error=str(e),time=time.time()));raise
if __name__=='__main__':main()
