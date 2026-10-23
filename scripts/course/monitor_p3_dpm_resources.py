"""Read-only resource timeline; stops at S0 pipeline completion or failure."""
import json,time,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];WORK=ROOT/'runs/course_p3_dpm_v1'
def command(args):
    r=subprocess.run(args,capture_output=True,text=True);return dict(returncode=r.returncode,stdout=r.stdout.strip())
with (WORK/'resource_timeline.jsonl').open('a',buffering=1) as out:
    while True:
        obj=dict(time_unix=time.time(),gpu=command(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader']),
            processes=command(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader']))
        try:obj['progress']=json.loads((WORK/'progress.json').read_text())
        except (OSError,ValueError):obj['progress']=None
        out.write(json.dumps(obj)+'\n')
        selected=(ROOT/'research/outputs/course_p3_dpm_v1/selected_scheduling_resume.json').exists()
        final=WORK/('s0_selected_exit.json' if selected else 's0_masked_exit.json')
        if final.exists():
            end=json.loads(final.read_text())
            if end['exit_code'] or end['stage']=='s0_complete':break
        time.sleep(30)
