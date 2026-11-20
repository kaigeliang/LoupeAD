"""Single-launch bounded supervisor; never retries a scientific run."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path


def main(root):
    fd=os.open(root/'launch.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    p=json.loads((root/'protocol.json').read_text());st=time.time()
    status=dict(status='RUNNING',pid=os.getpid(),started_unix=st,stages=[])
    def save():
        temp=root/'pipeline_status.tmp';temp.write_text(json.dumps(status,indent=2)+'\n');temp.replace(root/'pipeline_status.json')
    save()
    try:
        for name,seconds in [('run',p['wall_seconds']),('evaluate',900)]:
            started=time.time()
            with (root/(name+'.log')).open('x') as log:
                proc=subprocess.run([sys.executable,str(root/'source'/('frozen_'+name+'.py')),'--root',str(root)],
                                    stdout=log,stderr=subprocess.STDOUT,timeout=seconds)
            status['stages'].append(dict(name=name,returncode=proc.returncode,seconds=time.time()-started));save()
            if proc.returncode:raise RuntimeError(name+' failed; no automatic restart')
        status['status']='COMPLETE'
    except Exception as e:
        status.update(status='STOPPED',error=repr(e));raise
    finally:
        status['elapsed_seconds']=time.time()-st;save()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True,type=Path)
    main(parser.parse_args().root.resolve())
