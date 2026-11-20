"""Single-use supervisor enforcing one cumulative six-hour experiment budget."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from run import sha, write


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    args=p.parse_args();root=Path(args.out).resolve()
    lock=os.open(root/'launch.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(lock,str(os.getpid()).encode());os.close(lock)
    contract=json.loads((root/'contract.json').read_text())
    for rel,h in contract['files'].items():assert sha(root/rel)==h,rel
    protocol=json.loads((root/'protocol.json').read_text());start=time.time()
    write(root/'execution.json',{'started_unix':start,'deadline_unix':start+protocol['max_gpu_seconds'],
                                'pid':os.getpid(),'contract_sha256':sha(root/'contract.json')})
    base=[sys.executable,str(root/'source'/'run.py')]
    shared=['--out',str(root),'--assets',contract['assets'],'--data',contract['data']]
    stages=[]
    for cls in protocol['classes']:
        stages.append((cls+'_warmup',base+['train','--phase','warmup','--class-name',cls]+shared))
    for cls in protocol['classes']:
        stages.append((cls+'_arms',base+['train','--phase','arms','--class-name',cls]+shared))
    stages.append(('predict',base+['predict']+shared))
    stages.append(('evaluate',[sys.executable,str(root/'source'/'evaluate.py'),'--out',str(root),'--data',contract['data']]))
    receipt={'status':'RUNNING','stages':[],'started_unix':start}
    write(root/'pipeline_status.json',receipt)
    try:
        for name,command in stages:
            remaining=start+protocol['max_gpu_seconds']-time.time()
            if remaining<=0:raise TimeoutError('global budget exhausted')
            with (root/(name+'.log')).open('x') as log:
                st=time.time();proc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=remaining)
            receipt['stages'].append({'name':name,'returncode':proc.returncode,'seconds':time.time()-st})
            write(root/'pipeline_status.json',receipt)
            if proc.returncode:raise RuntimeError(name+' failed; no automatic retry')
        receipt['status']='COMPLETE'
    except Exception as e:
        receipt['status']='FAILED_OR_BUDGET_STOP';receipt['error']=repr(e)
        raise
    finally:
        receipt['elapsed_seconds']=time.time()-start
        write(root/'pipeline_status.json',receipt)


if __name__=='__main__':main()
