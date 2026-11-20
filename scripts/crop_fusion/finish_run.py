"""One-shot continuation: await a sealed run, evaluate, and generate error sheets.
No model loading, new experiments, notifications, or automatic retries.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    args=parser.parse_args()
    out=args.output
    amendment=json.loads((out/'execution_amendment.json').read_text())
    contract=json.loads((out/'contract.json').read_text())
    deadline=amendment['conservative_workflow_start_unix']+contract['budget']['wall_seconds']
    receipt=out/'postprocess_receipt.json'
    try:
        while not (out/'run_receipt.json').exists():
            if time.time()>deadline:raise RuntimeError('Original workflow deadline exceeded')
            time.sleep(5)
        run=json.loads((out/'run_receipt.json').read_text())
        if run['status']!='SCORES_SEALED':raise RuntimeError('Run stopped: '+run['status'])
        for script in ['evaluate.py','visualize.py']:
            remaining=int(deadline-time.time())
            if remaining<=0:raise RuntimeError('Original workflow deadline exceeded')
            subprocess.run([sys.executable,str(args.source/'scripts/crop_fusion'/script),'--output',str(out)],
                           check=True,timeout=remaining)
        result=dict(status='COMPLETE_EVALUATED_AWAITING_INDEPENDENT_REVIEW',model_calls=0,
                    evaluation='evaluation.json',paired_changes='paired_changes.json',visual='visual/index.json')
    except Exception as exc:
        result=dict(status='STOPPED',error=str(exc),model_calls=0)
        receipt.write_text(json.dumps(result,indent=2)+'\n')
        raise
    receipt.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
