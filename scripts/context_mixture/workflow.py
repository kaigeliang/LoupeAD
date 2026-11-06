"""One authorized stage-A workflow. No retries, queue, stage B or parameter search."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    a = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        raise FileExistsError('A fresh run directory is required')
    started = time.time()
    stages = []
    for module in ['run', 'evaluate']:
        log = a.output.parent/(a.output.name+'.'+module+'.log') if module == 'run' else a.output/'evaluation.log'
        with log.open('x') as stream:
            result = subprocess.run([sys.executable, '-m', 'scripts.context_mixture.'+module,
                                     '--output', str(a.output)], cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        if module == 'run' and a.output.exists():
            log.replace(a.output/'run.log')
        stages.append(dict(module=module, returncode=result.returncode))
        if result.returncode:
            break
    a.output.mkdir(exist_ok=True)
    (a.output/'workflow_receipt.json').write_text(json.dumps(dict(
        status='COMPLETE' if len(stages) == 2 and not stages[-1]['returncode'] else 'STOPPED',
        stage='development_replay', stages=stages, start_unix=started, end_unix=time.time(),
        stage_b_run=False, automatic_retry=False), indent=2)+'\n')
    if stages[-1]['returncode']:
        raise SystemExit(stages[-1]['returncode'])


if __name__ == '__main__':
    main()
