"""Bounded D037 pipeline, two CPU workers, no model loading or parameter search."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.course.p3_readout import CONFIGS

RUN = ROOT / 'runs/course_p3_hotspot_v1'
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')


def run(tag, script, *args):
    command = [sys.executable, '-u', str(ROOT / 'scripts/course' / script), *args]
    logs = RUN / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f'START {tag}', flush=True)
    with (logs / f'{tag}.log').open('a') as stream:
        result = subprocess.run(command, cwd=ROOT, env=ENV, stdout=stream, stderr=subprocess.STDOUT)
    record = {'tag': tag, 'command': command, 'started_unix': started, 'finished_unix': time.time(),
              'returncode': result.returncode}
    (logs / f'{tag}.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'END {tag}: returncode={result.returncode}, seconds={record["finished_unix"]-started:.1f}', flush=True)
    if result.returncode:
        raise RuntimeError(f'{tag} failed; see {logs / (tag + ".log")}')


def bounded(tasks):
    """Only two submitted jobs; do not launch queued work after a failure."""
    iterator = iter(tasks)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(run, *task) for task in [next(iterator, None), next(iterator, None)] if task}
        while futures:
            finished, futures = wait(futures, return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()
            for _ in finished:
                task = next(iterator, None)
                if task:
                    futures.add(pool.submit(run, *task))


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    run('freeze', 'run_p3_hotspot.py', 'freeze')
    run('stability_score', 'run_p3_hotspot.py', 'stability')
    run('stability_evaluate', 'evaluate_p3_hotspot_images.py', 'stability')
    bounded([(f'score_primary_{cid}', 'run_p3_hotspot.py', 'score', '--split', 'primary', '--configuration', cid)
             for cid in CONFIGS])
    run('assemble_primary', 'run_p3_hotspot.py', 'assemble', '--split', 'primary')
    jobs = []
    for cid in CONFIGS:
        jobs.append((f'pixel_{cid}', 'evaluate_p3_hotspot_pixels.py', '--configuration', cid))
        for split in ('00', '01', '02', '03'):
            jobs.append((f'score_{split}_{cid}', 'run_p3_hotspot.py', 'score', '--split', split, '--configuration', cid))
    bounded(jobs)
    for split in ('00', '01', '02', '03'):
        run(f'assemble_{split}', 'run_p3_hotspot.py', 'assemble', '--split', split)
    run('spatial_evaluate', 'evaluate_p3_hotspot_images.py', 'spatial')
    run('pixel_aggregate', 'evaluate_p3_hotspot_pixels.py', '--aggregate')
    run('source_verify', 'run_p3_hotspot.py', 'verify')
    print('PIPELINE_COMPLETE: fixed scoring/evaluation matrix; reporting and independent audit remain', flush=True)


if __name__ == '__main__':
    import fcntl
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
