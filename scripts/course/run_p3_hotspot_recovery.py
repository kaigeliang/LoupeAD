"""Finish the predeclared matrix after a pixel histogram precision stop.

This does not change scoring or relax an evaluation tolerance. Failed pixel
parts remain intact for separate full-exact numerical resolution.
"""
from pathlib import Path
import gzip
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/course'))
from run_p3_hotspot_pipeline import run, bounded, CONFIGS, RUN


def guarded_pixel(cid):
    try:
        run(f'pixel_{cid}', 'evaluate_p3_hotspot_pixels.py', '--configuration', cid)
    except RuntimeError:
        path = RUN / 'pixel_parts' / (cid + '.json.gz')
        with gzip.open(path, 'rt') as stream:
            part = json.load(stream)
        assert part['status'] == 'BLOCKED_NUMERICAL_PRECISION' and part['precision_issues']
        print(f'{cid}: original precision block preserved; exact numerical resolution required', flush=True)


def main():
    bounded([(f'score_{split}_{cid}', 'run_p3_hotspot.py', 'score', '--split', split, '--configuration', cid)
             for cid in CONFIGS for split in ('00', '01', '02', '03')])
    for split in ('00', '01', '02', '03'):
        run(f'assemble_{split}', 'run_p3_hotspot.py', 'assemble', '--split', split)
    run('spatial_evaluate', 'evaluate_p3_hotspot_images.py', 'spatial')
    run('source_verify', 'run_p3_hotspot.py', 'verify')
    # Existing complete and blocked parts are preserved; only missing parts run.
    for cid in CONFIGS:
        if not (RUN / 'pixel_parts' / (cid + '.json.gz')).exists():
            guarded_pixel(cid)
    run('independent_portable', 'verify_p3_hotspot.py', '--portable')
    run('independent_maps', 'verify_p3_hotspot.py', '--maps')
    print('FIXED_MATRIX_AND_FORMULA_AUDITS_COMPLETE: pixel precision resolution/reporting remain', flush=True)


if __name__ == '__main__':
    import fcntl
    with (RUN / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
