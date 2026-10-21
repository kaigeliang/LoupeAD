"""Run model suites in isolated CPU processes; no encoder inference or GPU probe."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/outputs/three_model_cpu_prep'


def main():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               MPLCONFIGDIR=str(ROOT / 'cache/matplotlib'))
    for test, stem in [('tests/test_three_model_diagnostics.py', 'cpu_tests'),
                       ('tests/test_p1_preparation.py', 'p1_regression')]:
        with (OUT / f'{stem}.log').open('w') as log:
            subprocess.run([sys.executable, '-m', 'pytest', '-q', test,
                            '--junitxml=' + str(OUT / f'{stem}.xml')],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'PASS isolated CPU suite: {test}', flush=True)


if __name__ == '__main__':
    main()
