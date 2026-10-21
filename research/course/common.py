from pathlib import Path
import hashlib
import json
import os
import time

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / 'research/course/protocol.json'
MANIFEST = ROOT / 'research/outputs/course_p1p2/manifest.json'
DATA = ROOT / 'data/visa_course/raw'
RUN = ROOT / 'runs/course_p1p2_v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while b := f.read(4 * 1024 * 1024): h.update(b)
    return h.hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def read(path): return json.loads(Path(path).read_text())
def key(image): return hashlib.sha256(image.encode()).hexdigest()[:20]
def config_id(method, track='common448', k=None, seed=None):
    return f'{method}_{track}' + (f'_k{k}_s{seed}' if k is not None else '')


def protocol():
    p = read(PROTOCOL); m = read(MANIFEST)
    assert m['protocol_sha256'] == sha(PROTOCOL)
    return p, m


def progress(stage, **kwargs):
    value = {'stage': stage, 'updated_unix': time.time(), **kwargs}
    save(RUN / f'{stage}_progress.json', value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def cpu_jobs(worker, jobs, workers=4):
    """Only independent CPU postprocessing/I/O jobs; callers join before next query."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(worker,*args) for args in jobs]
        return [future.result() for future in futures]
