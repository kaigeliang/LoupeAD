"""Retire the four original HiAD shards only after their next atomic seal."""
import hashlib
import json
import os
import re
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

RUNNERS = (503757, 503990, 504537, 504724)
ROOT = Path(__file__).resolve().parent.parent
SEAL = re.compile(r'^TAI_HIAD_COMPLETE (\d) (\w+) (\d) (\d) ([a-f0-9]{64})$', re.M)
DEADLINE_SEC = 30 * 60


def seals(gpu):
    log = ROOT / f'logs/hiad-gpu{gpu}.log'
    return SEAL.findall(log.read_text(errors='replace'))


def original_group(pid, gpu):
    proc = Path(f'/proc/{pid}')
    try:
        args = (proc / 'cmdline').read_bytes().split(b'\0')
        if args == [b'']:
            return None  # procfs may still hold an exited zombie
        assert args[:4] == [b'.venv/bin/python', b'-u', b'course_runtime/hiad_tai_runner.py', str(gpu).encode()], (pid, 'runner')
        assert proc.stat().st_uid == os.getuid() and (proc / 'cwd').resolve(strict=True) == ROOT, (pid, 'owner or directory')
        pgid, sid = os.getpgid(pid), os.getsid(pid)
        assert pgid == sid and pgid != os.getpgrp(), (pid, pgid, sid)
        parent_args = Path(f'/proc/{pgid}/cmdline').read_bytes()
        assert b'hiad_tai_runner.py' in parent_args and f'logs/hiad-gpu{gpu}.log'.encode() in parent_args
    except (FileNotFoundError, ProcessLookupError):
        return None
    return pgid


def launch_recovery(gpu):
    session = f'cv_hiad_resume_gpu{gpu}'
    already_running = subprocess.run(
        ['tmux', 'has-session', '-t', f'={session}'], capture_output=True, check=False,
    ).returncode == 0
    if already_running:
        return
    command = (
        'env PYTHONPATH="$PWD/extra_site:$PWD/compat_site" TORCH_HOME="$PWD/weights/torch-hub" '
        'OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 '
        f'.venv/bin/python -u course_runtime/hiad_tai_fast_runner.py {gpu} original '
        f'>> logs/hiad-resume-gpu{gpu}.log 2>&1'
    )
    subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(ROOT), command], check=True)


def process_group_exists(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def main():
    pending = {gpu: (pid, len(seals(gpu))) for gpu, pid in enumerate(RUNNERS)}
    deadline = time.monotonic() + DEADLINE_SEC
    while pending and time.monotonic() < deadline:
        for gpu, (pid, initial) in list(pending.items()):
            pgid = original_group(pid, gpu)
            if pgid is None:
                print(json.dumps({'gpu': gpu, 'status': 'ORIGINAL_SHARD_ALREADY_EXITED'}), flush=True)
                launch_recovery(gpu)
                del pending[gpu]
                continue
            records = seals(gpu)
            if len(records) <= initial:
                continue
            gpu_id, category, seed, shot, expected = records[-1]
            assert int(gpu_id) == gpu
            key = f'{category}_s{seed}_k{shot}'
            path = ROOT / 'outputs' / key / 'scores.npz'
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert digest == expected, path
            try:
                assert original_group(pid, gpu) == pgid
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            print(json.dumps({'gpu': gpu, 'status': 'RETIRED_AFTER_SEAL', 'key': key, 'sha256': digest,
                              'time': datetime.now().astimezone().isoformat()}), flush=True)
            stop_deadline = time.monotonic() + 15
            while process_group_exists(pgid) and time.monotonic() < stop_deadline:
                time.sleep(0.1)
            assert not process_group_exists(pgid), (pgid, 'original group still exists')
            launch_recovery(gpu)
            del pending[gpu]
        if pending:
            time.sleep(0.5)
    assert not pending, ('no new seal before deadline; original jobs left running', list(pending))


if __name__ == '__main__':
    main()
