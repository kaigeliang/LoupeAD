"""Serial classic MVTec AD baseline pipeline; --preflight is CPU/read-only."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.course.mvtec_ad_baselines.common import (
    RUN, OUT, PROTOCOL, MANIFEST, protocol, preflight, read, save, sha,
    expected_counts, configurations, key, require,
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def gpu_snapshot(device):
    def query(args):
        return subprocess.check_output(['nvidia-smi', *args], text=True).strip()
    gpu = query(['--query-gpu=uuid,name,memory.total,memory.used,utilization.gpu', '--format=csv,noheader'])
    apps = query(['--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory', '--format=csv,noheader'])
    own_device = [line.strip() for line in apps.splitlines() if line.split(',')[0].strip() == device]
    require(device in {line.split(',')[0].strip() for line in gpu.splitlines()}, 'Requested GPU UUID missing')
    return dict(gpu=gpu, requested_device_processes=own_device)


def commands(python):
    runner = [python, 'scripts/mvtec_ad/run_baselines.py']
    tracks = [('ad', 'common448'), ('ad', 'native_ad448'), ('ac', 'common448'), ('ac', 'native_ac518')]
    stages = [('rgb', runner + ['rgb'], False)]
    stages += [(m+'_'+t+'_normal_parity', runner+[m, '--track', t, '--normal-only'], True) for m, t in tracks]
    stages += [('template', runner+['template'], False), ('ae', runner+['ae'], True)]
    stages += [(m+'_'+t, runner+[m, '--track', t], True) for m, t in tracks]
    stages += [('evaluate_and_aggregate', [python, 'scripts/mvtec_ad/evaluate.py', '--summarize'], False)]
    return stages


def disk_snapshot(resources):
    floor = resources['minimum_runtime_free_disk_gib']
    require(type(floor) in (int, float) and floor > 0, 'Runtime disk floor must be frozen')
    free = shutil.disk_usage(ROOT).free
    return dict(free_disk_bytes=free, minimum_runtime_free_disk_gib=floor,
                sufficient=free >= floor*1024**3)


def freeze_scores(p, m, source_commit, deadline=None):
    """Authenticate exactly the expected exports; unrelated/partial files fail."""
    expected = {(cid, row['class_name'], key(row['image'])): row
                for cid in configurations(p) for row in m['samples'] if row['role'] in ('calibration', 'test')}
    actual = {tuple(path.relative_to(RUN/'predictions').with_suffix('').parts): path
              for path in (RUN/'predictions').glob('*/*/*.json')}
    require(set(actual) == set(expected), 'Prediction identity set is not complete/exact')
    arrays = {tuple(path.relative_to(RUN/'predictions').with_suffix('').parts)
              for path in (RUN/'predictions').glob('*/*/*.npz')}
    require(arrays == set(expected), 'Prediction array identity set is not complete/exact')
    identity = read(RUN/'run_identity.json')['identity_sha256']
    protocol_sha, manifest_sha = sha(PROTOCOL), sha(MANIFEST)
    metadata = {}
    for item, path in actual.items():
        require(deadline is None or time.monotonic() < deadline, 'CPU score-freeze wall limit exceeded')
        cid, cls, _ = item
        row, sample = read(path), expected[item]
        bound = dict(configuration=cid, class_name=cls, image=sample['image'], role=sample['role'],
                     protocol_sha256=protocol_sha, manifest_sha256=manifest_sha, identity_sha256=identity)
        require(all(row.get(k) == v for k, v in bound.items()), 'Export source/identity mismatch')
        require(sha(path.with_suffix('.npz')) == row['map_sha256'], 'Export map hash mismatch')
        metadata[str(path.relative_to(RUN))] = sha(path)
        require(deadline is None or time.monotonic() <= deadline, 'CPU score-freeze wall limit exceeded')
    receipt = dict(status='ALL_SCORES_EXPORTED', utc=utc(), source_commit=source_commit,
                   protocol_sha256=sha(PROTOCOL), manifest_sha256=sha(MANIFEST),
                   identity_sha256=identity, expected_counts=expected_counts(p, m),
                   metadata_sha256=metadata, source_images_or_gt_decoded=False)
    save(RUN/'score_freeze.json', receipt)
    save(OUT/'score_freeze.json', {k:v for k,v in receipt.items() if k != 'metadata_sha256'} |
         dict(full_receipt_sha256=sha(RUN/'score_freeze.json')))
    return receipt


def execute():
    check = preflight()
    require(check['status'] == 'PASS_CPU_PREFLIGHT', 'CPU preflight failed: '+json.dumps(check))
    p, m = protocol()
    require(p.get('execution_authorized') is True, 'Execution is not authorized in frozen protocol')
    resource = p['resources']
    require(type(resource['allow_shared_gpu']) is bool, 'Explicit shared GPU policy required')
    require(0 < resource['max_model_wall_seconds'] <= 14400, 'Invalid model wall ceiling')
    require(0 < resource['max_gpu_allocated_bytes'] <= 6*1024**3, 'Invalid GPU allocation ceiling')
    cpu_limit = resource.get('max_cpu_wall_seconds', 28800)
    require(0 < cpu_limit <= 28800, 'Invalid CPU wall ceiling')
    snapshot = gpu_snapshot(resource['gpu_uuid'])
    require(resource['allow_shared_gpu'] or not snapshot['requested_device_processes'], 'Requested exclusive GPU is busy')
    RUN.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (RUN/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = uuid.uuid4().hex
        attempt_dir = OUT/'pipeline_attempts'/attempt
        attempt_dir.mkdir(parents=True)
        if (OUT/'execution_receipt.json').exists():
            (attempt_dir/'previous_execution_receipt.json').write_bytes((OUT/'execution_receipt.json').read_bytes())
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        receipt = dict(status='RUNNING', verification_status='UNVERIFIED', started_utc=utc(),
                       source_commit=commit, protocol_sha256=sha(PROTOCOL), manifest_sha256=sha(MANIFEST),
                       expected_counts=expected_counts(p,m), attempt_id=attempt, pid=os.getpid(),
                       gpu_before=snapshot, shared_gpu=resource['allow_shared_gpu'],
                       gpu_stage_wall_seconds=0, cpu_stage_wall_seconds=0, stages=[],
                       automatic_retry=False, scope='Classic MVTec AD P1/P2; no P3, AD2, or external submission')
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES=resource['gpu_uuid'],
                   OMP_NUM_THREADS='6', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='6',
                   XFORMERS_DISABLED='1', PYTHONUNBUFFERED='1')
        child = None
        def publish():
            save(attempt_dir/'execution_receipt.json', receipt)
            save(OUT/'execution_receipt.json', receipt)
        def stop_owned_child():
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=10)
        def interrupted(signum, frame):
            raise RuntimeError('Pipeline interrupted by signal '+str(signum))
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        publish()
        try:
            for name, command, is_gpu in commands(sys.executable):
                disk = disk_snapshot(resource)
                receipt['last_disk_check'] = disk
                require(disk['sufficient'], 'Runtime disk floor reached')
                if name == 'evaluate_and_aggregate':
                    freeze_started = time.monotonic()
                    try:
                        require(receipt['cpu_stage_wall_seconds'] < cpu_limit, 'Cumulative CPU stage wall limit reached')
                        freeze_scores(p, m, commit, deadline=freeze_started+cpu_limit-receipt['cpu_stage_wall_seconds'])
                    finally:
                        receipt['cpu_stage_wall_seconds'] += time.monotonic()-freeze_started
                budget_key = 'gpu_stage_wall_seconds' if is_gpu else 'cpu_stage_wall_seconds'
                budget = resource['max_model_wall_seconds'] if is_gpu else cpu_limit
                require(receipt[budget_key] < budget, 'Cumulative stage wall limit reached')
                log = RUN/'logs'/f'{name}_{attempt}.log'
                log.parent.mkdir(parents=True, exist_ok=True)
                stage = dict(name=name, command=command, gpu=is_gpu, started_utc=utc(), status='RUNNING', log=str(log))
                receipt['stages'].append(stage)
                receipt['active_stage'] = name
                publish()
                started = time.monotonic()
                try:
                    with log.open('x') as stream:
                        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                        stage['pid'] = child.pid
                        publish()
                        next_snapshot = 0
                        while child.poll() is None:
                            elapsed = time.monotonic()-started
                            require(receipt[budget_key]+elapsed <= budget, 'Cumulative stage wall limit exceeded')
                            if time.monotonic() >= next_snapshot:
                                disk = disk_snapshot(resource)
                                receipt['last_disk_check'] = disk
                                with (RUN/'resources.jsonl').open('a') as resources:
                                    resources.write(json.dumps(dict(utc=utc(), stage=name, **disk, **gpu_snapshot(resource['gpu_uuid'])))+'\n')
                                require(disk['sufficient'], 'Runtime disk floor reached')
                                next_snapshot = time.monotonic()+30
                            time.sleep(2)
                        require(child.returncode == 0, 'Stage failed without automatic retry: '+name)
                        require(receipt[budget_key]+time.monotonic()-started <= budget, 'Cumulative stage wall limit exceeded')
                    stage['status'] = 'COMPLETE'
                except BaseException:
                    stop_owned_child()
                    stage['status'] = 'FAILED'
                    raise
                finally:
                    stage.update(elapsed_seconds=time.monotonic()-started, finished_utc=utc(),
                                 exit_code=child.returncode if child is not None else None)
                    receipt[budget_key] += stage['elapsed_seconds']
                    publish()
            evaluation = read(OUT/'evaluation_receipt.json')
            require(evaluation['status'] == 'FIFTEEN_CLASSES_EVALUATED', 'Full matrix evaluation receipt missing')
            receipt.update(status='BASELINE_MATRIX_EVALUATED', verification_status='VERIFIED', finished_utc=utc(),
                           evaluation_receipt_sha256=sha(OUT/'evaluation_receipt.json'),
                           report_readiness='Independent result audit, pixel oracle, isolated efficiency and qualitative checks remain separate; not report-ready')
        except BaseException as exc:
            stop_owned_child()
            receipt.update(status='STOPPED_ON_ERROR', verification_status='BLOCKED', finished_utc=utc(),
                           error_type=type(exc).__name__, error=str(exc))
            raise
        finally:
            publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', action='store_true', help='CPU hashes/metadata only; no model imports, test payloads or GPU calls')
    parser.add_argument('--output', type=Path, help='Optional new path for CPU preflight receipt')
    args = parser.parse_args()
    if args.preflight:
        result = preflight()
        if args.output is not None:
            require(not args.output.exists(), 'Refuse preflight receipt overwrite')
            save(args.output, result)
        print(json.dumps(result, ensure_ascii=False))
        if result['status'] != 'PASS_CPU_PREFLIGHT':
            raise SystemExit(2)
        return
    require(args.output is None, '--output is only for CPU preflight')
    execute()


if __name__ == '__main__':
    main()
