"""Shared efficiency amendment using the byte-pinned isolated prediction engine.

No training, threshold fitting or new accuracy evaluation. Default: CPU preflight.
Each existing group measures the same eight images in three successive passes.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ENGINE_SHA = '9a60deea96b124d7c0b151a8dd9c8bf46916c316fa906435cb79cc707aa4b1d7'
GPU_UUID = 'GPU-33996de9-eec4-e94b-5ce9-97e14150f401'
STAGES = [('template', 'common448'), ('template_noalign', 'common448'),
          ('ae', 'common448'), ('ad', 'common448'), ('ad', 'native_ad448'),
          ('ac', 'common448'), ('ac', 'native_ac518')]
FORWARD_LIMIT = 7890


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(4 * 1024 ** 2), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def selected_samples(manifest):
    return {c: [s['test'][i * (len(s['test']) - 1) // 7] for i in range(8)]
            for c, s in sorted(manifest['classes'].items())}


def load_engine(path):
    if sha(path) != ENGINE_SHA:
        raise ValueError('FROZEN_ENGINE_CHANGED')
    spec = importlib.util.spec_from_file_location('mvtec_frozen_efficiency', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resource_snapshot():
    def query(kind, columns):
        return subprocess.check_output([
            'nvidia-smi', '-i', GPU_UUID, '--query-' + kind + '=' + columns,
            '--format=csv,noheader,nounits'], text=True).strip()
    import csv
    processes = []
    for row in csv.reader(query('compute-apps', 'pid,process_name,used_gpu_memory').splitlines()):
        if len(row) == 3:
            processes.append(dict(pid=int(row[0]), name=row[1].strip(),
                                  used_memory_mib=int(row[2]) if row[2].strip().isdigit() else None))
    gpu = query('gpu', 'name,uuid,driver_version,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.sm')
    return dict(observed_unix=time.time(), processes=processes,
                other_compute_processes=[p for p in processes if p['pid'] != os.getpid()],
                gpu_columns='name,uuid,driver_version,total_mib,used_mib,free_mib,utilization_percent,power_w,sm_clock_mhz',
                gpu_csv=gpu)


def measurement_record(value, wrapper_sha):
    """Correct the frozen engine's isolated/8-image labels for this amendment."""
    value.update(measurement_mode='shared', isolated=False,
                 shared_runner_sha256=wrapper_sha, frozen_engine_sha256=ENGINE_SHA,
                 repetitions=3, unique_images_per_class_config=8,
                 images_per_class_config=24, warmup_images=2,
                 memory='torch max_memory_allocated for this process including bank/model; excludes CUDA context and other processes')
    for group in value['results']:
        assert len(group['samples']) == 24
        for i, row in enumerate(group['samples']):
            row['repetition'] = i // 8
            row['sample_index'] = i % 8
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--run', action='store_true')
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError('SHARED_OUTPUT_MUST_BE_OUTSIDE_FROZEN_ROOT')
    out.mkdir(parents=True, exist_ok=False)
    amendment = read(args.protocol)
    wrapper_sha = sha(__file__)
    assert amendment['runner_sha256'] == wrapper_sha
    assert amendment['measurement_mode'] == 'shared'
    assert amendment['model_forward_limit'] == FORWARD_LIMIT
    engine = load_engine(Path(__file__).with_name('benchmark_isolated.py'))
    p = read(root / 'research/course/mvtec_ad_baselines/protocol.json')
    m = read(root / 'research/course/mvtec_ad_v1/manifest.json')
    ident = read(root / 'runs/course_p1p2_mvtec_ad_v1/run_identity.json')
    checked = 0
    for rel, expected in ident['input_code_weight_sha256'].items():
        if not rel.startswith('official_source_tree/'):
            assert sha(root / rel) == expected, rel
            checked += 1
    for name, source in read(root / 'research/course/source_snapshots.json').items():
        for rel, expected in source['files'].items():
            assert sha(root / 'third_party' / name / rel) == expected
            checked += 1
    assert p['resources']['gpu_uuid'] == GPU_UUID
    assert sha(root / 'research/course/mvtec_ad_baselines/protocol.json') == amendment['model_protocol_sha256']
    assert sha(root / 'research/course/mvtec_ad_v1/manifest.json') == amendment['manifest_sha256']
    samples = selected_samples(m)
    assert samples == amendment['samples']
    assert len(samples) == 15 and all(len(set(v)) == 8 for v in samples.values())
    snap = resource_snapshot()
    save(out / 'preflight.json', dict(status='READY_SHARED_NOT_RUN', pinned_files_checked=checked,
         model_imported=False, model_forwards=0, resources=snap, protocol_sha256=sha(args.protocol)))
    if not args.run:
        print('READY_SHARED_NOT_RUN', flush=True)
        return
    # Set resource scope before any CUDA/model import. No other process is signalled.
    os.environ.update(CUDA_VISIBLE_DEVICES=GPU_UUID, XFORMERS_DISABLED='1',
                      OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='4')
    sys.path.insert(0, str(root))
    import cv2
    import numpy as np
    import torch
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    from torch.nn import functional as F
    from torchvision.transforms import functional as TF
    from research.course.mvtec_ad_baselines import common, models
    from research.course.operating import operating_mask
    engine.__dict__.update(cv2=cv2, np=np, torch=torch, Image=Image, gaussian_filter=gaussian_filter,
                           F=F, TF=TF, operating_mask=operating_mask)
    for name in ('DATA', 'RUN', 'PROTOCOL', 'MANIFEST', 'protocol', 'config_id', 'verified_image_path'):
        setattr(engine, name, getattr(common, name))
    for name in ('rgb', 'top_score', 'load_dino', 'load_ac', 'ConvAE', 'align_template'):
        setattr(engine, name, getattr(models, name))
    engine.ROOT, engine.BENCH = root, out
    engine.DEADLINE, engine.FORWARDS = time.monotonic() + 2700, 0
    engine.FREEZE = read(common.RUN / 'score_freeze.json')
    engine.PLAN = dict(samples={c: ids * 3 for c, ids in samples.items()}, stages=STAGES)
    engine.resource_snapshot = resource_snapshot

    def shared_checkpoint():
        engine.budget_guard()
        # Interference is recorded, not a reason to relabel/stop ordinary shared work.
        import shutil
        if shutil.disk_usage(out).free < 20 * 1024 ** 3:
            raise RuntimeError('SHARED_MINIMUM_FREE_DISK')

    def count_forward():
        engine.budget_guard()
        engine.FORWARDS += 1
        if engine.FORWARDS > FORWARD_LIMIT:
            raise RuntimeError('SHARED_FORWARD_LIMIT')

    def save_measurement(path, value):
        save(path, measurement_record(value, wrapper_sha))

    engine.require_idle, engine.count_forward, engine.save = shared_checkpoint, count_forward, save_measurement
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(min(.15, 6 * 1024 ** 3 / torch.cuda.get_device_properties(0).total_memory), 0)
    stop = threading.Event()
    errors = []

    def monitor():
        with (out / 'resources.jsonl').open('w') as stream:
            while not stop.is_set():
                try:
                    stream.write(json.dumps(resource_snapshot()) + '\n')
                    stream.flush()
                except Exception as exc:
                    errors.append(repr(exc))
                stop.wait(2)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    started = time.monotonic()
    try:
        for method, track in STAGES:
            shared_checkpoint()
            engine.main(method, track)
            torch.cuda.empty_cache()
        assert engine.FORWARDS == FORWARD_LIMIT
        if errors:
            raise RuntimeError('RESOURCE_MONITOR_FAILED: ' + repr(errors))
        save(out / 'execution.json', dict(status='COMPLETE', measurement_mode='shared', isolated=False,
             model_forwards=engine.FORWARDS, elapsed_seconds=time.monotonic() - started,
             protocol_sha256=sha(args.protocol), runner_sha256=wrapper_sha,
             frozen_engine_sha256=ENGINE_SHA, final_resources=resource_snapshot()))
    except BaseException as exc:
        save(out / 'execution.json', dict(status='STOPPED_ON_ERROR', measurement_mode='shared',
             model_forwards=engine.FORWARDS, elapsed_seconds=time.monotonic() - started,
             error=repr(exc), automatic_retry=False))
        raise
    finally:
        stop.set()
        watcher.join(timeout=5)


if __name__ == '__main__':
    main()
