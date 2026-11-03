"""Frozen feature-only screening of guarded progressive binary decisions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import numpy as np
import torch
import faiss
from progressive_decision import GroupBank, exhaustive, topmean


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)


def run(protocol_path, output):
    p = read(protocol_path)
    assert p['status'] == 'FROZEN'
    assert output.resolve() == Path(p['run_root']).resolve(), 'RUN_ROOT_MISMATCH'
    assert not (output / 'screen.json').exists()
    for name, expected in p['code_sha256'].items():
        assert sha(Path(__file__).parent / name) == expected, name
    source = Path(p['source_run'])
    checked = {}

    def verify(path, expected):
        if str(path) not in checked:
            actual = sha(path)
            assert actual == expected, str(path)
            checked[str(path)] = actual

    for name, expected in p['parent_hashes'].items():
        verify(source / name, expected)
    records = read(source / 'predictions/manifest.json')
    feature_hashes = {r['file']: r['sha256'] for r in read(source / 'feature_manifest.json')}
    banks = read(source / 'bank_manifest.json')
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    device = 'cuda:0'
    assert torch.cuda.is_available()
    output.mkdir(exist_ok=True)
    (output / 'traces').mkdir()
    all_rows, builds, calibrations = [], [], []
    arms = ['full_batched', 'faiss_cpu', 'approx_one_group', 'upper_only', 'uniform', 'guided']

    def budget():
        assert time.monotonic() - start < p['screen']['seconds'], 'WALL_BUDGET'
        assert torch.cuda.max_memory_allocated() < p['screen']['gpu_bytes'], 'MEMORY_BUDGET'

    def load_prediction(r):
        path = source / 'predictions' / r['file']
        verify(path, r['sha256'])
        with np.load(path) as z:
            return {k: z[k].copy() for k in ('keep', 'grid_hw', 'grid_scores', 'image_scores')}

    for cls in p['classes']:
        bankrow = next(r for r in banks if r['class_name'] == cls and r['seed'] == p['seed'])
        verify(source / bankrow['file'], bankrow['sha256'])
        with np.load(source / bankrow['file']) as z:
            bank_cpu = z['deep'].copy()
        assert bank_cpu.dtype == np.float32 and np.isfinite(bank_cpu).all()
        calibration = sorted((r for r in records if r['class_name'] == cls and
                              r['seed'] == p['seed'] and r['role'] == 'cal'), key=lambda r: r['image'])
        assert len(calibration) == 20 and all(r['label'] == 0 for r in calibration)
        cal_scores = [float(load_prediction(r)['image_scores'][0]) for r in calibration]
        threshold = float(np.quantile(cal_scores, .95, method='linear'))
        calibrations.append(dict(class_name=cls, threshold=threshold,
                                 images=[r['image'] for r in calibration], scores=cal_scores))
        torch.cuda.synchronize()
        ts = time.monotonic()
        kmeans = faiss.Kmeans(bank_cpu.shape[1], p['groups'], niter=p['kmeans_iterations'],
                             nredo=1, seed=p['kmeans_seed'], gpu=False, verbose=False)
        rng = np.random.default_rng(p['kmeans_seed'])
        train_indices = np.sort(rng.choice(len(bank_cpu), min(p['kmeans_train_rows'], len(bank_cpu)), replace=False))
        kmeans.train(bank_cpu[train_indices])
        assignment = kmeans.index.search(bank_cpu, 1)[1][:, 0]
        # Drop empty clusters deterministically without changing membership.
        occupied, assignment = np.unique(assignment, return_inverse=True)
        centers = kmeans.centroids[occupied].astype(np.float64)
        bank = torch.from_numpy(bank_cpu).to(device)
        groups = GroupBank(bank, torch.from_numpy(centers).to(device),
                           torch.from_numpy(assignment).to(device), p['distance_guard'])
        flat = faiss.IndexFlatL2(bank_cpu.shape[1]); flat.add(bank_cpu)
        torch.cuda.synchronize()
        index_seconds = time.monotonic() - ts
        index_file = f'{cls}_index.npz'
        np.savez_compressed(output / index_file, centers=centers, assignment=assignment,
                            radii=groups.radii.cpu().numpy(), train_indices=train_indices)
        builds.append(dict(class_name=cls, bank_rows=len(bank), groups=len(occupied), seconds=index_seconds,
                           persistent_gpu_bytes=torch.cuda.memory_allocated(), file=index_file,
                           sha256=sha(output / index_file)))
        selected = [next(r for r in records if r['image'] == image and r['seed'] == p['seed'])
                    for image in p['query_images'][cls]]
        for image_number, row in enumerate(selected):
            budget()
            pred = load_prediction(row)
            verify(source / row['feature_file'], feature_hashes[row['feature_file']])
            with np.load(source / row['feature_file']) as z:
                query_cpu = z['deep'][pred['keep']].copy()
            assert np.isfinite(query_cpu).all()
            assert np.linalg.norm(query_cpu.astype(np.float64), axis=1).max() <= 1.001
            query = torch.from_numpy(query_cpu).to(device)
            grid_count = int(np.prod(pred['grid_hw']))
            official = pred['grid_scores'][0].ravel()[pred['keep']]
            official_score = float(pred['image_scores'][0])
            target_alarm = official_score > threshold
            # Full original CPU FAISS, with unchanged full-image batching/order.
            fresh = flat.search(query_cpu, 1)[0][:, 0] / 2
            assert np.max(np.abs(fresh - official)) <= 2e-5
            k = max(1, int(grid_count * .01))
            assert (float(np.sort(np.r_[fresh, np.zeros(k)])[-k:].mean()) > threshold) == target_alarm

            def fallback(q, n, t):
                values = exhaustive(q, bank)
                score = float(topmean(values.double(), n))
                if abs(score - t) <= 2 * p['distance_guard']:
                    values = flat.search(query_cpu, 1)[0][:, 0] / 2
                    score = float(np.sort(np.r_[values, np.zeros(max(1, int(n * .01)))])[-max(1, int(n * .01)):].mean())
                return score > t

            def invoke(arm, capture=False):
                if arm == 'full_batched':
                    return dict(alarm=fallback(query, grid_count, threshold), early=False, fallback=True,
                                pairs=len(query) * len(bank), history=[], bounds=[])
                if arm == 'faiss_cpu':
                    values = flat.search(query_cpu, 1)[0][:, 0] / 2
                    k = max(1, int(grid_count * .01))
                    score = float(np.sort(np.r_[values, np.zeros(k)])[-k:].mean())
                    return dict(alarm=score > threshold, early=False, fallback=True,
                                pairs=len(query) * len(bank), history=[], bounds=[])
                return groups.decide(query, grid_count, threshold, arm,
                                     p['rounds'], p['patch_batch'], fallback, capture)

            # Separate untimed numerical audit, including every stage's intervals.
            trace = dict(official=official, keep=pred['keep'], grid_hw=pred['grid_hw'], threshold=np.array(threshold))
            diagnostics = {}
            for arm in arms:
                result = invoke(arm, capture=True)
                if arm != 'approx_one_group':
                    assert result['alarm'] == target_alarm, (row['image'], arm, 'DECISION_MISMATCH')
                    for b in result['bounds']:
                        assert np.all(b[0] <= official) and np.all(official <= b[1]), (row['image'], arm, 'INVALID_INTERVAL')
                if result['bounds']:
                    trace[arm] = np.stack(result['bounds'])
                diagnostics[arm] = {k: v for k, v in result.items() if k != 'bounds'}
            trace_file = f'traces/{cls}_{image_number:02d}.npz'
            np.savez_compressed(output / trace_file, **trace)
            # Rotation reduces fixed-order warm-cache/clock effects; no transfers
            # or saved-trace copies in timed retrieval. Each arm receives warmup.
            timings = {arm: [] for arm in arms}
            peaks = {arm: [] for arm in arms}
            for repeat in range(p['repeats']):
                order = arms[(image_number + repeat) % len(arms):] + arms[:(image_number + repeat) % len(arms)]
                for arm in order:
                    budget()
                    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
                    ts = time.monotonic()
                    result = invoke(arm)
                    torch.cuda.synchronize()
                    timings[arm].append(time.monotonic() - ts)
                    peaks[arm].append(torch.cuda.max_memory_allocated())
                    if arm != 'approx_one_group':
                        assert result['alarm'] == target_alarm
            result_row = dict(image=row['image'], class_name=cls, label=row['label'], seed=p['seed'],
                              grid_count=grid_count, kept_count=len(query), bank_rows=len(bank),
                              official_score=official_score, official_alarm=target_alarm, threshold=threshold,
                              trace_file=trace_file, trace_sha256=sha(output / trace_file),
                              diagnostics=diagnostics, timings=timings, peaks=peaks)
            all_rows.append(result_row)
            with (output / 'screen_records.jsonl').open('a') as f:
                f.write(json.dumps(result_row, allow_nan=False) + '\n'); f.flush()
            print(json.dumps(dict(class_name=cls, image=image_number + 1, total=len(selected),
                                  guided_early=diagnostics['guided']['early'])), flush=True)
        del groups, bank, query, flat
        torch.cuda.empty_cache()
    summary = {}
    for arm in arms:
        summary[arm] = {}
        for label_name, label in [('all', None), ('normal', 0), ('anomaly', 1)]:
            subset = [r for r in all_rows if label is None or r['label'] == label]
            times = [t for r in subset for t in r['timings'][arm]]
            summary[arm][label_name] = dict(images=len(subset), calls=len(times), mean_ms=float(np.mean(times) * 1000),
                p50_ms=float(np.median(times) * 1000),
                p95_ms=float(np.quantile(times, .95) * 1000),
                early=sum(r['diagnostics'][arm]['early'] for r in subset),
                disagreements=sum(r['diagnostics'][arm]['alarm'] != r['official_alarm'] for r in subset),
                fp=sum(r['label'] == 0 and r['diagnostics'][arm]['alarm'] for r in subset),
                fn=sum(r['label'] == 1 and not r['diagnostics'][arm]['alarm'] for r in subset),
                pair_fraction=float(np.mean([r['diagnostics'][arm]['pairs'] / (r['kept_count'] * r['bank_rows']) for r in subset])))
    for path, expected in checked.items():
        assert sha(path) == expected, ('INPUT_CHANGED', path)
    save(output / 'input_verification.json', dict(status='PASS', files=checked, masks_decoded=0))
    save(output / 'screen.json', dict(status='COMPLETE', protocol_sha256=sha(protocol_path),
        code_sha256=p['code_sha256'], summary=summary, records=all_rows, builds=builds, calibrations=calibrations,
        seconds=time.monotonic() - start, encoder_forwards=0, gpu=torch.cuda.get_device_name(0),
        torch=str(torch.__version__), faiss=faiss.__version__, tf32=False,
        faiss_blas_threshold=getattr(faiss.cvar, 'distance_compute_blas_threshold', None), shared=True,
        output_contract='binary decision only; no score/AUROC/map equivalence claim',
        guarantee='conditional FP32 error model + cohort interval audit; not formally verified CUDA'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    try:
        with torch.inference_mode():
            run(args.protocol, args.run)
    except Exception as exc:
        args.run.mkdir(exist_ok=True)
        save(args.run / 'screen_failure.json', dict(error=repr(exc), traceback=traceback.format_exc()))
        raise
