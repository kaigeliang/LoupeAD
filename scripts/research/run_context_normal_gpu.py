"""Qualify and run only the normal-library ContextNormal fit on CUDA.

The CPU runner/core and original scientific protocol remain unchanged. CUDA has
its own sealed execution, source hashes, qualification receipt and resource caps.
No encoder, test feature reader, GT or prediction stage is exposed here.
"""
import os
_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
import run_context_normal as r
if _visible is None:
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
else:
    os.environ['CUDA_VISIBLE_DEVICES'] = _visible
import argparse
import gc
import json
from pathlib import Path
import resource
import signal
import subprocess
import time
import numpy as np
import context_normal_gpu as gpu


class Guard:
    def __init__(self, execution):
        import torch
        self.torch, self.execution = torch, execution
        self.start, self.samples = time.monotonic(), []
        r.require(execution['max_wall_seconds'] > 0 and execution['max_rss_bytes'] > 0
                  and execution['max_gpu_reserved_bytes'] > 0, 'positive resource caps')
        r.require(torch.cuda.is_available(), 'CUDA unavailable')
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(0)
        r.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'explicit physical GPU0 binding required')
        uuid = subprocess.check_output(['nvidia-smi', '--id=0', '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
        self.runtime = dict(torch=torch.__version__, cuda=torch.version.cuda, numpy=np.__version__,
                            gpu= torch.cuda.get_device_name(0), gpu_uuid=uuid,
                            tf32=False, cpu_blas_threads=1)
        r.require(self.runtime == execution['runtime'], 'CUDA runtime/device identity mismatch')
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.9, execution['max_gpu_reserved_bytes'] / total))
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('wall cap')))
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(InterruptedError('termination requested')))
        signal.alarm(execution['max_wall_seconds'])
        self.check()

    def check(self):
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        reserved = self.torch.cuda.max_memory_reserved()
        r.require(rss <= self.execution['max_rss_bytes'], 'RSS cap exceeded')
        r.require(reserved <= self.execution['max_gpu_reserved_bytes'], 'CUDA allocator cap exceeded')
        r.require(time.monotonic() - self.start <= self.execution['max_wall_seconds'], 'wall cap exceeded')
        self.samples.append(dict(peak_rss_bytes=rss, peak_gpu_reserved_bytes=reserved,
            peak_gpu_allocated_bytes=self.torch.cuda.max_memory_allocated(),
            threads=len(list(Path('/proc/self/task').iterdir()))))


def subset(batch, ix):
    return r.core.TokenBatch(batch.cells[ix], batch.context[ix], batch.center[ix], batch.valid[ix],
                            [batch.reasons[i] for i in ix], batch.center_valid[ix])


def progress(out, **row):
    row['time_unix'] = time.time()
    with (out / 'progress.jsonl').open('a') as f:
        f.write(json.dumps(row, allow_nan=False) + '\n')
    print(json.dumps(row), flush=True)


def qualify(p, m, features, out, guard):
    perms, records = r.permutations_for(m), []
    for cls in r.CLASSES:
        begin = time.monotonic()
        donors = r.donors_for(cls, m, features, perms, guard)
        bank = gpu.CudaBank(donors)
        build_seconds = time.monotonic() - begin
        query = donors[0]
        # Spatially distributed fixed probes, plus one full-query image for cost.
        for count in ([32, 3136] if cls == r.CLASSES[0] else [32]):
            batch = subset(query.tokens, np.linspace(0, 3135, count, dtype=int))
            t = time.monotonic(); matches = bank.search(batch, query.group_id)
            gpu_seconds = time.monotonic() - t
            rows = []
            for arm in r.ARMS[1:]:
                guard.check()
                t = time.monotonic()
                cpu = r.mode_result(batch, donors, arm, query.group_id)
                cpu_seconds = time.monotonic() - t
                check = gpu.compare(cpu, matches[arm])
                a = r.fit_pair_quantiles(cpu, arm == 'CenterNormal')
                b = r.fit_pair_quantiles(matches[arm], arm == 'CenterNormal')
                r.require(a.keys() == b.keys() and all(a[k] == b[k] if a[k] is None or isinstance(a[k], int)
                          else abs(a[k] - b[k]) <= gpu.ATOL for k in a), 'parity image quantile')
                rows.append(dict(arm=arm, cpu_seconds=cpu_seconds, cpu_quantiles=a, gpu_quantiles=b, **check))
            row = dict(class_name=cls, image_id=query.image_id, queries=count, build_seconds=build_seconds,
                       gpu_seconds=gpu_seconds, comparisons=rows, counters=dict(bank.stats))
            records.append(row); progress(out, **row)
        del bank, donors, matches, cpu
        gc.collect(); guard.torch.cuda.empty_cache()
    r.write(out/'parity.json', dict(status='PASS', atol=gpu.ATOL, records=records,
        scope='six first-sorted normal images; 32 spatial probes each plus candle all 3136 queries; three arms',
        guarantee='sample identity parity and floating tolerance, not universal bitwise identity'))


def fit(p, m, features, out, guard):
    perms, result = r.permutations_for(m), {}
    for cls in r.CLASSES:
        donors = r.donors_for(cls, m, features, perms, guard)
        bank = gpu.CudaBank(donors)
        per_image = []
        for query in donors:
            guard.check(); start = time.monotonic()
            matches = bank.search(query.tokens, query.group_id)
            eligible = [d for d in donors if d.group_id != query.group_id]
            row = dict(image_id=query.image_id, exclusion_group=query.group_id,
                donor_images=len(eligible), donor_groups=len({d.group_id for d in eligible}),
                arms={arm: r.fit_pair_quantiles(matches[arm], arm == 'CenterNormal') for arm in r.ARMS[1:]})
            r.require(row['donor_groups'] >= 2, 'fewer than two fit donor groups')
            per_image.append(row)
            progress(out, class_name=cls, image_id=query.image_id, completed_images=len(per_image),
                     seconds=time.monotonic()-start, counters=dict(bank.stats))
        result[cls] = dict(per_image=per_image, arms={arm: {
            't_ctr': r.q95([row['arms'][arm]['t_ctr'] for row in per_image]),
            't_ctx': None if arm == 'CenterNormal' else r.q95([row['arms'][arm]['t_ctx'] for row in per_image])}
            for arm in r.ARMS[1:]})
        r.write(out/(cls+'_fit.json'), result[cls])
        del bank, donors, matches
        gc.collect(); guard.torch.cuda.empty_cache()
    r.write(out/'thresholds.json', result)
    r.write(out/'permutations.json', {c: {i: v.tolist() for (cl, i), v in perms.items() if cl == c} for c in r.CLASSES})


def authenticate(execution, stage, protocol_sha):
    r.require(execution.get('schema') == 'context-normal-cuda-execution-v1'
              and execution.get('authorized') is True and execution.get('stage') == stage
              and execution.get('protocol_sha256') == protocol_sha
              and execution.get('device') == 'cuda:0', 'unauthorized CUDA execution')
    expected = {'context_normal_gpu.py', 'run_context_normal_gpu.py'}
    r.require(set(execution.get('source_sha256', {})) == expected, 'CUDA source set changed')
    for name, digest in execution['source_sha256'].items():
        r.require(r.sha(Path(__file__).with_name(name)) == digest, 'CUDA source hash mismatch')
    if stage == 'fit':
        pin = execution['qualification_receipt']
        path = Path(pin['path'])
        r.require(r.sha(path) == pin['sha256'], 'qualification receipt hash')
        q = r.read(path)
        r.require(q['status'] == 'CUDA_QUALIFICATION_PASS' and q['protocol_sha256'] == protocol_sha
                  and q['source_sha256'] == execution['source_sha256']
                  and q['runtime'] == execution['runtime'], 'qualification lineage')
        for name, digest in q['artifacts'].items():
            r.require(r.sha(r.safe_file(path.parent, name)) == digest, 'qualification artifact hash')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=['qualify', 'fit'], required=True)
    for name in ['protocol', 'protocol-sha256', 'baseline-root', 'normal-bundle', 'execution', 'execution-sha256', 'output']:
        ap.add_argument('--'+name, required=True)
    args = ap.parse_args()
    p = r.load_protocol(args.protocol, args.protocol_sha256)
    r.require(r.sha(args.execution) == args.execution_sha256, 'execution hash mismatch')
    execution = r.read(args.execution)
    authenticate(execution, args.stage, args.protocol_sha256)
    m = r.metadata(p, Path(args.baseline_root))
    features = r.Features(args.normal_bundle, p, m)
    out = Path(args.output).resolve()
    r.require(not out.exists(), 'refuse overwrite')
    r.require(not any(out.is_relative_to(Path(v).resolve()) for v in
                     [args.baseline_root, Path(args.normal_bundle).parent]), 'output inside immutable inputs')
    out.mkdir(parents=True)
    (out/'execution.json').write_bytes(Path(args.execution).read_bytes())
    r.require(r.sha(out/'execution.json') == args.execution_sha256, 'execution changed')
    guard = None
    try:
        guard = Guard(execution)
        (qualify if args.stage == 'qualify' else fit)(p, m, features, out, guard)
        guard.check()
        r.write(out/'receipt.json', dict(status='CUDA_QUALIFICATION_PASS' if args.stage == 'qualify' else 'FIT_COMPLETE_NOT_EVALUATED',
            backend='cuda-fp32-exhaustive-cpu-near-tie-replay', protocol_sha256=args.protocol_sha256,
            source_sha256=execution['source_sha256'], feature_sha256=features.verified,
            artifacts={f.name: r.sha(f) for f in out.iterdir() if f.is_file()},
            actual_resources=guard.samples, seconds=time.monotonic()-guard.start, source_groups=features.groups,
            runtime=guard.runtime,
            new_encoder_forwards=0, test_features_read=False, GT_read=False))
        signal.alarm(0)
    except BaseException as e:
        r.write(out/'failure.json', dict(status='FAILED_NOT_COMPLETE', error=type(e).__name__, message=str(e),
            seconds=None if guard is None else time.monotonic()-guard.start, partial_outputs_preserved=True))
        raise


if __name__ == '__main__':
    main()
