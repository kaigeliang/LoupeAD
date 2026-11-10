"""B1 CPU pre-GT distances. Input identity and L12 replay must pass before seal."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[k] = '6'
import hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
from scripts.crop_fusion import core
MANIFEST = Path('/data/disk1/home/kgliang033/runs/cross_layer_evidence_audit_full_20261110/attempt01/layer_feature_manifest.json')
RIA = Path('/data/disk1/home/kgliang033/runs/reference_influence_audit_v1_20261109/attempt02')
A4 = MANIFEST.parent
LAYERS = (3, 6, 9, 12)

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def dump(p, v):
    Path(p).write_text(json.dumps(v, indent=2, allow_nan=False) + '\n')

def check_features(a, grid):
    if not (a.dtype == np.float32 and a.shape == (int(np.prod(grid)), 384) and np.isfinite(a).all()):
        raise RuntimeError('B1 invariant failed at line 23')
    if not np.all(np.linalg.norm(a, axis=1) > 0):
        raise RuntimeError('B1 invariant failed at line 24')

def main(out, contract_path):
    out = Path(out)
    contract_path = Path(contract_path)
    contract_hash = sha(contract_path)
    c = read(contract_path)
    start = time.monotonic()
    if c.get('status') != 'B1_CPU_PREDICTION_EXECUTION_CONTRACT' or c.get('execution_permitted') is not True or not (0 < c.get('wall_seconds_max',0) <= 7200 and 0 < c.get('ram_bytes_max',0) <= 4294967296 and 0 < c.get('output_bytes_max',0) <= 1073741824) or c.get('layers') != [3,6,9,12]:
        raise RuntimeError('Invalid authorization, scope or budget')
    output_bytes = 0
    def guard():
        if time.monotonic()-start >= c['wall_seconds_max'] or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 >= c['ram_bytes_max'] or output_bytes >= c['output_bytes_max']:
            raise RuntimeError('B1 budget exceeded')
    guard()
    if not (str(out) == c['output_path'] and sha(A4 / 'extraction_seal.json') == c['a4_seal_sha256']):
        raise RuntimeError('B1 invariant failed at line 28')
    seal = read(A4 / 'extraction_seal.json')
    ledger = read(A4 / 'ledger.json')
    if not (sha(A4 / 'ledger.json') == seal['ledger_sha256'] and sha(MANIFEST) == seal['feature_manifest_sha256']):
        raise RuntimeError('B1 invariant failed at line 30')
    if not (ledger['identity'] == seal['contract_sha256'] and len(ledger['rows']) == 583 and all((r['status'] == 'COMMITTED' for r in ledger['rows']))):
        raise RuntimeError('B1 invariant failed at line 31')
    if not (c['execution_permitted'] and c['manifest_sha256'] == sha(MANIFEST)):
        raise RuntimeError('B1 invariant failed at line 32')
    if not (c['ria_prediction_sha256'] == sha(RIA / 'predictions.json') and c['ria_seal_sha256'] == sha(RIA / 'seal.json')):
        raise RuntimeError('B1 invariant failed at line 33')
    if not (c['scorer_sha256'] == sha(__file__) and c['core_sha256'] == sha(Path(core.__file__))):
        raise RuntimeError('B1 invariant failed at line 34')
    oldseal = read(RIA / 'seal.json')
    if not oldseal['status'] == 'PREDICTIONS_SEALED':
        raise RuntimeError('B1 invariant failed at line 35')
    for n, h in oldseal['files'].items():
        if not sha(RIA / n) == h:
            raise RuntimeError('B1 invariant failed at line 36')
    manifest = read(MANIFEST)['records']
    if not len(manifest) == 587:
        raise RuntimeError('B1 invariant failed at line 37')
    keys = [x['view']['key'] for x in manifest]
    if not len(set(keys)) == 587:
        raise RuntimeError('B1 invariant failed at line 38')
    new = {x['view']['key']: x['feature_sha256'] for x in manifest if x['origin'] == 'full_extraction'}
    smoke = {x['view']['key']: x['feature_sha256'] for x in manifest if x['origin'] == 'a2_smoke'}
    if not (len(new) == 583 and len(smoke) == 4 and (new == {r['key']: r['sha256'] for r in ledger['rows']}) and (smoke == {r['key']: r['sha256'] for r in seal['reused_smoke']})):
        raise RuntimeError('B1 invariant failed at line 41')
    if not (set(ledger['allowed']) == set(new) and (not set(new) & set(smoke))):
        raise RuntimeError('B1 invariant failed at line 42')
    old = {(x['dataset'], x['image']): x for x in read(RIA / 'predictions.json') if x['role'] == 'test'}
    if not len(old) == 379:
        raise RuntimeError('B1 invariant failed at line 43')
    if not {(x['view']['dataset'], x['view']['image']) for x in manifest if x['view']['role'] == 'test'} == set(old):
        raise RuntimeError('B1 invariant failed at line 44')
    if not all((x['view']['class_name'] == old[x['view']['dataset'], x['view']['image']]['class_name'] for x in manifest if x['view']['role'] == 'test')):
        raise RuntimeError('B1 invariant failed at line 45')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'maps').mkdir()
    records = []
    maxerr = 0.0
    output_bytes = 0
    classes = sorted(set(((x['view']['dataset'], x['view']['class_name']) for x in manifest)))
    if not len(classes) == 4:
        raise RuntimeError('B1 invariant failed at line 48')
    for dataset, cl in classes:
        refs = sorted((x for x in manifest if x['view']['role'] == 'reference' and (x['view']['dataset'], x['view']['class_name']) == (dataset, cl)), key=lambda x: (x['view']['image'], x['view']['angle']))
        if not (len(refs) == 32 and len(set((x['view']['image'] for x in refs))) == 4):
            raise RuntimeError('B1 invariant failed at line 51')
        for image in {x['view']['image'] for x in refs}:
            if not sorted((x['view']['angle'] for x in refs if x['view']['image'] == image)) == list(range(0, 360, 45)):
                raise RuntimeError('B1 invariant failed at line 52')
        banks = {l: [] for l in LAYERS}
        for x in refs:
            guard()
            if not sha(x['path']) == x['feature_sha256']:
                raise RuntimeError('B1 invariant failed at line 55')
            with np.load(x['path'], allow_pickle=False) as z:
                for l in LAYERS:
                    a = z['L' + str(l)].copy()
                    check_features(a, x['view']['grid'])
                    banks[l].append(a)
        guard()
        idx = {l: core.bank(banks[l]) for l in LAYERS}
        guard()
        del banks
        queries = [x for x in manifest if x['view']['role'] == 'test' and (x['view']['dataset'], x['view']['class_name']) == (dataset, cl)]
        for x in queries:
            if not (time.monotonic() - start < c['wall_seconds_max'] and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 < c['ram_bytes_max']):
                raise RuntimeError('B1 invariant failed at line 62')
            guard()
            v = x['view']
            orig = old[dataset, v['image']]
            if not (sha(RIA / orig['map']) == orig['map_sha256'] and sha(x['path']) == x['feature_sha256']):
                raise RuntimeError('B1 invariant failed at line 63')
            with np.load(RIA / orig['map'], allow_pickle=False) as z:
                keep = z['keep'].copy()
                baseline = z['full'].copy()
            with np.load(x['path'], allow_pickle=False) as z:
                if not (list(z['grid']) == v['grid'] and str(z['input_sha256']) == v['input_sha256']):
                    raise RuntimeError('B1 invariant failed at line 66')
                ds = {}
                for l in LAYERS:
                    a = z[f'L{l}']
                    check_features(a, v['grid'])
                    ds[f'L{l}'] = core.distances(idx[l], a, tuple(v['grid']), keep)
            err = float(np.max(np.abs(ds['L12'] - baseline)))
            maxerr = max(maxerr, err)
            if not err == 0.0:
                raise RuntimeError('B1 invariant failed at line 70')
            score_err = abs(core.top1(ds['L12']) - orig['scores'][0])
            if not score_err == 0.0:
                raise RuntimeError('B1 invariant failed at line 71')
            name = v['key'] + '.npz'
            np.savez_compressed(out / 'maps' / name, keep=keep, **ds)
            output_bytes += (out / 'maps' / name).stat().st_size
            if not output_bytes < c['output_bytes_max']:
                raise RuntimeError('B1 invariant failed at line 73')
            guard()
            records.append({'dataset': dataset, 'class_name': cl, 'image': v['image'], 'key': v['key'], 'grid': v['grid'], 'feature_sha256': x['feature_sha256'], 'original_map_sha256': orig['map_sha256'], 'map': 'maps/' + name, 'map_sha256': sha(out / 'maps' / name), 'l12_max_error': err, 'l12_score_error': score_err})
            if len(records) % 25 == 0:
                print('processed', len(records), 'elapsed', round(time.monotonic() - start, 1), flush=True)
        del idx
    if not (len(records) == 379 and len({(x['dataset'], x['image']) for x in records}) == 379):
        raise RuntimeError('B1 invariant failed at line 77')
    guard()
    dump(out / 'predictions.json', records)
    output_bytes += (out / 'predictions.json').stat().st_size
    guard()
    if not (c['scorer_sha256'] == sha(__file__) and c['core_sha256'] == sha(Path(core.__file__)) and (c['manifest_sha256'] == sha(MANIFEST)) and (contract_hash == sha(contract_path))):
        raise RuntimeError('B1 invariant failed at line 79')
    guard()
    dump(out / 'prediction_seal.pending.json', {'status': 'PREDICTIONS_SEALED_BEFORE_GT', 'contract_sha256': sha(contract_path), 'predictions_sha256': sha(out / 'predictions.json'), 'count': len(records), 'max_l12_native_error': maxerr, 'wall_seconds': time.monotonic() - start, 'peak_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, 'encoder_forwards': 0, 'gpu_calls': 0, 'gt_decodes': 0})
    try:
        output_bytes += (out / 'prediction_seal.pending.json').stat().st_size
        guard()
        (out / 'prediction_seal.pending.json').rename(out / 'prediction_seal.json')
        guard()
    except Exception:
        if (out / 'prediction_seal.json').exists():
            (out / 'prediction_seal.json').rename(out / 'prediction_seal.budget_failed.json')
        raise
    print('SEALED', flush=True)
if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
