"""Bounded CPU cache audit and normal-only calibration, never test prediction.

The entire raw-map files are authenticated as bytes. Only the 50 fit and 50
calibration map slices per group are interpreted. No GT reader is present.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import resource
import signal
import sys
import time
import numpy as np
from scipy.signal import fftconvolve
import scipy
import region_scan as r

sys.dont_write_bytecode = True


def sha(path, guard=lambda: None):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            guard(); h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False); f.write('\n')


def safe(root, name):
    relative = Path(name)
    r.require(not relative.is_absolute() and '..' not in relative.parts, 'unsafe cache path')
    p = (root/relative).resolve()
    r.require(p.is_relative_to(root.resolve()) and p.is_file(), 'missing or escaping cache path: '+name)
    return p


def peak_rss():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value*1024)


def authenticate_group(root, name, parent, protocol, manifest, guard):
    binding = parent['groups'][name]
    r.require(binding['receipt'] == f'groups/{name}/score_receipt.json', 'group receipt path')
    receipt_path = safe(root, binding['receipt'])
    r.require(sha(receipt_path, guard) == binding['sha256'], 'group receipt identity')
    receipt = read(receipt_path); folder = receipt_path.parent
    r.require(receipt['status'] == 'SCORES_SEALED'
              and receipt['source_sha256'] == parent['source_sha256']
              and receipt['protocol_sha256'] == protocol['inputs']['pins']['protocol.json'], 'group provenance')
    checked = {}
    for filename in ('index.json', 'scores.json', 'parameters.json', 'rawmaps.npy'):
        p = safe(folder, filename); got = sha(p, guard)
        r.require(got == receipt['artifacts'][filename], 'cache payload mismatch: '+str(p))
        checked[filename] = dict(sha256=got, bytes=p.stat().st_size)
    index, scores, params = [read(folder/(key+'.json')) for key in ('index', 'scores', 'parameters')]
    cls, seed_text = name.rsplit('_s', 1); seed = int(seed_text)
    spec = manifest['classes'][cls]
    fit, cal, test = [spec[k] for k in ('normal_fit', 'normal_threshold', 'test')]
    references = spec['references'][str(seed)]
    r.require(len(fit) == len(set(fit)) == len(cal) == len(set(cal)) == 50
              and len(references) == len(set(references)) == 4 and len(test) == len(set(test)), 'role counts')
    roles = list(map(set, (fit, cal, test, references)))
    r.require(all(not a & b for i, a in enumerate(roles) for b in roles[i+1:]), 'role overlap')
    expected = {(role, 'clean', image) for role in ('normal_fit', 'normal_threshold') for image in spec[role]}
    expected |= {('test', condition, image) for condition in protocol['scope']['conditions'] for image in test}
    r.require(len(index) == len(scores) == receipt['records'] == len(expected), 'record count')
    lookup = {}
    for i, (row, score) in enumerate(zip(index, scores)):
        r.require(set(row) == {'class_name', 'condition', 'group', 'image', 'seed'}
                  and row['class_name'] == cls and row['seed'] == seed, 'index identity')
        r.require(set(score) == set(row) | {'index', 'scores'} and score['index'] == i
                  and all(score[k] == v for k, v in row.items()), 'score/index alignment')
        key = row['group'], row['condition'], row['image']
        r.require(key in expected and key not in lookup, 'duplicate or unexpected key')
        lookup[key] = i
    r.require(set(lookup) == expected, 'incomplete role coverage')
    raw = np.load(safe(folder, 'rawmaps.npy'), mmap_mode='r', allow_pickle=False)
    r.require(raw.shape == (len(index), 3, 448, 448) and raw.dtype == np.float32, 'raw geometry/dtype')
    return raw, lookup, scores, params, checked


def independent_scan_check(hf, perm, tolerance):
    records = []
    for label, a in (('original', hf.astype(np.float64)),
                     ('shuffled', hf.ravel()[perm].reshape(hf.shape).astype(np.float64))):
        for width in r.WIDTHS:
            got = r.box_means(a, width)
            oracle = fftconvolve(a, np.full((width, width), 1/(width*width)), mode='valid')
            error = float(np.max(np.abs(got-oracle)))
            bound = tolerance*max(1., float(np.max(np.abs(a))))
            r.require(error <= bound, 'integral/FFT disagreement')
            y, x = np.unravel_index(int(np.argmax(got)), got.shape)
            direct = float(a[y:y+width, x:x+width].mean())
            r.require(abs(float(got[y, x])-direct) <= bound, 'witness/direct disagreement')
            records.append(dict(layout=label, width=width, maximum_error=error, bound=bound,
                                direct_witness_error=abs(float(got[y, x])-direct)))
    return records


def run(root, protocol_path, expected_sha, out):
    started = time.monotonic(); root = root.resolve(); out = out.resolve()
    r.require(not out.exists() and not out.is_relative_to(root), 'new output outside frozen root required')
    r.require(sha(protocol_path) == expected_sha, 'protocol pin')
    p = read(protocol_path)
    r.require(p['version'] == 'multiscale-region-v1' and p['authorization']['gpu'] is False
              and p['authorization']['test_predictions'] is False, 'preflight authorization scope')
    r.require(tuple(p['method']['widths']) == r.WIDTHS and tuple(p['arms']) == r.ARMS
              and p['method']['permutation_seed'] == r.PERMUTATION_SEED, 'frozen methods differ')
    r.require(p['calibration']['fit_images'] == p['calibration']['threshold_images'] == 50
              and p['calibration']['rank'] == 49 and p['calibration']['alpha'] == .05, 'calibration mismatch')
    out.mkdir(parents=True)
    verified, groups, oracle_records, rows_out = {}, {}, [], []
    def guard(*unused):
        r.require(time.monotonic()-started < p['resources']['max_wall_seconds'], 'CPU time budget exceeded')
        r.require(peak_rss() <= p['resources']['max_rss_bytes'], 'CPU RSS budget exceeded')
    signal.signal(signal.SIGALRM, lambda *args: (_ for _ in ()).throw(TimeoutError('CPU wall-time cap')))
    signal.alarm(p['resources']['max_wall_seconds'])
    try:
        for name, expected in p['source_sha256'].items():
            file = safe(Path(__file__).resolve().parent, name)
            r.require(sha(file) == expected, 'preflight code changed: '+name)
        for name, expected in p['inputs']['pins'].items():
            file = safe(root, name); got = sha(file, guard)
            r.require(got == expected, 'root input pin: '+name); verified[name] = got
        parent = read(root/'score_receipt.json'); manifest = read(root/'assets/manifest.json')
        source_protocol = read(root/'protocol.json')
        for key in ('classes', 'seeds', 'conditions', 'K'):
            r.require(source_protocol[key] == p['scope'][key], 'source scope differs: '+key)
        r.require(manifest['class_order'] == p['scope']['classes'] and manifest['K'] == 4
                  and manifest['seeds'] == p['scope']['seeds'] and manifest['conditions'] == p['scope']['conditions'], 'manifest scope')
        expected_groups = {f'{c}_s{s}' for c in p['scope']['classes'] for s in p['scope']['seeds']}
        r.require(set(parent['groups']) == expected_groups and parent['total_records'] == 13320, 'full source matrix')
        for name, expected in parent['source_sha256'].items():
            r.require(sha(safe(root, name), guard) == expected, 'original source identity')
        perm = r.permutation(); np.save(out/'permutation.npy', perm, allow_pickle=False)
        for cls in p['scope']['classes']:
            for seed in p['scope']['seeds']:
                guard(); group_start = time.monotonic(); name = f'{cls}_s{seed}'
                raw, lookup, old, parameters, checked = authenticate_group(root, name, parent, p, manifest, guard)
                fit_rows, cal_rows, score_errors = [], [], []
                ids = {role: sorted(manifest['classes'][cls][role]) for role in ('normal_fit', 'normal_threshold')}
                for role in ids:
                    for image in ids[role]:
                        guard(); i = lookup[(role, 'clean', image)]
                        hf, old_score = r.hf_map_and_score(raw[i], parameters)
                        error = abs(old_score-old[i]['scores']['HiFusion']); score_errors.append(error)
                        r.require(np.isclose(old_score, old[i]['scores']['HiFusion'], rtol=2e-5, atol=2e-5), 'HF score parity')
                        tau = parameters['arms']['HiFusion']['threshold']
                        r.require((old_score > tau) == (old[i]['scores']['HiFusion'] > tau), 'HF decision parity')
                        desc = r.describe(hf, perm)
                        # The frozen sample rule is the first and last fit IDs, not selected by scores.
                        if role == 'normal_fit' and image in (ids[role][0], ids[role][-1]):
                            oracle_records.append(dict(group=name, image=image,
                                checks=independent_scan_check(hf, perm, p['numerics']['relative_map_atol'])))
                        record = dict(group=name, role=role, image=image, raw_index=i,
                                      hf_score=old_score, HF_payload_sha256=hashlib.sha256(hf.tobytes()).hexdigest(), **desc)
                        (fit_rows if role == 'normal_fit' else cal_rows).append(record)
                        rows_out.append(record)
                fit = r.fit_readouts(fit_rows)
                cal_scores = [r.score_readouts(row, fit, row['hf_score'])[0] for row in cal_rows]
                thresholds = {arm: r.rank49([row[arm] for row in cal_scores]) for arm in r.ARMS}
                r.require(np.isclose(thresholds['HF'], parameters['arms']['HiFusion']['threshold'], atol=2e-5, rtol=2e-5), 'HF rank49 replay')
                for arm in r.ARMS:
                    cal = [row[arm] for row in cal_scores]
                    for value in cal:
                        r.require((value > thresholds[arm]) == (r.conformal_p(value, cal) <= .05), 'strict-rank/p-value boundary')
                groups[name] = dict(cache=checked, records=int(raw.shape[0]), normal_maps_checked=100,
                                    fit=fit, thresholds=thresholds, calibration_scores=cal_scores,
                                    HF_max_score_error=max(score_errors), seconds=time.monotonic()-group_start)
                del raw
                print(json.dumps(dict(group=name, status='PASS_NORMAL_ONLY', seconds=groups[name]['seconds'])), flush=True)
        r.require(len(rows_out) == 1800 and len(oracle_records) == 36, 'normal/oracle matrix incomplete')
        with gzip.open(out/'normal_readouts.json.gz', 'xt') as f:
            json.dump(rows_out, f, allow_nan=False)
        write(out/'normal_calibration.json', groups)
        write(out/'numerical_audit.json', dict(status='PASS', method='FFT and direct windows, same author; not independent personnel review',
              records=oracle_records))
        guard()
        bytes_hashed = sum(g['cache']['rawmaps.npy']['bytes'] for g in groups.values())
        write(out/'receipt.json', dict(status='PASS_CPU_PREFLIGHT_NOT_EVALUATED',
              protocol_sha256=expected_sha, source_sha256=p['source_sha256'], verified_metadata=verified,
              baseline_root=str(root), raw_map_files_hashed=18, raw_map_bytes_hashed=bytes_hashed,
              cached_record_count=13320, cached_test_observations=11520, normal_maps_checked=1800,
              groups=18, arms=list(r.ARMS), oracle_normal_maps=36, oracle_layout_scale_checks=360,
              test_maps_interpreted=0, test_predictions=0, GT_read=False, encoder_forwards=0,
              training_updates=0, gpu_work=False, gpu_libraries_imported=any(k in sys.modules for k in ('torch','cupy')),
              calibration_generalization_claim=False, personnel_review='PENDING',
              seconds=time.monotonic()-started, peak_rss_bytes=peak_rss(),
              environment=dict(host=platform.node(), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                               CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'], threads=1),
              artifacts={f.name: sha(f) for f in out.iterdir() if f.is_file()}))
    except BaseException as exc:
        write(out/'failure.json', dict(status='FAILED_NO_AUTO_RETRY', error=repr(exc),
              protocol_sha256=expected_sha, completed_groups=list(groups), seconds=time.monotonic()-started))
        raise
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--expected-protocol-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.protocol, args.expected_protocol_sha256, args.output)
