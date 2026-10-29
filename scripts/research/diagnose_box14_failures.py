"""CPU-only post-hoc audit of frozen BOX14 errors; no new detector or fitting.

Usage: python3 -B scripts/research/diagnose_box14_failures.py --repo REPO
       --masks PINNED_MASKS_NPZ --output FRESH_OUTPUT_DIRECTORY
Preserves historical experiment bytes and checks yx box / xy point contracts.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
import zipfile
import numpy as np
from scipy.ndimage import label


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)) as f:
        return json.load(f)


def key(r):
    return r['class_name'], int(r['seed']), r['condition'], r['image']


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def summarize(rr):
    flags = ('only_small', 'peak_in_small', 'peak_in_large', 'peak_in_background',
             'box_small_overlap', 'box_any_overlap', 'peak_in_box', 'local_small_hit',
             'clean_HF', 'clean_BOX14', 'clean_new_small_FN', 'box_raw_below_clean',
             'box_ratio_below_clean', 'small_GT_pixels_below_clean', 'top_only_HF',
             'near_threshold', 'raw_peak_pass', 'raw_box_pass')
    fields = ('box_peak_ratio', 'box_raw_margin', 'peak_raw_margin', 'extra_attenuation',
              'top196_compactness_gap', 'delta_BOX14_z', 'delta_MAX_z', 'delta_TOP2007_z',
              'peak_motion_residual', 'box_motion_residual', 'box_small_pixels')
    return dict(n=len(rr), originals=len({r['image'] for r in rr}),
                **{f: sum(r[f] for r in rr) for f in flags},
                **{f: {'median': float(np.median([r[f] for r in rr])),
                       'q25': float(np.quantile([r[f] for r in rr], .25)),
                       'q75': float(np.quantile([r[f] for r in rr], .75))} if rr else None
                   for f in fields},
                local_small_components=sum(r['old_small_local_hits'] for r in rr))


def run(repo, masks, out):
    assert not out.exists(), 'Fresh output required'
    start = time.monotonic()
    s = repo / 'research/outputs'
    root = s / 'multiscale_region_v1'
    pins = {}
    for d in (root/'prediction', root/'results', root/'cpu_preflight',
              s/'defect_evidence_location_v1/corrected'):
        receipt = read(d/'receipt.json')
        pins[str((d/'receipt.json').relative_to(repo))] = sha(d/'receipt.json')
        for n, h in receipt['artifacts'].items():
            assert sha(d/n) == h, str(d/n)
            pins[str((d/n).relative_to(repo))] = h
    initial = s/'defect_evidence_location_v1/protocol.json'
    ip = read(initial)
    assert sha(masks) == ip['masks_sha256']
    pins[str(initial.relative_to(repo))] = sha(initial)
    index_path = s/'p3_crop_boundary_v1/evidence/crop6_v1/evaluation/index.json'
    assert sha(index_path) == ip['input_sha256'][str(index_path.relative_to(repo))]
    pins[str(index_path.relative_to(repo))] = sha(index_path)
    index = read(index_path)
    lookup = {(r['class_name'], r['condition'], r['image']): i for i, r in enumerate(index)}
    with gzip.open(root/'prediction/predictions.jsonl.gz', 'rt') as f:
        pred = {key(r): r for r in map(json.loads, f)}
    with gzip.open(root/'results/paired_images.csv.gz', 'rt') as f:
        meta = {key(r): r for r in csv.DictReader(f)}
    corrected = {key(r): r for r in read(s/'defect_evidence_location_v1/corrected/rows.json.gz')}
    cal = read(root/'cpu_preflight/normal_calibration.json')
    normals = read(root/'cpu_preflight/normal_readouts.json.gz')
    assert len(pred) == len(meta) == len(corrected) == 11520
    thresholds = []
    for group, c in cal.items():
        normal = [r for r in normals if r['group'] == group and r['role'] == 'normal_threshold']
        assert len(normal) == 50
        med, iqr = c['fit']['region']['median'], c['fit']['region']['iqr']
        t = c['thresholds']
        tb = med[2] + iqr[2]*t['BOX14']
        assert abs(tb - sorted(r['region'][2] for r in normal)[48]) < 1e-10
        thresholds.append(dict(group=group, HF_tau=t['HF'], BOX14_tau=t['BOX14'],
                               peak_raw_cutoff=med[0]+iqr[0]*t['HF'], box_raw_cutoff=tb,
                               calibration_box_peak_ratio_median=float(np.median([r['region'][2]/r['region'][0] for r in normal]))))
    gt = {}
    grouped = collections.defaultdict(list)
    for k in pred:
        grouped[lookup[k[0], k[2], k[3]]].append(k)
    with tempfile.TemporaryDirectory(prefix='box14-cpu-') as tmp:
        with zipfile.ZipFile(masks) as z:
            z.extract('masks.npy', tmp)
        mm = np.load(Path(tmp)/'masks.npy', mmap_mode='r')
        assert mm.shape == (len(index), 448, 448)
        for mi, keys in grouped.items():
            cc, n = label(mm[mi], np.ones((3, 3), np.uint8))
            areas = np.bincount(cc.ravel(), minlength=n+1)
            small = set(np.flatnonzero((areas <= 196) & (np.arange(len(areas)) > 0)))
            for k in keys:
                p, c = pred[k], corrected[k]
                y, x = p['boxes'][0][:2]
                assert c['global_peak_xy'] == [x, y]
                assert c['peak_in_small'] == (cc[y, x] in small)
                assert c['peak_in_background'] == (cc[y, x] == 0)
                assert c['has_small'] == bool(small)
                y0, x0, y1, x1 = p['boxes'][2]
                assert y1-y0 == x1-x0 == 14
                bc = cc[y0:y1, x0:x1]
                gt[k] = dict(box_small_pixels=int(np.isin(bc, list(small)).sum()),
                             box_small_overlap=bool(set(np.unique(bc)) & small),
                             box_any_overlap=bool(np.any(bc)),
                             small_GT_pixels=int(sum(areas[i] for i in small)),
                             peak_in_box=y0 <= y < y1 and x0 <= x < x1)
        del mm
    rows = []
    max_identity_error = max_hf_error = 0.
    for k, p in pred.items():
        c, m = corrected[k], meta[k]
        assert json.loads(m['decisions']) == p['decisions']
        assert int(m['small_local_hits']) == c['old_small_local_hits']
        q = cal[f'{k[0]}_s{k[1]}']; t = q['thresholds']; f = q['fit']['region']
        ck = k[0], k[1], 'clean', k[3]
        clean = pred[ck]
        peak, box = p['region'][0], p['region'][2]
        tp = f['median'][0] + t['HF']*f['iqr'][0]
        tb = f['median'][2] + t['BOX14']*f['iqr'][2]
        hf_error = abs(p['scores']['HF'] - max(p['scores']['MAX'], p['scores']['TOP2007']))
        max_hf_error = max(max_hf_error, hf_error)
        assert hf_error < 1e-10
        for a in ('HF', 'BOX14'):
            assert p['decisions'][a] == (p['scores'][a] > t[a])
        assert (box > tb) == p['decisions']['BOX14']
        identity = (peak-tp) - (peak-box) + (tp-tb)
        max_identity_error = max(max_identity_error, abs(identity-(box-tb)))
        assert abs(identity-(box-tb)) < 1e-10
        ii = index[lookup[k[0], k[2], k[3]]]
        delta = np.array([ii['dx']*448/ii['width'], ii['dy']*448/ii['height']])
        def center(pr, j):
            y0, x0, y1, x1 = pr['boxes'][j]
            return np.array([(x0+x1)/2, (y0+y1)/2])
        row = dict(class_name=k[0], seed=k[1], condition=k[2], image=k[3],
                   label=c['label'], has_small=c['has_small'], only_small=c['only_small'],
                   HF=p['decisions']['HF'], BOX14=p['decisions']['BOX14'],
                   **{n: c[n] for n in ('peak_in_small', 'peak_in_large', 'peak_in_background', 'old_small_local_hits')},
                   **gt[k], local_small_hit=c['old_small_local_hits'] > 0,
                   top_only_HF=p['decisions']['HF'] and p['scores']['MAX'] <= t['HF'],
                   raw_peak_pass=peak > tp, raw_box_pass=box > tb,
                   near_threshold=p['p_values']['BOX14'] == 3/51,
                   BOX14_p=p['p_values']['BOX14'], peak_raw=peak, box_raw=box,
                   box_raw_margin=box-tb, peak_raw_margin=peak-tp,
                   extra_attenuation=(peak-box)-(tp-tb), box_peak_ratio=box/peak,
                   top196_compactness_gap=p['multitop'][2]-box,
                   clean_HF=clean['decisions']['HF'], clean_BOX14=clean['decisions']['BOX14'],
                   clean_new_small_FN=corrected[ck]['has_small'] and clean['decisions']['HF'] and not clean['decisions']['BOX14'],
                   box_raw_below_clean=box < clean['region'][2],
                   box_ratio_below_clean=box/peak < clean['region'][2]/clean['region'][0],
                   small_GT_pixels_below_clean=gt[k]['small_GT_pixels'] < gt[ck]['small_GT_pixels'],
                   peak_motion_residual=float(np.linalg.norm(center(p, 0)-center(clean, 0)-delta)),
                   box_motion_residual=float(np.linalg.norm(center(p, 2)-center(clean, 2)-delta)),
                   box_yx=p['boxes'][2], peak_xy=c['global_peak_xy'],
                   native_disappeared_components=ii['transformed_native_disappeared_components'],
                   **{f'delta_{a}_z': p['scores'][a]-clean['scores'][a] for a in ('BOX14', 'MAX', 'TOP2007')})
        rows.append(row)
    selectors = dict(new_small_FN=lambda r: r['has_small'] and r['HF'] and not r['BOX14'],
                     rescued_small_FN=lambda r: r['has_small'] and not r['HF'] and r['BOX14'],
                     retained_small_TP=lambda r: r['has_small'] and r['HF'] and r['BOX14'],
                     corrected_FP=lambda r: not r['label'] and r['HF'] and not r['BOX14'],
                     new_FP=lambda r: not r['label'] and not r['HF'] and r['BOX14'],
                     retained_FP=lambda r: not r['label'] and r['HF'] and r['BOX14'])
    slices = []
    for cls in ['all'] + sorted({r['class_name'] for r in rows}):
        for cond in ['all', 'clean', 'dim_070', 'bright_130', 'shift_12_m8']:
            group = [r for r in rows if (cls == 'all' or r['class_name'] == cls) and (cond == 'all' or r['condition'] == cond)]
            for name, choose in selectors.items():
                rr = [r for r in group if choose(r)]
                slices.append(dict(class_name=cls, condition=cond, cohort=name, **summarize(rr)))
    losses = [r for r in rows if selectors['new_small_FN'](r)]
    assert len(losses) == 65 and len({r['image'] for r in losses}) == 44
    # Independent confusion-table reconstruction from unchanged decisions.
    counts = []
    for cls in ['all'] + sorted({r['class_name'] for r in rows}):
        for cond in ['all', 'clean', 'dim_070', 'bright_130', 'shift_12_m8']:
            rr = [r for r in rows if (cls == 'all' or cls == r['class_name']) and (cond == 'all' or cond == r['condition'])]
            counts.append(dict(class_name=cls, condition=cond, **{f'{a}_{name}': sum(test(r, a) for r in rr)
                for a in ('HF', 'BOX14') for name, test in {
                    'FP': lambda r,a: not r['label'] and r[a], 'FN': lambda r,a: r['label'] and not r[a],
                    'small_FN': lambda r,a: r['has_small'] and not r[a]}.items()}))
    assert counts[0]['HF_FP'] == 407 and counts[0]['BOX14_FP'] == 315
    assert counts[0]['HF_FN'] == 908 and counts[0]['BOX14_FN'] == 897
    for p, h in pins.items():
        assert sha(repo/p) == h, 'Historical input changed'
    out.mkdir(parents=True)
    save(out/'summary.json', dict(status='POSTHOC_CPU_DIAGNOSIS_NOT_CONFIRMATION', counts=counts, slices=slices,
                                  normal_thresholds=thresholds,
                                  limitations=['No fresh predictions, fits, threshold sweeps, or bootstrap.',
                                               'Raw margin identity is algebra, not causal attribution.',
                                               'Motion residual is argmax change, not registration error.',
                                               'RGB saturation and fixed-location map profiles not inspected.',
                                               'Selected failure and FP cohorts are not matched causal controls.']))
    with open(out/'new_small_FN.csv', 'w') as f:
        writer = csv.DictWriter(f, fieldnames=list(losses[0])); writer.writeheader(); writer.writerows(losses)
    save(out/'receipt.json', dict(status='COMPLETE_CPU_BOX14_FAILURE_AUDIT', source_sha256=sha(__file__),
         input_sha256=pins, masks_path=str(masks), masks_sha256=sha(masks), observations=len(rows),
         gt_coordinate_checks=len(rows), mask_box_checks=len(rows), normal_rank_checks=len(thresholds),
         HF_max_identity_max_error=max_hf_error, raw_margin_identity_max_error=max_identity_error,
         elapsed_seconds=time.monotonic()-start, GPU_calls=0, encoder_calls=0, new_model_fits=0,
         new_predictions=0, threshold_searches=0, historical_inputs_unchanged=True,
         artifacts={p.name: sha(p) for p in out.iterdir()}))
    print(json.dumps([r for r in slices if r['cohort']=='new_small_FN' and r['class_name']=='all'], indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('repo', 'masks', 'output'):
        p.add_argument('--'+n, type=Path, required=True)
    a = p.parse_args()
    run(a.repo.resolve(), a.masks.resolve(), a.output.resolve())
