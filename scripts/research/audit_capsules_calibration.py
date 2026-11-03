"""Independent native-map audit of the bounded capsules calibration diagnostic.

python audit_capsules_calibration.py --protocol PATH --run ROOT --producer PATH
    --output NEW_JSON
Uses independent control flow, OpenCV connected components, and direct threshold
certificates. Shares torch/scipy rendering primitives, never imports the producer.
--selftest checks threshold certificates on synthetic unequal-size tied maps.
"""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '2'
import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

torch.set_num_threads(2)
cv2.setNumThreads(2)


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Checks:
    def __init__(self):
        self.count = 0
        self.error = 0.
        self.hashes = {}

    def hash(self, path, expected=None):
        got = sha(path)
        if expected is not None:
            assert got == expected, ('SHA', str(path))
        self.hashes[str(path)] = got
        return got

    def equal(self, a, b, label=''):
        self.count += 1
        if isinstance(a, dict):
            assert a.keys() == b.keys(), ('KEYS', label, a.keys(), b.keys())
            for k in a: self.equal(a[k], b[k], label + '/' + str(k))
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b), ('LENGTH', label)
            for i, (x, y) in enumerate(zip(a, b)): self.equal(x, y, label + '/' + str(i))
        elif isinstance(a, (float, np.floating)):
            delta = abs(float(a) - float(b))
            assert math.isfinite(delta) and delta <= 1e-12, ('NUMBER', label, a, b)
            self.error = max(self.error, delta)
        else:
            assert a == b, ('VALUE', label, a, b)


def indexed(rows, keys):
    out = {tuple(r[k] for k in keys): r for r in rows}
    assert len(out) == len(rows), ('DUPLICATE', keys)
    return out


def render(z, si, masked):
    grid = np.add.reduce(z['views'][si].astype(np.float64), axis=0) / 4.
    if masked: grid = np.where(z['keep'], grid, 0.)
    x = torch.tensor(grid.astype(np.float32)).reshape(1, 1, *grid.shape)
    m = torch.nn.functional.interpolate(x, tuple(map(int, z['original_hw'])), mode='bilinear', align_corners=False).numpy()[0, 0]
    return gaussian_filter(m, 4., mode='reflect', truncate=4.)


def fractions(sorts, threshold):
    # Search a sorted map for each scalar; equal weights attach to images.
    t = np.float32(threshold)
    return [(len(x) - int(np.searchsorted(x, t, side='right'))) / len(x) for x in sorts]


def certificate(sorts, record, checker):
    tau, alpha = record['threshold'], record['alpha']
    assert tau >= 0 and np.isfinite(tau) and float(np.float32(tau)) == tau
    per_image = fractions(sorts, tau)
    actual = float(np.mean(per_image))
    before = None if tau == 0 else float(np.nextafter(np.float32(tau), np.float32(-np.inf)))
    previous = None if before is None else float(np.mean(fractions(sorts, before)))
    assert actual <= alpha, ('FEASIBILITY', actual, alpha)
    assert previous is None or previous > alpha, ('MINIMALITY', previous, alpha)
    checker.equal(dict(threshold=tau, alpha=alpha, fp_per_image=per_image,
                       achieved=actual, previous_float32=before,
                       previous_fp_mean=previous, discrete_slack=alpha-actual),
                  {k: record[k] for k in ['threshold', 'alpha', 'fp_per_image', 'achieved', 'previous_float32', 'previous_fp_mean', 'discrete_slack']}, 'threshold_certificate')


def audit(args):
    t0 = time.monotonic()
    C = Checks()
    p = read(args.protocol)
    assert p['status'] == 'FROZEN' and p['alpha'] == .001
    assert p['maps'] == ['mask_s4', 'raw_s4'] and p['seeds'] == [17, 29, 43]
    C.hash(args.protocol)
    C.hash(args.producer, p['runner_sha256'])
    C.hash(args.protocol.parent / 'diagnosis.json', p['diagnosis_sha256'])
    parent = Path(p['parent_run'])
    for rel, h in p['parent_inputs'].items(): C.hash(parent / rel, h)
    pp = read(parent / 'source/protocol.json')
    old, source = Path(pp['old_run']), Path(pp['upstream_source'])
    for rel, h in pp['old_inputs'].items(): C.hash(old / rel, h)
    for rel, h in pp['upstream_inputs'].items(): C.hash(source / rel, h)
    cache = old / 'rebuild01'
    manifest = read(cache / 'manifest.json')
    rows = [r for r in manifest if r['class_name'] == 'capsules' and r['role'] in ['cal', 'query']]
    cal = sorted([r for r in rows if r['role'] == 'cal'], key=lambda r: r['image'])
    query = sorted([r for r in rows if r['role'] == 'query'], key=lambda r: r['image'])
    assert len(cal) == 16 and len(query) == 24
    samples = {r['image']: r for r in read(source / 'research/outputs/p1_cpu_prep/selection_manifest.json')['samples']}
    prepared_files = {r['source_path']: r for r in read(source / 'research/outputs/p1_cpu_prep/prepared_files.json')['files']}
    for r in rows:
        C.hash(cache / r['file'], r['sha256'])
        assert r['rgb_sha256'] == prepared_files[r['image']]['sha256']
        C.hash(source / prepared_files[r['image']]['local_path'], r['rgb_sha256'])
    prep, ev = args.run / 'prepare01', args.run / 'evaluate01'
    seal, receipt = read(prep / 'seal.json'), read(ev / 'receipt.json')
    assert seal['status'] == 'NORMAL_ONLY_THRESHOLDS_SEALED' and seal['gt_decodes'] == seal['query_maps_rendered'] == 0
    assert seal['input_manifest_sha256'] == C.hash(cache / 'manifest.json')
    C.equal(seal['cal_ids'], [r['image'] for r in cal], 'cal_ids')
    assert receipt['status'] == 'COMPLETE_EXPOSED_DEVELOPMENT'
    for folder, record in [(prep, seal), (ev, receipt)]:
        assert record['protocol_sha256'] == sha(args.protocol) and record['runner_sha256'] == p['runner_sha256']
        assert record['model_forwards'] == 0 and record['gpu_used'] is False
        for rel, h in record['output_sha256'].items(): C.hash(folder / rel, h)
    C.hash(prep / 'seal.json', receipt['prepare_seal_sha256'])
    C.hash(ev / 'receipt.json')
    thresholds = indexed(read(prep / 'thresholds.json'), ['seed', 'arm', 'policy'])
    normal = indexed(read(prep / 'normal_calibration.json'), ['image', 'seed', 'arm'])
    loo = indexed(read(prep / 'loo.json'), ['removed', 'seed', 'arm'])
    assert len(thresholds) == 12 and len(normal) == len(loo) == 96
    oldq = indexed(read(parent / 'prepare01/scores.json'), ['image', 'seed', 'arm'])
    oldtau = indexed(read(parent / 'prepare01/thresholds.json'), ['class_name', 'seed', 'arm'])
    certificates = 0

    def budget():
        assert time.monotonic() - t0 < p['resources']['audit_seconds']
        assert not torch.cuda.is_initialized()

    def maps(rr, si, arm):
        out = []
        for r in rr:
            with np.load(cache / r['file']) as z: out.append(render(z, si, arm == 'mask_s4'))
        assert all(m.dtype == np.float32 and np.isfinite(m).all() and m.min() >= 0 for m in out)
        return out

    for si, seed in enumerate(p['seeds']):
        for arm in p['maps']:
            native = maps(cal, si, arm)
            sorts = [np.sort(m.ravel()) for m in native]
            qs = [float(np.quantile(m, .999)) for m in native]
            for r, q in zip(cal, qs): C.equal(q, oldq[r['image'], seed, arm]['pixel_q999'], 'old_quantile')
            ot = max(qs)
            C.equal(ot, oldtau['capsules', seed, arm]['pixel'], 'old_threshold')
            C.equal(thresholds[seed, arm, 'maxq999'], dict(seed=seed, arm=arm, policy='maxq999', threshold=ot), 'old_record')
            new = thresholds[seed, arm, 'meanfp']
            assert new['alpha'] == p['alpha']
            certificate(sorts, new, C); certificates += 1
            for i, (r, m, q) in enumerate(zip(cal, native, qs)):
                C.equal(dict(image=r['image'], seed=seed, arm=arm, q999=q,
                             original_fp=float(np.count_nonzero(m > np.float32(ot)) / m.size),
                             meanfp_fp=float(np.count_nonzero(m > np.float32(new['threshold'])) / m.size)), normal[r['image'], seed, arm], 'normal_cal')
                item = loo[r['image'], seed, arm]
                subset = [x for j, x in enumerate(sorts) if j != i]
                assert item['meanfp']['alpha'] == p['alpha']
                certificate(subset, item['meanfp'], C); certificates += 1
                old_l = max(q for j, q in enumerate(qs) if j != i)
                C.equal(old_l, item['maxq999_threshold'], 'old_loo')
                C.equal(fractions([sorts[i]], old_l)[0], item['maxq999_heldout_fp'], 'old_heldout')
                C.equal(fractions([sorts[i]], item['meanfp']['threshold'])[0], item['meanfp_heldout_fp'], 'new_heldout')
            budget()
            print('AUDIT_CAL', seed, arm, round(time.monotonic()-t0, 2), flush=True)

    identities, gs, region_data = [], [], []
    for r in query:
        mask = samples[r['image']]['mask']
        with np.load(cache / r['file']) as z: shape = tuple(z['original_hw'])
        if mask:
            path = source / 'data/visa_p1/raw' / mask
            C.hash(path, prepared_files[mask]['sha256'])
            g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0
        else: g = np.zeros(shape, bool)
        assert g.shape == shape
        n, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(g.astype(np.uint8), 8, cv2.CV_32S, cv2.CCL_WU)
        regs = []
        for k in range(1, n):
            x, y, w, h, area = map(int, stats[k])
            ident = dict(image=r['image'], component=k, area=area, small=bool(area*(448/min(shape))**2 <= 196), bbox_yx=[y, x, y+h, x+w])
            identities.append(ident)
            regs.append((ident, (slice(y,y+h), slice(x,x+w)), labels[y:y+h,x:x+w] == k))
        gs.append(g); region_data.append(regs)
    C.equal(identities, read(ev / 'component_identity.json'), 'identities')
    assert sum(r['small'] for r in identities) == 15
    assert len({r['image'] for r in identities if r['small']}) == 5
    olddec = indexed([r for r in read(old / 'evaluate01/decisions.json') if r['arm'] == 'map_mean'], ['image', 'seed'])
    oldobs = indexed([r for r in read(parent / 'evaluate01/observations.json') if r['mode'] == 'recalibrated'], ['image', 'seed', 'arm'])
    saved_oracle = indexed(read(ev / 'oracle_thresholds.json'), ['seed', 'anchor'])
    assert len(saved_oracle) == 6
    normal_idx = [i for i, r in enumerate(query) if not samples[r['image']]['mask']]
    assert len(normal_idx) == 12
    observations, components = [], []
    parity = 0
    for si, seed in enumerate(p['seeds']):
        both = {a: maps(query, si, a) for a in p['maps']}
        sorts = {a: [np.sort(both[a][i].ravel()) for i in normal_idx] for a in p['maps']}
        for anchor in ['maxq999', 'meanfp']:
            oracle = saved_oracle[seed, anchor]
            target = thresholds[seed, 'mask_s4', anchor]['threshold']
            C.equal(oracle['normal_ids'], [query[i]['image'] for i in normal_idx], 'oracle_normal_ids')
            C.equal(oracle['target_mask_threshold'], target, 'oracle_target')
            C.equal(oracle['alpha'], sum(fractions(sorts['mask_s4'], target))/12, 'oracle_cost')
            assert oracle['role'] == 'QUERY_NORMAL_MECHANISM_ORACLE_NOT_DEPLOYABLE'
            certificate(sorts['raw_s4'], oracle, C); certificates += 1
        for arm in p['maps']:
            settings = [(pol, thresholds[seed, arm, pol]['threshold']) for pol in ['maxq999', 'meanfp']]
            if arm == 'raw_s4': settings += [('oracle_'+a, saved_oracle[seed,a]['threshold']) for a in ['maxq999','meanfp']]
            for policy, tau in settings:
                for r, m, g, regs in zip(query, both[arm], gs, region_data):
                    is_anomaly = bool(samples[r['image']]['mask'])
                    above = m > np.float32(tau)
                    hits = 0
                    for ident, box, selector in regs:
                        coverage = int(np.count_nonzero(above[box][selector])) / ident['area']
                        hit = coverage >= .1
                        hits += int(hit and ident['small'])
                        components.append(dict(**ident, seed=seed, arm=arm, policy=policy, coverage=coverage, hit=hit,
                            joint=bool(hit and olddec[r['image'],seed]['decision']), peak=float(m[box][selector].max())))
                    o = dict(image=r['image'], seed=seed, arm=arm, policy=policy, anomaly=is_anomaly, threshold=tau,
                             fp_area=None if is_anomaly else np.count_nonzero(above)/above.size,
                             gt_pixel_recall=np.count_nonzero(above & g)/np.count_nonzero(g) if is_anomaly else None,
                             small_hits=hits, fixed_image_gate=olddec[r['image'],seed]['decision'])
                    observations.append(o)
                    if policy == 'maxq999':
                        prev = oldobs[r['image'],seed,arm]
                        C.equal(hits, prev['small_hits'], 'previous_hits')
                        if not is_anomaly: C.equal(o['fp_area'], prev['normal_fp_fraction'], 'previous_fp')
                        parity += 1
            budget()
            print('AUDIT_QUERY', seed, arm, round(time.monotonic()-t0, 2), flush=True)
    C.equal(observations, read(ev / 'observations.json'), 'observations')
    C.equal(components, read(ev / 'components.json'), 'components')
    summaries = []
    for arm, policy in sorted({(r['arm'], r['policy']) for r in observations}):
        obs = [r for r in observations if (r['arm'],r['policy']) == (arm,policy)]
        regions = [r for r in components if (r['arm'],r['policy']) == (arm,policy)]
        small = [r for r in regions if r['small']]
        nf = [r['fp_area'] for r in obs if not r['anomaly']]
        recall = [r['gt_pixel_recall'] for r in obs if r['anomaly']]
        assert len(small) == 45 and len(obs) == 72
        summaries.append(dict(arm=arm,policy=policy,normal_fp_mean=sum(nf)/len(nf),normal_fp_max=max(nf),
            anomaly_pixel_recall_mean=sum(recall)/len(recall),small_hits=sum(r['hit'] for r in small),
            small_joint_hits=sum(r['joint'] for r in small),small_events=len(small),
            all_region_coverage_mean=sum(r['coverage'] for r in regions)/len(regions)))
    C.equal(summaries, read(ev/'summary.json'), 'summary')
    # Paired records are checked below without importing either producer helper.
    audit_pairs(read(ev/'paired.json'), observations, components, p, C)
    assert parity == receipt['baseline_observation_parity'] == 144
    assert receipt['distinct_small_components'] == 15 and receipt['component_bearing_sources'] == 5 and receipt['gt_decodes'] == 12
    budget()
    return dict(status='PASS', auditor_sha256=sha(__file__), input_sha256=C.hashes,
                checks=dict(compared_fields=C.count,max_numeric_error=C.error,threshold_certificates=certificates,
                            calibration_rows=96,loo_rows=96,observations=len(observations),components=len(components),
                            summaries=len(summaries),baseline_observation_parity=parity),
                elapsed_seconds=time.monotonic()-t0,model_forwards=0,gpu_used=False,cpu_threads=2,
                limitations=['Shares torch/scipy native rendering primitives; independent control flow and OpenCV component extraction.',
                             'Threshold minimality verified directly at saved threshold and preceding float32, without producer search.',
                             'Development data and query-normal oracles do not establish deployment efficacy or independent confirmation.'])


def audit_pairs(records, obs, cc, p, C):
    rng = np.random.default_rng(p['bootstrap_seed'])
    expected = [('raw_s4','meanfp','mask_s4','meanfp'), ('mask_s4','meanfp','mask_s4','maxq999'),
                ('raw_s4','meanfp','mask_s4','maxq999'), ('raw_s4','oracle_maxq999','mask_s4','maxq999'),
                ('raw_s4','oracle_meanfp','mask_s4','meanfp')]
    assert [tuple(r['left']+r['right']) for r in records] == expected
    for record in records:
        a, ap = record['left']; b, bp = record['right']
        left = indexed([r for r in obs if (r['arm'],r['policy']) == (a,ap)], ['image','seed'])
        right = indexed([r for r in obs if (r['arm'],r['policy']) == (b,bp)], ['image','seed'])
        lc = indexed([r for r in cc if (r['arm'],r['policy']) == (a,ap) and r['small']], ['image','seed','component'])
        rc = indexed([r for r in cc if (r['arm'],r['policy']) == (b,bp) and r['small']], ['image','seed','component'])
        assert lc.keys() == rc.keys() and len(lc) == 45
        ids = sorted({im for im,s in left if not left[im,s]['anomaly']})
        nf = np.asarray([sum(left[im,s]['fp_area']-right[im,s]['fp_area'] for s in p['seeds'])/3 for im in ids])
        sources = sorted({k[0] for k in lc})
        num = np.asarray([sum(int(lc[k]['hit'])-int(rc[k]['hit']) for k in lc if k[0] == im)/3 for im in sources])
        den = np.asarray([sum(k[0] == im for k in lc)/3 for im in sources])
        C.equal(record['gained'], [list(k) for k in sorted(lc) if lc[k]['hit'] and not rc[k]['hit']], 'gained')
        C.equal(record['lost'], [list(k) for k in sorted(lc) if rc[k]['hit'] and not lc[k]['hit']], 'lost')
        C.equal(record['normal_fp_difference'], float(nf.mean()), 'fp_difference')
        C.equal(record['small_hit_rate_difference'], float(num.sum()/den.sum()), 'hit_difference')
        common = {'left','right','normal_fp_difference','small_hit_rate_difference','gained','lost'}
        if ap.startswith('oracle_'):
            assert record.keys() == common | {'role'}
            assert record['role'] == 'QUERY_NORMAL_ORACLE_NO_GENERALIZATION_CI'
        else:
            assert record.keys() == common | {'normal_sources','component_bearing_sources','normal_fp_conditional_interval','small_hit_conditional_interval'}
        if 'normal_fp_conditional_interval' in record:
            ni = rng.integers(len(nf),size=(p['bootstrap_draws'],len(nf)))
            ci = rng.integers(len(den),size=(p['bootstrap_draws'],len(den)))
            C.equal(record['normal_sources'], 12, 'normal_sources')
            C.equal(record['component_bearing_sources'], 5, 'small_sources')
            C.equal(record['normal_fp_conditional_interval'], np.quantile(nf[ni].mean(1),[.025,.975]).tolist(), 'fp_interval')
            C.equal(record['small_hit_conditional_interval'], np.quantile(num[ci].sum(1)/den[ci].sum(1),[.025,.975]).tolist(), 'hit_interval')


def selftest():
    C = Checks()
    rng = np.random.default_rng(1929)
    for _ in range(40):
        maps = [np.sort(rng.integers(0,8,size=n).astype(np.float32)/8) for n in [7,13,41]]
        alpha = .23
        candidate = next(t for t in sorted(set(np.concatenate(maps).tolist()+[0.])) if sum(fractions(maps,t))/3 <= alpha)
        before = None if candidate == 0 else float(np.nextafter(np.float32(candidate),np.float32(-np.inf)))
        per = fractions(maps,candidate)
        certificate(maps,dict(threshold=candidate,alpha=alpha,fp_per_image=per,achieved=sum(per)/3,
                             previous_float32=before,previous_fp_mean=None if before is None else sum(fractions(maps,before))/3,
                             discrete_slack=alpha-sum(per)/3),C)
        for m,f in zip(maps,per): assert np.count_nonzero(m>candidate)/m.size == f
    print(json.dumps(dict(status='SELFTEST_PASS',cases=40,compared_fields=C.count)))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--protocol',type=Path);ap.add_argument('--run',type=Path)
    ap.add_argument('--producer',type=Path);ap.add_argument('--output',type=Path)
    ap.add_argument('--selftest',action='store_true')
    args=ap.parse_args()
    if args.selftest: selftest(); return
    assert not args.output.exists()
    result=audit(args)
    with args.output.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
    print('AUDIT_PASS',result['checks'],flush=True)


if __name__=='__main__': main()
