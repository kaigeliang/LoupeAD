"""ContextNormal four-arm CPU runner. Planning never fits or predicts.

Full fit/predict need a separately sealed, explicitly authorized execution file.
This module has no encoder, torch, CUDA, GT reader, or model fallback. Missing
required test features abort before predictions; unsupported geometry retains HF.
"""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import resource
import signal
import sys
import time
import numpy as np
import context_normal_core as core

sys.dont_write_bytecode = True
ARMS = ('HF', 'CenterNormal', 'ContextNormal', 'ShuffledPair')
MODES = {'CenterNormal': 'center', 'ContextNormal': 'context', 'ShuffledPair': 'shuffled'}
CLASSES = ('candle', 'capsules', 'cashew', 'chewinggum', 'fryum', 'pipe_fryum')
CONDITIONS = ('clean', 'dim_070', 'bright_130', 'shift_12_m8')
SEEDS = (17, 29, 43)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)) as f:
        return json.load(f)


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def safe_file(root, relative):
    q = Path(relative)
    require(not q.is_absolute() and '..' not in q.parts, 'unsafe relative input')
    p = (Path(root) / q).resolve()
    require(p.is_relative_to(Path(root).resolve()) and p.is_file(), 'missing/escaping input: ' + str(q))
    return p


def load_protocol(path, expected_sha):
    require(sha(path) == expected_sha, 'protocol SHA mismatch')
    p = read(path)
    require(p['schema'] == 'context-normal-experiment-v1', 'protocol schema')
    require(tuple(p['arms']) == ARMS and tuple(p['scope']['classes']) == CLASSES
            and tuple(p['scope']['conditions']) == CONDITIONS and tuple(p['scope']['seeds']) == SEEDS,
            'fixed four-arm scope changed')
    require(p['scope']['test_image_count'] == 960 and p['scope']['normal_fit_per_class'] == 50,
            'fixed cohort size changed')
    require(p['method'] == dict(ring_outer=5, ring_inner=3, donors=2, quantile=.95,
            quantile_method='ceil_order_statistic_per_image_then_across_images',
            shuffle_seed=20261025, top_pixels=2007, include_all_top_ties=True,
            empty_pixel_alarm='retain', missing_required_feature='abort', dtype='float32',
            query_chunk=32, unit_norm_tolerance=2e-5), 'method specification changed')
    for name, digest in p['runner_source_sha256'].items():
        require(sha(Path(__file__).with_name(name)) == digest, 'runner source changed: ' + name)
    return p


class Guard:
    def __init__(self, execution, protocol_sha, stage):
        require(execution.get('schema') == 'context-normal-cpu-execution-v1', 'execution schema')
        require(execution.get('protocol_sha256') == protocol_sha, 'execution protocol mismatch')
        require(execution.get('authorized') is True and execution.get('stage') == stage,
                'full matrix is NOT_AUTHORIZED; preparation alone does not execute')
        require(execution.get('device') == 'cpu' and execution.get('threads') == 1, 'CPU one-thread only')
        self.seconds = execution['max_wall_seconds']
        self.rss = execution['max_rss_bytes']
        require(type(self.seconds) is int and self.seconds > 0 and type(self.rss) is int and self.rss > 0,
                'explicit positive wall/RSS caps required')
        self.start = time.monotonic()
        self.samples = []
        signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('wall cap')))
        signal.alarm(self.seconds)
        self.check()

    def check(self):
        threads = len(list(Path('/proc/self/task').iterdir())) if Path('/proc/self/task').is_dir() else None
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)
        require(threads in (None, 1), 'runtime created extra CPU threads')
        require(rss <= self.rss, 'RSS cap exceeded')
        require(time.monotonic() - self.start <= self.seconds, 'wall cap exceeded')
        self.samples.append(dict(threads=threads, peak_rss_bytes=rss))


def metadata(protocol, root):
    """Only label-free producer metadata; do not read evaluation/index or masks."""
    for name, digest in protocol['baseline_metadata_sha256'].items():
        require(sha(safe_file(root, name)) == digest, 'baseline metadata hash mismatch: ' + name)
    m = read(safe_file(root, 'assets/manifest.json'))
    require(tuple(m['class_order']) == CLASSES, 'manifest classes changed')
    for cls in CLASSES:
        spec = m['classes'][cls]
        require(len(spec['normal_fit']) == len(spec['normal_threshold']) == 50, 'normal role size')
        sets = [set(spec[k]) for k in ('normal_fit', 'normal_threshold', 'test')]
        require(all(len(s) == len(spec[k]) for s, k in zip(sets, ('normal_fit', 'normal_threshold', 'test'))),
                'duplicate role identity')
        require(not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), 'role overlap')
    require(sum(len(m['classes'][c]['test']) for c in CLASSES) == 960, 'test cohort count')
    return m


class Features:
    def __init__(self, normal_path, protocol, manifest, test_path=None, protocol_sha=None):
        self.normal_path = Path(normal_path)
        require(sha(normal_path) == protocol['normal_bundle_sha256'], 'normal bundle hash mismatch')
        normal = read(normal_path)
        require(normal['schema'] == 'crop-feature-bundle-v1', 'normal bundle schema')
        require(normal['weight_sha256'] == protocol['weight_sha256'], 'normal weight mismatch')
        wanted = {i: c for c in CLASSES for i in manifest['classes'][c]['normal_fit']}
        self.fit = {r['image_id']: r for r in normal['images'] if r['role'] == 'normal_fit'}
        require(set(self.fit) == set(wanted) and len(self.fit) == 300, 'fit membership changed')
        for i, r in self.fit.items():
            require(r['class_name'] == wanted[i] and r['condition'] == 'clean', 'fit role/condition')
            require(r['source_image_file_sha256'] == protocol['source_image_sha256'][i], 'fit RGB identity')
        self.groups = core.exclusion_group_ids(list(self.fit.values()), protocol['known_source_groups'])
        self.tests, self.test_root, self.test_bundle_sha = {}, None, None
        if test_path is not None:
            test_path = Path(test_path)
            require(test_path.is_file(), 'FEATURES_UNAVAILABLE_NOT_RUN: test bundle missing')
            t = read(test_path)
            require(t['schema'] == 'context-normal-H-bundle-v1' and t['weight_sha256'] == protocol['weight_sha256']
                    and t['source_protocol_sha256'] == protocol['baseline_metadata_sha256']['protocol.json'],
                    'test feature producer/weight identity')
            require(protocol_sha and t['protocol_sha256'] == protocol_sha and
                    t['exporter_sha256'] == protocol['feature_export']['exporter_sha256'] and
                    t['source_code_sha256'] == protocol['test_feature_source_code_sha256'],
                    'test exporter/protocol/source identity mismatch')
            expected = {(c, i, d) for c in CLASSES for i in manifest['classes'][c]['test'] for d in CONDITIONS}
            for r in t['images']:
                k = (r['class_name'], r['image_id'], r['condition'])
                require(k not in self.tests and k in expected and r['role'] == 'test', 'test identity/role changed')
                require(r['source_image_file_sha256'] == protocol['source_image_sha256'][r['image_id']], 'test RGB identity')
                self.tests[k] = r
            require(set(self.tests) == expected, 'FEATURES_UNAVAILABLE_NOT_RUN: incomplete test cohort')
            self.test_root, self.test_bundle_sha = test_path.parent, sha(test_path)
            # Missing payloads are fatal even if that image would later retain HF.
            for r in self.tests.values():
                self._header(self.test_root, r)
        self.verified = {}

    def _header(self, root, row):
        d = row['H']; p = safe_file(root, d['path'])
        require(d['shape'] == [4, 32, 32, 384] and d['dtype'] == 'float32' and d['order'] == 'C', 'feature descriptor')
        a = np.load(p, mmap_mode='r', allow_pickle=False)
        require(a.shape == (4, 32, 32, 384) and a.dtype == np.float32 and a.flags.c_contiguous, 'H grid header')
        return p, a

    def load(self, row, test=False):
        root = self.test_root if test else self.normal_path.parent
        p, a = self._header(root, row)
        if str(p) not in self.verified:
            require(sha(p) == row['H']['sha256'], 'H file hash mismatch')
            require(hashlib.sha256(a.tobytes()).hexdigest() == row['H']['payload_sha256'], 'H payload hash mismatch')
            require(np.isfinite(a).all() and np.max(np.abs(np.linalg.norm(a.astype(np.float64), axis=-1) - 1)) <= 2e-5,
                    'invalid normalized H features')
            self.verified[str(p)] = row['H']['sha256']
        return a


def mode_result(batch, donors, arm, exclude=None):
    return core.search_two(batch, donors, mode=MODES[arm], exclude_group=exclude, q_chunk=32)


def q95(values):
    a = np.asarray(values, np.float64)
    require(a.ndim == 1 and len(a) > 0 and np.isfinite(a).all(), 'no finite quantile population')
    return float(np.sort(a)[math.ceil(.95 * len(a)) - 1])


def fit_pair_quantiles(result, center_only=False):
    require(not any(r in ('nonfinite_input', 'nonfinite_computation', 'fewer_than_two_donor_groups')
                    for r in result.reasons), 'fit qualification failed')
    valid = np.asarray(result.valid, bool)
    require(valid.any(), 'fit image has no eligible query centers')
    require(np.isfinite(result.R[valid]).all(), 'nonfinite center fit')
    if not center_only:
        require(np.isfinite(result.C[valid]).all(), 'nonfinite context fit')
    return {'t_ctr': q95(result.R[valid]), 't_ctx': None if center_only else q95(result.C[valid]),
            'valid_queries': int(valid.sum()), 'invalid_queries': int((~valid).sum())}


def supported(result, thresholds, center_only=False):
    ok = result.valid & np.isfinite(result.R) & (result.R <= thresholds['t_ctr'])
    if not center_only:
        ok &= np.isfinite(result.C) & (result.C <= thresholds['t_ctx'])
    return ok


def permutations_for(manifest):
    return core.build_permutations((c, i, 3136) for c in CLASSES for i in manifest['classes'][c]['normal_fit'])


def donors_for(cls, manifest, features, perms, guard):
    donors = []
    for image in sorted(manifest['classes'][cls]['normal_fit']):
        guard.check()
        tokens = core.describe_tokens(features.load(features.fit[image]))
        require(all(r not in ('nonfinite_input', 'nonfinite_computation', 'nonunit_center', 'nonunit_ring_token')
                    for r in tokens.reasons), 'invalid descriptor computation')
        donors.append(core.DonorImage(image, features.groups[image], tokens, perms[(cls, image)]))
    return donors


def fit(protocol, manifest, features, out, guard, protocol_sha):
    perms = permutations_for(manifest)
    result = {}
    for cls in CLASSES:
        donors = donors_for(cls, manifest, features, perms, guard)
        per_image = []
        for query in donors:
            row = {'image_id': query.image_id, 'exclusion_group': query.group_id, 'arms': {}}
            eligible = [d for d in donors if d.group_id != query.group_id]
            row['donor_images'] = len(eligible); row['donor_groups'] = len({d.group_id for d in eligible})
            require(row['donor_groups'] >= 2, 'fewer than two fit donor groups')
            for arm in ARMS[1:]:
                guard.check()
                match = mode_result(query.tokens, donors, arm, query.group_id)
                row['arms'][arm] = fit_pair_quantiles(match, arm == 'CenterNormal')
            per_image.append(row)
        result[cls] = {'per_image': per_image, 'arms': {}}
        for arm in ARMS[1:]:
            result[cls]['arms'][arm] = {'t_ctr': q95([r['arms'][arm]['t_ctr'] for r in per_image]),
                't_ctx': None if arm == 'CenterNormal' else q95([r['arms'][arm]['t_ctx'] for r in per_image])}
        write(out / (cls + '_fit.json'), result[cls])
        del donors
    permutation_records = {c: {i: p.tolist() for (cl, i), p in perms.items() if cl == c} for c in CLASSES}
    write(out / 'permutations.json', permutation_records)
    write(out / 'thresholds.json', result)
    guard.check()
    write(out / 'receipt.json', dict(status='FIT_COMPLETE_NOT_EVALUATED', protocol_sha256=protocol_sha,
        feature_sha256=features.verified, artifacts={p.name: sha(p) for p in out.iterdir() if p.is_file()},
        actual_resources=guard.samples, seconds=time.monotonic()-guard.start, source_groups=features.groups,
        new_encoder_forwards=0, test_features_read=False, GT_read=False))


def hf_map_and_score(raw, parameters):
    require(raw.shape == (3, 448, 448) and raw.dtype == np.float32 and np.isfinite(raw).all(), 'invalid raw map')
    scales = parameters['scales']
    require(scales['W']['iqr'] > 0 and scales['H']['iqr'] > 0, 'invalid original IQR')
    h = (np.float32(.5) * raw[0] / scales['W']['iqr'] + np.float32(.5) * raw[1] / scales['H']['iqr']).astype(np.float32)
    f = h.astype(np.float64).ravel()
    top, peak = float(np.partition(f, len(f)-2007)[-2007:].mean()), float(f.max())
    p = parameters['arms']['HiFusion']
    require(p['top']['iqr'] > 0 and p['max']['iqr'] > 0, 'invalid original score IQR')
    score = max((top-p['top']['median'])/p['top']['iqr'], (peak-p['max']['median'])/p['max']['iqr'])
    return h, score


def canvas_boxes(native_wh):
    w, h = native_wh
    require(type(w) is int and type(h) is int and min(w, h) > 0, 'native dimensions')
    cw, ch = round(4*w/7), round(4*h/7)
    return [tuple(round(v*448/(w if j % 2 == 0 else h)) for j, v in enumerate((x, y, x+cw, y+ch)))
            for y in (0, h-ch) for x in (0, w-cw)]


def baseline_group(root, cls, seed, manifest, guard, protocol):
    folder = Path(root) / 'groups' / f'{cls}_s{seed}'
    require(sha(Path(root)/'score_receipt.json') == protocol['baseline_metadata_sha256']['score_receipt.json'],
            'root score receipt is not frozen')
    parent = read(Path(root)/'score_receipt.json')
    require(parent['status'] in ('SCORES_SEALED','COMPLETE_SEALED','COMPLETE_VERIFIED'), 'root score status')
    binding = parent['groups'][f'{cls}_s{seed}']
    require(binding['receipt']==f'groups/{cls}_s{seed}/score_receipt.json' and
            sha(folder/'score_receipt.json')==binding['sha256'], 'group receipt is not bound to frozen root')
    receipt = read(folder/'score_receipt.json')
    require(receipt['status']=='SCORES_SEALED' and
            receipt['protocol_sha256']==protocol['baseline_metadata_sha256']['protocol.json'] and
            receipt['source_sha256']==parent['source_sha256'], 'group source/protocol/status mismatch')
    for name in ('index.json', 'scores.json', 'parameters.json', 'rawmaps.npy'):
        guard.check(); require(sha(safe_file(folder, name)) == receipt['artifacts'][name], 'raw input seal mismatch')
    index, scores, parameters = [read(folder/(n+'.json')) for n in ('index', 'scores', 'parameters')]
    arrays = np.load(folder/'rawmaps.npy', mmap_mode='r', allow_pickle=False)
    require(arrays.shape == (len(index), 3, 448, 448) and arrays.dtype == np.float32, 'raw layout')
    expected = {(role, 'clean', i) for role in ('normal_fit', 'normal_threshold') for i in manifest['classes'][cls][role]}
    expected |= {('test', d, i) for d in CONDITIONS for i in manifest['classes'][cls]['test']}
    lookup = {}
    for n, (r, s) in enumerate(zip(index, scores)):
        require(set(r) == {'class_name','condition','group','image','seed'}, 'index field allowlist')
        require(set(s) == set(r) | {'index','scores'} and all(s[k] == v for k,v in r.items()) and s['index']==n, 'score identity')
        require(r['class_name']==cls and r['seed']==seed, 'baseline group identity')
        k = (r['group'], r['condition'], r['image'])
        require(k not in lookup and k in expected, 'baseline duplicate/unexpected')
        lookup[k] = (n, s['scores']['HiFusion'])
    require(len(index)==len(scores)==len(expected) and set(lookup)==expected, 'baseline coverage')
    return arrays, lookup, parameters


def authenticate_export(execution, protocol, protocol_sha, test_path, manifest):
    """Authenticate the producer -> preflight -> normal parity -> H bundle chain."""
    receipts = {}
    paths = {}
    for name, status in [('export_receipt','EXPORT_COMPLETE'),('parity_receipt','PASS_PARITY'),
                         ('export_preflight_receipt','PREFLIGHT_PASS')]:
        pin = execution.get(name)
        require(isinstance(pin,dict) and set(pin)=={'path','sha256'}, 'missing export lineage pin: '+name)
        path = Path(pin['path'])
        require(path.is_absolute() and sha(path)==pin['sha256'], 'export lineage receipt SHA mismatch')
        r = read(path)
        require(r['status']==status and r['protocol_sha256']==protocol_sha and
                r['exporter_sha256']==protocol['feature_export']['exporter_sha256'], 'export lineage identity mismatch')
        receipts[name], paths[name] = r, path
    exported, parity, preflight = [receipts[n] for n in ('export_receipt','parity_receipt','export_preflight_receipt')]
    require(exported['bundle_sha256']==sha(test_path), 'export receipt does not bind test bundle')
    require(exported['runtime_versions']==parity['runtime_versions'] and
            read(test_path)['lineage']['runtime_versions']==parity['runtime_versions'],
            'export/parity/bundle runtime versions differ')
    require(exported['parity_receipt_sha256']==execution['parity_receipt']['sha256'], 'normal parity chain missing')
    for r in (exported,parity):
        require(r['preflight_receipt_sha256']==execution['export_preflight_receipt']['sha256'] and
                r['preflight_manifest_sha256']==preflight['preflight_manifest_sha256'] and
                r['plan_sha256']==preflight['plan_sha256'], 'preflight chain mismatch')
    parity_path = paths['parity_receipt'].parent/'parity.json'
    require(sha(parity_path)==parity['parity_sha256'], 'parity result SHA mismatch')
    result = read(parity_path)
    require(result['status']=='PASS_PARITY' and result['atol']==2e-5 and result['rtol']==0 and
            result['encoder_views']==48, 'normal numerical parity did not pass')
    expected = [i for c in CLASSES for i in sorted(manifest['classes'][c]['normal_fit'])[:2]]
    require([r['image_id'] for r in result['images']]==expected, 'normal numerical parity cohort mismatch')
    require(all(math.isfinite(r['max_abs_error']) and 0<=r['max_abs_error']<=2e-5 for r in result['images']),
            'normal numerical parity error exceeded')
    preflight_path = paths['export_preflight_receipt'].parent/'preflight_manifest.json'
    require(sha(preflight_path)==preflight['preflight_manifest_sha256'], 'export preflight manifest SHA mismatch')
    pre = read(preflight_path)
    require(pre['protocol_sha256']==protocol_sha and pre['plan_sha256']==preflight['plan_sha256'] and
            pre['normal_bundle']['sha256']==protocol['normal_bundle_sha256'], 'preflight source identity mismatch')
    expected_test = {(c,i,d) for c in CLASSES for i in manifest['classes'][c]['test'] for d in CONDITIONS}
    keys = [(x['class_name'],x['image_id'],x['condition']) for x in pre['images']]
    require(len(keys)==len(expected_test) and set(keys)==expected_test, 'preflight test cohort mismatch')
    require([x['image_id'] for x in pre['parity_images']]==expected, 'preflight normal parity membership')
    for x in pre['images']+pre['parity_images']:
        require(x['source_image_file_sha256']==protocol['source_image_sha256'][x['image_id']], 'preflight RGB identity mismatch')
    for x,y in zip(result['images'],pre['parity_images']):
        require(x['baseline_payload_sha256']==y['baseline_H']['payload_sha256'], 'parity baseline feature mismatch')
    return {k:execution[k]['sha256'] for k in receipts}


def load_fit(fit_root, protocol_sha, manifest):
    receipt = read(fit_root/'receipt.json')
    require(receipt['status']=='FIT_COMPLETE_NOT_EVALUATED' and receipt['protocol_sha256']==protocol_sha,
            'missing authenticated full-fit receipt')
    for name, digest in receipt['artifacts'].items():
        require(sha(safe_file(fit_root, name)) == digest, 'fit artifact hash mismatch')
    thresholds = read(fit_root/'thresholds.json')
    stored = read(fit_root/'permutations.json')
    perms = permutations_for(manifest)
    require(set(thresholds) == set(CLASSES) and set(stored) == set(CLASSES), 'fit class coverage')
    for cls in CLASSES:
        require(set(stored[cls]) == set(manifest['classes'][cls]['normal_fit']), 'permutation membership')
        require(set(thresholds[cls]['arms']) == set(ARMS[1:]), 'fit arm coverage')
        require({r['image_id'] for r in thresholds[cls]['per_image']} == set(manifest['classes'][cls]['normal_fit'])
                and len(thresholds[cls]['per_image']) == 50, 'full LOIO fit membership')
        for image, perm in stored[cls].items():
            require(np.array_equal(perm, perms[(cls, image)]), 'frozen permutation mismatch')
        for arm, t in thresholds[cls]['arms'].items():
            require(math.isfinite(t['t_ctr']) and t['t_ctr'] >= 0, 'invalid fit threshold')
            require(t['t_ctx'] is None if arm=='CenterNormal' else
                    math.isfinite(t['t_ctx']) and t['t_ctx'] >= 0, 'context threshold semantics')
    return thresholds, perms


def json_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def predict(protocol, manifest, features, out, guard, protocol_sha, root, fit_root):
    thresholds, perms = load_fit(fit_root, protocol_sha, manifest)
    pixel = protocol['pixel_thresholds']['values']
    decisions, query_conditions, witness_records = 0, 0, 0
    with gzip.open(out/'decisions.jsonl.gz', 'wt') as decision_file, gzip.open(out/'matches.jsonl.gz', 'wt') as match_file:
        for cls in CLASSES:
            donors = donors_for(cls, manifest, features, perms, guard)
            by_seed = {seed: baseline_group(root, cls, seed, manifest, guard, protocol) for seed in SEEDS}
            for seed, (raw, lookup, params) in by_seed.items():
                normal_maxima = [float(hf_map_and_score(raw[lookup[('normal_threshold','clean',i)][0]], params)[0].max())
                                  for i in manifest['classes'][cls]['normal_threshold']]
                require(sorted(normal_maxima)[48] == pixel[f'{cls}_s{seed}']['HF'], 'pixel rank49 parity failure')
            for image in sorted(manifest['classes'][cls]['test']):
                for condition in CONDITIONS:
                    guard.check()
                    row = features.tests[(cls,image,condition)]
                    boxes = canvas_boxes(row['native_wh'])
                    require([list(x) for x in boxes] == row['canvas_boxes'], 'export/canonical canvas geometry mismatch')
                    # Authenticate every required payload, including non-alert images.
                    grid = features.load(row, test=True)
                    observations, union = {}, set()
                    for seed, (raw, lookup, params) in by_seed.items():
                        index, old_score = lookup[('test', condition, image)]
                        hf, score = hf_map_and_score(raw[index], params)
                        tau = params['arms']['HiFusion']['threshold']
                        require(np.isclose(score, old_score, atol=2e-5, rtol=2e-5)
                                and (score>tau)==(old_score>tau), 'original HF score/decision parity failure')
                        pred = bool(old_score > tau)
                        ptau = pixel[f'{cls}_s{seed}']['HF']
                        if pred:
                            witness = core.witness_cells(hf, ptau, np.asarray(boxes, np.int32))
                        else:
                            witness = dict(eligible=False,reason='baseline_negative',cells=[],
                                witness_pixels=0, positive_pixels=int((hf>ptau).sum()))
                        if witness['eligible']:
                            union.update(tuple(c) for c in witness['cells'])
                        observations[seed] = dict(witness=witness, G_HF=pred, score=old_score,
                            image_threshold=tau, pixel_threshold=ptau,
                            HF_map_sha256=hashlib.sha256(hf.tobytes()).hexdigest())
                    cells = sorted(union)
                    lookup_cells = {c:i for i,c in enumerate(cells)}
                    matches, supports = {}, {}
                    if cells:
                        tokens = core.describe_tokens(grid, np.asarray(cells, np.int32))
                        require(not any(r in ('nonfinite_input','nonfinite_computation','nonunit_center','nonunit_ring_token')
                                        for r in tokens.reasons), 'query descriptor computation failure')
                        for arm in ARMS[1:]:
                            match = mode_result(tokens, donors, arm)
                            matches[arm] = match
                            supports[arm] = supported(match, thresholds[cls]['arms'][arm], arm=='CenterNormal')
                            records = match.to_dict()
                            for i, cell in enumerate(cells):
                                json_line(match_file, dict(class_name=cls,image_id=image,condition=condition,
                                    arm=arm,cell=list(cell),C=None if arm=='CenterNormal' else records['C'][i],
                                    R=records['R'][i],valid=records['valid'][i],reason=records['reasons'][i],
                                    donors=records['donors'][i],supported=bool(supports[arm][i]),
                                    feature_file_sha256=row['H']['sha256']))
                                witness_records += 1
                    for seed, obs in observations.items():
                        w = obs['witness']
                        witness_hash = hashlib.sha256(json.dumps(w,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                        for arm in ARMS:
                            if arm=='HF':
                                outcome = dict(V=False,G_new=obs['G_HF'],reason='original_HF')
                            else:
                                support = {c:bool(supports[arm][lookup_cells[c]]) for c in cells} if cells else {}
                                outcome = core.veto_decision(obs['G_HF'], w, support)
                            require(not outcome['G_new'] or obs['G_HF'], 'veto introduced new alarm')
                            json_line(decision_file, dict(class_name=cls,image_id=image,condition=condition,
                                seed=seed,arm=arm,G_HF=obs['G_HF'],**outcome,HF_score=obs['score'],
                                image_threshold=obs['image_threshold'],pixel_threshold=obs['pixel_threshold'],
                                HF_map_sha256=obs['HF_map_sha256'],witness=w,witness_sha256=witness_hash,
                                feature_file_sha256=row['H']['sha256'],raw_heatmap_unchanged=True,
                                final_binary_map='G_new * original_HF_pixel_mask'))
                            decisions += 1
                    query_conditions += 1
            del by_seed, donors
    expected_conditions = sum(len(manifest['classes'][c]['test']) for c in CLASSES)*len(CONDITIONS)
    require(decisions==expected_conditions*len(SEEDS)*len(ARMS) and query_conditions==expected_conditions,
            'incomplete four-arm matrix')
    guard.check()
    write(out/'receipt.json',dict(status='PREDICTIONS_SEALED_NOT_EVALUATED',protocol_sha256=protocol_sha,
        normal_bundle_sha256=protocol['normal_bundle_sha256'],test_bundle_sha256=features.test_bundle_sha,
        fit_receipt_sha256=sha(fit_root/'receipt.json'),feature_sha256=features.verified,
        artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()},decisions=decisions,
        unique_image_conditions=query_conditions,match_records=witness_records,actual_resources=guard.samples,
        seconds=time.monotonic()-guard.start,GT_read=False,metrics_computed=False,new_encoder_forwards=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('plan','fit','predict'), default='plan')
    ap.add_argument('--protocol', required=True); ap.add_argument('--protocol-sha256', required=True)
    ap.add_argument('--baseline-root', required=True); ap.add_argument('--normal-bundle')
    ap.add_argument('--test-bundle'); ap.add_argument('--fit-root'); ap.add_argument('--execution')
    ap.add_argument('--execution-sha256'); ap.add_argument('--execute-matrix', action='store_true')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    p = load_protocol(args.protocol, args.protocol_sha256)
    m = metadata(p, Path(args.baseline_root))
    out = Path(args.output)
    require(not out.exists(), 'refuse overwrite')
    require(not out.resolve().is_relative_to(Path(args.baseline_root).resolve()), 'output inside frozen baseline')
    if args.stage == 'plan':
        out.mkdir(parents=True)
        write(out/'receipt.json', dict(status='PREPARED_NOT_RUN', protocol_sha256=args.protocol_sha256,
            arms=ARMS, test_unique_images=960, test_unique_image_conditions=3840,
            image_decisions=46080, full_fit_run=False, predictions_run=False, new_gpu_jobs=0,
            new_encoder_forwards=0, missing_dependency='authenticated test H bundle, full-fit and execution receipts'))
        return
    require(args.execute_matrix and args.execution and args.execution_sha256, 'explicit full CPU matrix execution missing')
    require(sha(args.execution)==args.execution_sha256, 'execution SHA mismatch')
    execution = read(args.execution)
    guard = Guard(execution, args.protocol_sha256, args.stage)
    require(args.normal_bundle, 'normal bundle required')
    if args.stage == 'predict':
        require(args.test_bundle and args.fit_root, 'FEATURES_UNAVAILABLE_NOT_RUN: test bundle/fit receipt required')
        require(sha(args.test_bundle)==execution.get('test_bundle_sha256') and
                sha(Path(args.fit_root)/'receipt.json')==execution.get('fit_receipt_sha256'),
                'execution must pin test bundle and fit receipt')
        authenticate_export(execution, p, args.protocol_sha256, args.test_bundle, m)
    features = Features(args.normal_bundle, p, m, args.test_bundle if args.stage=='predict' else None,
                        args.protocol_sha256)
    for input_root in [features.normal_path.parent,features.test_root,
                       Path(args.fit_root) if args.fit_root else None]:
        require(input_root is None or not out.resolve().is_relative_to(Path(input_root).resolve()),
                'output inside immutable input root')
    out.mkdir(parents=True)
    try:
        # Preserve the exact separately sealed execution/resource and lineage pins
        # as a hashed prediction/fit artifact, so later audits can replay them.
        (out/'execution.json').write_bytes(Path(args.execution).read_bytes())
        require(sha(out/'execution.json') == args.execution_sha256, 'execution changed after validation')
        if args.stage == 'fit':
            fit(p, m, features, out, guard, args.protocol_sha256)
        else:
            predict(p, m, features, out, guard, args.protocol_sha256, Path(args.baseline_root), Path(args.fit_root))
        signal.alarm(0)
    except BaseException as e:
        write(out/'failure.json', dict(status='FAILED_NOT_COMPLETE', error=type(e).__name__, message=str(e),
            seconds=time.monotonic()-guard.start, partial_outputs_preserved=True))
        raise


if __name__ == '__main__':
    main()
