"""Frozen two-layer correspondence validation: preflight, bounded rebuild, prepare.

Query RGB features may be cached before normal calibration; this module never
decodes a GT mask. Native query maps and efficacy are evaluated by a separate
hash-bound evaluator after prepare has sealed the normal-only parameters.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for _key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS']:
    os.environ[_key] = '2'
import numpy as np

ARMS = ['deep_hard', 'deep_soft05', 'deep_soft08', 'mid_hard',
        'independent_mean', 'concat', 'deep_to_mid', 'mid_to_deep', 'shuffled']
PRIMITIVES = ['deep_min', 'mid_min', 'mid_at_deep', 'deep_at_mid',
              'mid_at_shuffle', 'concat']
INDEX_NAMES = ['index_deep', 'index_mid', 'index_concat']
GAP_NAMES = ['gap_deep', 'gap_mid', 'gap_concat']
PREP_FILES = {'thresholds.json', 'image_gates.json', 'normal_profiles.json',
              'cal_loo.json'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def check_time(start, limit):
    assert time.monotonic() - start < limit, 'WALL_BUDGET'


def outputs(directory):
    return {p.name: sha(p) for p in directory.iterdir() if p.is_file()}


def expected_forwards(cohort, sentinels):
    return 8 * len(cohort['reference_identities']) + 4 * len(cohort['samples']) + 5 * len(sentinels)


def permutation(n, class_name, seed):
    assert n > 1
    salt = f'crosslayer-sham-v1|{class_name}|{seed}'
    offset = 1 + int(hashlib.sha256(salt.encode()).hexdigest()[:16], 16) % (n - 1)
    return (np.arange(n, dtype=np.int64) + offset) % n, offset


def setup(path):
    p = read(path)
    assert p['status'] == 'FROZEN' and sha(__file__) == p['runner_sha256']
    assert p['arms'] == ARMS and p['classes'] == ['cashew', 'pcb1']
    assert p['seeds'] == [17, 29, 43] and p['alpha'] == .001
    cp = Path(path).parent / 'cohort.json'
    assert sha(cp) == p['cohort_sha256']
    c = read(cp)
    assert len(c['samples']) == len({r['image'] for r in c['samples']}) == 160
    for cls in p['classes']:
        rows = [r for r in c['samples'] if r['class_name'] == cls]
        assert {role: sum(r['role'] == role for r in rows) for role in ['fit', 'cal', 'query']} == {'fit': 16, 'cal': 16, 'query': 48}
        assert sum(bool(r['label']) for r in rows) == 24
        assert all(len(c['references_by_seed'][cls][str(seed)]) == 4 for seed in p['seeds'])
    for f, h in p['bound_files'].items():
        assert sha(f) == h, f
    for rec in p['helper_sources'].values():
        assert sha(rec['path']) == rec['sha256'], rec['path']
    old = {r['image']: r for r in read(p['old_cache_manifest']) if r['class_name'] in p['classes']}
    assert len(p['sentinel_ids']) == len(set(p['sentinel_ids'])) == 4
    assert all(old[i]['role'] in ['fit', 'cal'] for i in p['sentinel_ids'])
    count = expected_forwards(c, p['sentinel_ids'])
    assert count == 852 and count <= p['resources']['forward_cap'] <= 1000
    p['_protocol_sha256'] = sha(path)
    return p, c, old


def preflight(env, out):
    from PIL import Image
    p, c, old = env
    start = time.monotonic()
    root = Path(p['raw_root'])
    records = {r['image']: r for r in c['historical_exclusions'] + c['reference_identities'] + c['samples']}
    actual = []
    for image, row in sorted(records.items()):
        f = root / image
        a = row['image_audit']
        assert f.stat().st_size == a['bytes'] and sha(f) == a['sha256'], image
        with Image.open(f) as im:
            rgb = np.asarray(im.convert('RGB'))
            assert list(im.size) == a['size_wh'], image
        digest = hashlib.sha256(str(rgb.shape).encode() + rgb.tobytes()).hexdigest()
        actual.append(dict(image=image, file_sha256=a['sha256'], canonical_rgb_sha256=digest, native_wh=a['size_wh']))
        check_time(start, p['resources']['preflight_seconds'])
    lookup = {r['image']: r for r in actual}
    excluded = {r['image'] for r in c['historical_exclusions'] + c['reference_identities']}
    blocked = {lookup[i]['canonical_rgb_sha256'] for i in excluded}
    new = [lookup[r['image']]['canonical_rgb_sha256'] for r in c['samples']]
    assert len(set(new)) == 160 and not set(new) & blocked
    gt = []
    for row in c['samples']:
        if row['mask']:
            f = root / row['mask']
            a = row['mask_file_metadata']
            assert f.stat().st_size == a['bytes'] and sha(f) == a['sha256']
            gt.append(dict(path=row['mask'], sha256=a['sha256'], bytes=a['bytes']))
    sentinels = []
    for image in p['sentinel_ids']:
        r = old[image]
        f = Path(p['old_cache']) / r['file']
        assert sha(f) == r['sha256']
        with np.load(f) as z:
            assert z['views'].shape[:2] == (3, 4)
            assert z['views'].shape[2:] == z['keep'].shape == tuple(z['grid_hw'])
            assert np.isfinite(z['views']).all() and z['views'].min() >= 0
            sentinels.append(dict(image=image, file=r['file'], sha256=r['sha256'],
                                  original_hw=z['original_hw'].tolist(), grid_hw=z['grid_hw'].tolist()))
    save(out / 'identities.json', actual)
    save(out / 'receipt.json', dict(status='PREFLIGHT_PASS', protocol_sha256=p['_protocol_sha256'],
         cohort_sha256=p['cohort_sha256'], runner_sha256=sha(__file__), verified_rgb=len(actual),
         new_sources=160, references=len(c['reference_identities']), canonical_identity_disjoint=True,
         canonical_convention='SHA256(str(np.asarray(PIL RGB).shape).encode()+RGB.tobytes())',
         gt_hashed_not_decoded=gt, sentinels=sentinels, gt_decodes=0, model_forwards=0,
         planned_forwards=expected_forwards(c, p['sentinel_ids']), elapsed_seconds=time.monotonic()-start,
         output_sha256=outputs(out)))


def cross_distances_numpy(qd, qm, bd, bm, scales, perm):
    """Independent small-array reference used by the synthetic selftest."""
    dd = np.maximum(((qd[:, None, :] - bd[None, :, :]) ** 2).sum(2) / 2, 0)
    dm = np.maximum(((qm[:, None, :] - bm[None, :, :]) ** 2).sum(2) / 2, 0)
    ij = np.arange(len(qd))
    jd, jm = dd.argmin(1), dm.argmin(1)
    joint = .5 * (dd / scales[0] + dm / scales[1])
    jc = joint.argmin(1)
    return dict(deep_min=dd[ij, jd], mid_min=dm[ij, jm], mid_at_deep=dm[ij, jd],
                deep_at_mid=dd[ij, jm], mid_at_shuffle=dm[ij, perm[jd]],
                concat=joint[ij, jc], index_deep=jd, index_mid=jm, index_concat=jc,
                gap_deep=np.partition(dd, 1, axis=1)[:,1]-dd[ij,jd],
                gap_mid=np.partition(dm, 1, axis=1)[:,1]-dm[ij,jm],
                gap_concat=np.partition(joint, 1, axis=1)[:,1]-joint[ij,jc])


def distances_gpu(qd, qm, bank, scales, torch, complete=True, device='cuda'):
    """FP64 distances and argmins on the saved FP32 unit feature vectors.

    Only query rows are chunked. torch.min therefore always resolves exact ties
    by the earliest row of the complete, canonical bank. Selecting an almost
    tied deep neighbour in FP32 can produce a large middle residual change;
    higher precision is used for selection itself, not merely for fusion.
    """
    result = {k: [] for k in (PRIMITIVES + INDEX_NAMES + GAP_NAMES if complete else ['deep_min', 'mid_min'])}
    bd, bm, nd, nm, perm = bank
    for start in range(0, len(qd), 128):
        d = torch.from_numpy(np.ascontiguousarray(qd[start:start+128])).to(device=device, dtype=torch.float64)
        m = torch.from_numpy(np.ascontiguousarray(qm[start:start+128])).to(device=device, dtype=torch.float64)
        dd = torch.clamp_min((d*d).sum(1, keepdim=True) + nd[None] - 2 * (d @ bd.T), 0) * .5
        dm = torch.clamp_min((m*m).sum(1, keepdim=True) + nm[None] - 2 * (m @ bm.T), 0) * .5
        vd, jd = dd.min(1)
        vm, jm = dm.min(1)
        values = dict(deep_min=vd, mid_min=vm)
        if complete:
            ix = torch.arange(len(d), device=d.device)
            joint = .5 * (dd/scales[0] + dm/scales[1])
            vc, jc = joint.min(1)
            values.update(mid_at_deep=dm[ix, jd], deep_at_mid=dd[ix, jm],
                          mid_at_shuffle=dm[ix, perm[jd]], concat=vc,
                          index_deep=jd, index_mid=jm, index_concat=jc,
                          gap_deep=torch.topk(dd, 2, dim=1, largest=False, sorted=True).values[:,1]-vd,
                          gap_mid=torch.topk(dm, 2, dim=1, largest=False, sorted=True).values[:,1]-vm,
                          gap_concat=torch.topk(joint, 2, dim=1, largest=False, sorted=True).values[:,1]-vc)
        for key, val in values.items():
            result[key].append(val.cpu().numpy())
    return {k: np.concatenate(v) for k, v in result.items()}


def model_signature(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rebuild(env, out):
    p, c, old = env
    start = time.monotonic()
    source, raw = Path(p['source_root']), Path(p['raw_root'])
    previous = read(p['preflight_receipt'])
    assert previous['status'] == 'PREFLIGHT_PASS' and previous['protocol_sha256'] == p['_protocol_sha256']
    assert previous['cohort_sha256'] == p['cohort_sha256'] and previous['runner_sha256'] == sha(__file__)
    # A second directory must not reset the forward counter for this protocol.
    # A failed claimed production run is retained and cannot auto-restart.
    save(Path(p['run_root'])/'encoder_claim.json', dict(protocol_sha256=p['_protocol_sha256'],
         runner_sha256=sha(__file__), output=str(out.resolve()), planned_forwards=852,
         forward_cap=p['resources']['forward_cap'], policy='ONE_PRODUCTION_REBUILD_NO_AUTOMATIC_RESTART'))
    sys.path.insert(0, str(source / 'scripts/p1'))
    from run_rotref_minimal import load_frozen_model, verify_transferred_pins
    from trace_core import normalize_features, nearest
    import cv2
    import faiss
    import torch
    verify_transferred_pins()
    assert torch.cuda.is_available()
    os.environ['XFORMERS_DISABLED'] = '1'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    model = load_frozen_model('cuda:0', read(source / 'research/p1/configs/rotation_diagnostic.json'))
    assert not model.half_precision and len(model.model.blocks) == 12
    assert model.model.num_register_tokens == 0 and not model.model.training
    assert all(not x.requires_grad for x in model.model.parameters())
    from src.utils import rotate_image
    state_before = model_signature(model.model)
    torch.cuda.reset_peak_memory_stats()
    for d in ['features', 'maps', 'banks']:
        (out / d).mkdir()
    count = 0
    encoder_seconds = 0.
    matching_seconds = 0.
    manifests, bank_rows, scale_rows = [], [], []
    sentinel_checks, api_checks, nearest_checks = [], [], []

    def reserve(reason):
        nonlocal count
        assert count < p['resources']['forward_cap']
        check_time(start, p['resources']['gpu_seconds'])
        count += 1
        with (out / 'forward_ledger.jsonl').open('a') as f:
            f.write(json.dumps(dict(forward=count, reason=reason, event='RESERVED_BEFORE_ENCODER')) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def extract(tensor, reason, legacy=False):
        nonlocal encoder_seconds
        reserve(reason)
        torch.cuda.synchronize()
        t = time.monotonic()
        if legacy:
            value = model.extract_features(tensor)
        else:
            with torch.inference_mode():
                layers = model.model.get_intermediate_layers(tensor.unsqueeze(0).to(model.device), n=[5, 11], reshape=False, return_class_token=False, norm=True)
            assert len(layers) == 2
            value = tuple(x[0].cpu().numpy() for x in layers)
        torch.cuda.synchronize()
        encoder_seconds += time.monotonic() - t
        assert all(np.isfinite(x).all() for x in (value if isinstance(value, tuple) else [value]))
        assert torch.cuda.max_memory_allocated() <= p['resources']['gpu_bytes']
        check_time(start, p['resources']['gpu_seconds'])
        return value

    def rgb(image):
        im = cv2.imread(str(raw / image))
        assert im is not None
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def matched(qd, qm, bank, scales, complete=True):
        nonlocal matching_seconds
        torch.cuda.synchronize()
        ts = time.monotonic()
        with torch.inference_mode():
            result = distances_gpu(qd, qm, bank, scales, torch, complete)
        torch.cuda.synchronize()
        matching_seconds += time.monotonic() - ts
        assert all(np.isfinite(v).all() for v in result.values())
        assert all(v.min() >= 0 for v in result.values())
        assert torch.cuda.max_memory_allocated() <= p['resources']['gpu_bytes']
        check_time(start, p['resources']['gpu_seconds'])
        return result

    try:
        for cls in p['classes']:
            refs = {}
            ref_geometry = {}
            for row in (r for r in c['reference_identities'] if r['class_name'] == cls):
                image = row['image']
                assert sha(raw/image) == row['image_audit']['sha256']
                im = rgb(image)
                for angle in range(0, 360, 45):
                    t, grid = model.prepare_image(rotate_image(im, angle) if angle else im)
                    mid, deep = extract(t, f'reference|{image}|{angle}')
                    assert mid.shape == deep.shape == (int(np.prod(grid)), 384)
                    refs[image, angle] = (normalize_features(deep), normalize_features(mid))
                    ref_geometry[image, angle] = dict(grid_hw=list(grid), original_hw=list(im.shape[:2]))
            banks = {}
            bank_cpu = {}
            for seed in p['seeds']:
                order = [(image, a) for image in c['references_by_seed'][cls][str(seed)] for a in range(0, 360, 45)]
                bd = np.concatenate([refs[k][0] for k in order])
                bm = np.concatenate([refs[k][1] for k in order])
                perm, offset = permutation(len(bd), cls, seed)
                blocks = []
                total = 0
                for image, angle in order:
                    n = len(refs[image, angle][0])
                    blocks.append(dict(image=image, angle=angle, offset=total, count=n, **ref_geometry[image, angle]))
                    total += n
                assert total == len(bd) and np.all(perm != np.arange(total))
                bf = out/'banks'/f'{cls}_{seed}.npz'
                np.savez_compressed(bf, deep=bd, mid=bm, middle_permutation=perm)
                bank_rows.append(dict(class_name=cls, seed=seed, file=str(bf.relative_to(out)), sha256=sha(bf),
                                      rows=total, blocks=blocks, shuffle_offset=offset,
                                      shuffle_sha256=hashlib.sha256(perm.tobytes()).hexdigest(), fixed_points=0))
                td = torch.from_numpy(bd).to(device='cuda', dtype=torch.float64)
                tm = torch.from_numpy(bm).to(device='cuda', dtype=torch.float64)
                banks[seed] = (td, tm, (td*td).sum(1), (tm*tm).sum(1), torch.from_numpy(perm).cuda())
                bank_cpu[seed] = (bd, bm)
            del refs
            rows = [r for r in c['samples'] if r['class_name'] == cls]
            rows = sorted(rows, key=lambda r: ({'fit': 0, 'cal': 1, 'query': 2}[r['role']], r['image']))
            sentinel_rows = [dict(image=i, class_name=cls, token=old[i]['token'], role='sentinel')
                             for i in p['sentinel_ids'] if old[i]['class_name'] == cls]
            fit_records = []
            encoded = {}

            def encode_row(row):
                image = row['image']
                expected = old[image]['rgb_sha256'] if row['role'] == 'sentinel' else row['image_audit']['sha256']
                assert sha(raw/image) == expected
                im = rgb(image)
                t, grid = model.prepare_image(im)
                mids, deeps = [], []
                raw_deep = None
                for k in range(4):
                    tk = torch.rot90(t, k, (1, 2)).contiguous()
                    mid, deep = extract(tk, f'{row["role"]}|{image}|{k}')
                    assert mid.shape == deep.shape == (int(np.prod(grid)), 384)
                    if k == 0:
                        raw_deep = deep
                        if row['role'] == 'sentinel':
                            legacy = extract(tk, f'legacy_api_parity|{image}', legacy=True)
                            err = float(np.max(np.abs(legacy.astype(np.float64)-deep.astype(np.float64))))
                            assert err <= 2e-5
                            api_checks.append(dict(image=image, max_feature_error=err, shape=list(deep.shape)))
                    mids.append(normalize_features(mid))
                    deeps.append(normalize_features(deep))
                np.random.seed(0)
                keep = np.asarray(model.compute_background_mask(raw_deep, grid, threshold=10, masking_type=True), bool).reshape(grid)
                assert keep.sum() >= 64
                path = out/'features'/(row['token']+'.npz')
                np.savez_compressed(path, mid=np.asarray(mids), deep=np.asarray(deeps), keep=keep,
                                    grid_hw=np.asarray(grid), original_hw=np.asarray(im.shape[:2]))
                record = dict(**row, feature_file=str(path.relative_to(out)), feature_sha256=sha(path), rgb_sha256=expected)
                encoded[image] = record
                return record

            for row in (r for r in rows if r['role'] == 'fit'):
                rec = encode_row(row)
                with np.load(out/rec['feature_file']) as z:
                    for seed in p['seeds']:
                        means = []
                        for k in range(4):
                            result = matched(z['deep'][k], z['mid'][k], banks[seed], [1., 1.], False)
                            means.append([float(result['deep_min'].astype(np.float64).mean()), float(result['mid_min'].astype(np.float64).mean())])
                        fit_records.append(dict(image=row['image'], class_name=cls, seed=seed,
                                                per_view_mean=means, per_image_mean=np.mean(means, axis=0).tolist()))
            scales = {}
            for seed in p['seeds']:
                rr = [r for r in fit_records if r['seed'] == seed]
                assert len(rr) == 16
                value = np.median(np.asarray([r['per_image_mean'] for r in rr]), axis=0)
                assert np.isfinite(value).all() and (value > 1e-12).all(), 'INVALID_NORMAL_SCALE'
                scales[seed] = value
                scale_rows.append(dict(class_name=cls, seed=seed, deep=float(value[0]), mid=float(value[1]),
                                       fit_ids=[r['image'] for r in rr], image_records=rr))
            # Seal each class's fit scalars before encoding its cal/query images.
            fit_seal = dict(class_name=cls, status='NORMAL_FIT_SCALES_SEALED', gt_decodes=0,
                            query_encoded=0, protocol_sha256=p['_protocol_sha256'],
                            scales=[r for r in scale_rows if r['class_name'] == cls],
                            bank_sha256={str(r['seed']):r['sha256'] for r in bank_rows if r['class_name'] == cls},
                            fit_feature_sha256={r['image']: encoded[r['image']]['feature_sha256'] for r in rows if r['role'] == 'fit'},
                            model_forwards_so_far=count)
            save(out/f'fit_seal_{cls}.json', fit_seal)
            for ri, row in enumerate(rows + sentinel_rows):
                rec = encoded.get(row['image']) or encode_row(row)
                with np.load(out/rec['feature_file']) as z:
                    grid, hw, keep = tuple(z['grid_hw']), z['original_hw'], z['keep']
                    arrays = {k: [] for k in PRIMITIVES + INDEX_NAMES + GAP_NAMES}
                    for seed in p['seeds']:
                        per_seed = {k: [] for k in arrays}
                        for k in range(4):
                            result = matched(z['deep'][k], z['mid'][k], banks[seed], scales[seed])
                            if ri == 0:
                                for layer, key in [('deep', 'deep_min'), ('mid', 'mid_min')]:
                                    bd = bank_cpu[seed][0 if layer == 'deep' else 1]
                                    rd, rx = nearest(bd, z[layer][k])
                                    err = float(np.max(np.abs(rd-result[key])))
                                    assert err <= 2e-5
                                    ik = 'index_deep' if layer == 'deep' else 'index_mid'
                                    nearest_checks.append(dict(class_name=cls, seed=seed, view=k, layer=layer,
                                                               max_distance_error=err, index_disagreements=int((rx != result[ik]).sum())))
                            shape = grid if k % 2 == 0 else grid[::-1]
                            for name, value in result.items():
                                per_seed[name].append(np.ascontiguousarray(np.rot90(value.reshape(shape), -k)))
                        for name in arrays:
                            arrays[name].append(per_seed[name])
                    arrays = {k: np.asarray(v) for k, v in arrays.items()}
                    if row['role'] == 'sentinel':
                        old_row = old[row['image']]
                        old_file = Path(p['old_cache'])/old_row['file']
                        assert sha(old_file) == old_row['sha256']
                        with np.load(old_file) as prior:
                            assert np.array_equal(keep, prior['keep']) and np.array_equal(grid, prior['grid_hw']) and np.array_equal(hw, prior['original_hw'])
                            err = float(np.max(np.abs(arrays['deep_min'].astype(np.float64)-prior['views'].astype(np.float64))))
                            assert err <= 2e-5
                        sentinel_checks.append(dict(image=row['image'], max_deep_view_error=err, keep_and_geometry_equal=True,
                                                    feature_file=rec['feature_file'], feature_sha256=rec['feature_sha256']))
                    else:
                        path = out/'maps'/(row['token']+'.npz')
                        np.savez_compressed(path, **arrays, scales=np.asarray([scales[s] for s in p['seeds']]),
                                            keep=keep, grid_hw=np.asarray(grid), original_hw=hw)
                        manifests.append(dict(image=row['image'], class_name=cls, role=row['role'], label=row['label'],
                                              token=row['token'], file=str(path.relative_to(out)), sha256=sha(path),
                                              feature_file=rec['feature_file'], feature_sha256=rec['feature_sha256'], rgb_sha256=rec['rgb_sha256']))
                print('REBUILT', cls, ri+1, 'forwards', count, 'seconds', round(time.monotonic()-start, 2), flush=True)
                check_time(start, p['resources']['gpu_seconds'])
            del banks, bank_cpu, encoded
        assert count == expected_forwards(c, p['sentinel_ids']) == 852
        assert len(manifests) == 160 and len(scale_rows) == 6 and len(bank_rows) == 6
        assert len(api_checks) == len(sentinel_checks) == 4 and len(nearest_checks) == 48
        state_after = model_signature(model.model)
        assert state_after == state_before
        save(out/'manifest.json', manifests)
        save(out/'banks.json', bank_rows)
        save(out/'fit_scales.json', scale_rows)
        check_time(start, p['resources']['gpu_seconds'])
        save(out/'receipt.json', dict(status='CACHE_REBUILT', protocol_sha256=p['_protocol_sha256'], cohort_sha256=p['cohort_sha256'],
             runner_sha256=sha(__file__), preflight_receipt_sha256=sha(p['preflight_receipt']),
             encoder_claim_sha256=sha(Path(p['run_root'])/'encoder_claim.json'),
             manifest_sha256=sha(out/'manifest.json'), banks_sha256=sha(out/'banks.json'), fit_scales_sha256=sha(out/'fit_scales.json'),
             fit_seal_sha256={cls: sha(out/f'fit_seal_{cls}.json') for cls in p['classes']},
             model_forwards=count, training_updates=0, gt_decodes=0, query_native_maps_rendered=0,
             matching_precision='FP64 norm/dot/distance/argmin on saved FP32 unit features; float64 fusion then one float32 grid cast',
             encoder_seconds=encoder_seconds, matching_seconds=matching_seconds,
             peak_gpu_bytes=torch.cuda.max_memory_allocated(), elapsed_seconds=time.monotonic()-start,
             nearest_parity=nearest_checks, sentinel_parity=sentinel_checks, legacy_api_parity=api_checks,
             model_state_sha256_before=state_before, model_state_sha256_after=state_after))
    finally:
        if 'banks' in locals():
            del banks
        del model
        torch.cuda.empty_cache()


def verify_cache(p, c, cache):
    receipt = read(cache/'receipt.json')
    assert receipt['status'] == 'CACHE_REBUILT' and receipt['model_forwards'] == 852 and receipt['gt_decodes'] == 0
    assert receipt['protocol_sha256'] == p['_protocol_sha256'] and receipt['cohort_sha256'] == p['cohort_sha256']
    assert receipt['runner_sha256'] == sha(__file__) and receipt['preflight_receipt_sha256'] == sha(p['preflight_receipt'])
    for file, key in [('manifest.json', 'manifest_sha256'), ('banks.json', 'banks_sha256'), ('fit_scales.json', 'fit_scales_sha256')]:
        assert sha(cache/file) == receipt[key]
    for cls, h in receipt['fit_seal_sha256'].items():
        assert sha(cache/f'fit_seal_{cls}.json') == h
    assert sha(Path(p['run_root'])/'encoder_claim.json') == receipt['encoder_claim_sha256']
    rows = read(cache/'manifest.json')
    lookup = {r['image']: r for r in rows}
    assert len(rows) == len(lookup) == 160 and set(lookup) == {r['image'] for r in c['samples']}
    scale_lookup = {(r['class_name'], r['seed']): [r['deep'], r['mid']] for r in read(cache/'fit_scales.json')}
    for row in c['samples']:
        r = lookup[row['image']]
        assert r['class_name'] == row['class_name'] and r['role'] == row['role'] and r['label'] == row['label']
        assert r['rgb_sha256'] == row['image_audit']['sha256']
        assert sha(cache/r['file']) == r['sha256'] and sha(cache/r['feature_file']) == r['feature_sha256']
        with np.load(cache/r['file']) as z:
            assert list(z['original_hw'][::-1]) == row['image_audit']['size_wh']
            assert z['keep'].shape == tuple(z['grid_hw'])
            assert np.array_equal(z['scales'], [scale_lookup[row['class_name'], s] for s in p['seeds']])
            for name in PRIMITIVES + INDEX_NAMES + GAP_NAMES:
                assert z[name].shape == (3, 4, *tuple(z['grid_hw'])) and np.isfinite(z[name]).all() and z[name].min() >= 0
    for bank in read(cache/'banks.json'):
        assert sha(cache/bank['file']) == bank['sha256']
    return [lookup[r['image']] for r in c['samples']]


def arm_grid(z, si, arm):
    sd, sm = z['scales'][si]
    dd = z['deep_min'][si].astype(np.float64)/sd
    dm = z['mid_min'][si].astype(np.float64)/sm
    if arm.startswith('deep_') and arm != 'deep_to_mid':
        views = dd
    elif arm == 'mid_hard':
        views = dm
    elif arm == 'independent_mean':
        views = .5*(dd+dm)
    elif arm == 'concat':
        views = z['concat'][si].astype(np.float64)
    elif arm == 'deep_to_mid':
        views = .5*(dd+z['mid_at_deep'][si].astype(np.float64)/sm)
    elif arm == 'mid_to_deep':
        views = .5*(dm+z['deep_at_mid'][si].astype(np.float64)/sd)
    elif arm == 'shuffled':
        views = .5*(dd+z['mid_at_shuffle'][si].astype(np.float64)/sm)
    else:
        raise ValueError(arm)
    value = views.mean(axis=0)
    if arm not in ['deep_soft05', 'deep_soft08']:
        value = np.where(z['keep'], value, 0)
    result = value.astype(np.float32)
    assert np.isfinite(result).all() and result.min() >= 0
    return result


def native_map(z, si, arm, render):
    m = render.render(arm_grid(z, si, arm), z['original_hw'], 4)
    if arm in ['deep_soft05', 'deep_soft08']:
        import torch
        zone = torch.nn.functional.interpolate(torch.from_numpy(z['keep'].astype(np.float32))[None, None],
                                               size=tuple(int(x) for x in z['original_hw']), mode='nearest')[0, 0].numpy().astype(bool)
        weight = .5 if arm == 'deep_soft05' else .8
        m = (m.astype(np.float64)*np.where(zone, 1., weight)).astype(np.float32)
    assert m.dtype == np.float32 and np.isfinite(m).all() and m.min() >= 0
    return m


def cpu_helpers(p):
    mods = {name: module(r['path'], 'crosslayer_bound_'+name) for name, r in p['helper_sources'].items()}
    import torch
    torch.set_num_threads(2)
    assert not torch.cuda.is_initialized()
    return mods


def prepare(env, out, cache):
    p, c, _ = env
    start = time.monotonic()
    mods = cpu_helpers(p)
    render, cal = mods['postprocess'], mods['calibration']
    rows = verify_cache(p, c, cache)
    thresholds, gates, profiles, loo = [], [], [], []
    for cls in p['classes']:
        rr = sorted([r for r in rows if r['class_name'] == cls and r['role'] == 'cal'], key=lambda r: r['image'])
        assert len(rr) == 16
        arrays = []
        for r in rr:
            with np.load(cache/r['file']) as z:
                arrays.append({k: z[k] for k in z.files})
        for si, seed in enumerate(p['seeds']):
            image_scores = [render.image_score(arm_grid(z, si, 'deep_hard')) for z in arrays]
            gates.append(dict(class_name=cls, seed=seed, threshold=max(image_scores),
                              cal_ids=[r['image'] for r in rr], scores=image_scores, strict_greater=True,
                              note='Fixed deep_hard gate for secondary joint localization; no generalization FPR guarantee'))
            for arm in ARMS:
                sorts = [np.sort(native_map(z, si, arm, render).ravel()) for z in arrays]
                sol = cal.minimum_threshold(sorts, p['alpha'])
                thresholds.append(dict(class_name=cls, seed=seed, arm=arm, cal_ids=[r['image'] for r in rr], fp_max=max(sol['fp_per_image']), **sol))
                for r, fp in zip(rr, sol['fp_per_image']):
                    profiles.append(dict(class_name=cls, seed=seed, arm=arm, image=r['image'], fp_area=fp))
                if arm in ['deep_to_mid', 'independent_mean', 'concat']:
                    for i, r in enumerate(rr):
                        small = cal.minimum_threshold([a for j, a in enumerate(sorts) if i != j], p['alpha'])
                        loo.append(dict(class_name=cls, seed=seed, arm=arm, removed=r['image'],
                                        heldout_fp=cal.fp([sorts[i]], small['threshold'])[0], **small))
                print('PREPARED', cls, seed, arm, round(time.monotonic()-start, 2), flush=True)
                check_time(start, p['resources']['prepare_seconds'])
    assert len(thresholds) == 54 and len(gates) == 6 and len(profiles) == 864 and len(loo) == 288
    for name, value in [('thresholds.json', thresholds), ('image_gates.json', gates), ('normal_profiles.json', profiles), ('cal_loo.json', loo)]:
        save(out/name, value)
    save(out/'seal.json', dict(status='NORMAL_ONLY_FIT_AND_CAL_SEALED', protocol_sha256=p['_protocol_sha256'],
         cohort_sha256=p['cohort_sha256'], runner_sha256=sha(__file__), cache_manifest_sha256=sha(cache/'manifest.json'),
         fit_scales_sha256=sha(cache/'fit_scales.json'), fit_ids=sorted(r['image'] for r in rows if r['role'] == 'fit'),
         cal_ids=sorted(r['image'] for r in rows if r['role'] == 'cal'), gt_decodes=0, query_maps_rendered=0,
         model_forwards=0, gpu_used=False, elapsed_seconds=time.monotonic()-start, output_sha256=outputs(out)))


def selftest():
    rng = np.random.default_rng(20261029)
    def unit(x):
        return x/np.linalg.norm(x, axis=1, keepdims=True)
    qd, qm = unit(rng.normal(size=(17, 5))), unit(rng.normal(size=(17, 5)))
    bd, bm = unit(rng.normal(size=(31, 5))), unit(rng.normal(size=(31, 5)))
    perm, _ = permutation(31, 'synthetic', 17)
    scales = np.array([.2, .6])
    r = cross_distances_numpy(qd, qm, bd, bm, scales, perm)
    qcat = np.concatenate([qd/np.sqrt(2*scales[0]), qm/np.sqrt(2*scales[1])], 1)
    bcat = np.concatenate([bd/np.sqrt(2*scales[0]), bm/np.sqrt(2*scales[1])], 1)
    cat = ((qcat[:, None]-bcat[None])**2).sum(2)/2
    assert np.max(np.abs(cat.min(1)-r['concat'])) < 1e-12
    assert np.array_equal(cat.argmin(1), r['index_concat'])
    independent = .5*(r['deep_min']/scales[0]+r['mid_min']/scales[1])
    candidate = .5*(r['deep_min']/scales[0]+r['mid_at_deep']/scales[1])
    assert np.all(independent <= r['concat']+1e-12) and np.all(r['concat'] <= candidate+1e-12)
    assert np.max(np.abs(candidate-r['concat'])) > .01
    assert sorted(perm.tolist()) == list(range(31)) and not np.any(perm == np.arange(31))
    tied = cross_distances_numpy(qd[:1], qm[:1], np.repeat(bd[:1], 3, 0), np.repeat(bm[:1], 3, 0), scales, np.array([1,2,0]))
    assert all(int(tied[k][0]) == 0 for k in INDEX_NAMES)
    for h, w in [(2, 3), (3, 2), (4, 4)]:
        x = np.arange(h*w).reshape(h, w)
        for k in range(4):
            assert np.array_equal(np.rot90(np.rot90(x, k), -k), x)
    z = {k: np.ones((3,4,2,3), np.float32) for k in PRIMITIVES}
    z.update(scales=np.ones((3,2)), keep=np.array([[1,0,1],[0,1,1]], bool))
    for arm in ARMS:
        g = arm_grid(z, 0, arm)
        assert g.dtype == np.float32 and np.array_equal(g, np.ones((2,3)) if arm.startswith('deep_soft') else z['keep'])
    assert expected_forwards({'samples': [None]*160, 'reference_identities':[None]*24}, [None]*4) == 852
    f = np.array([[1.,3.], [2.,4.], [8.,6.]])
    assert np.array_equal(np.median(f, axis=0), [2,4])
    backend = {'status': 'TORCH_NOT_INSTALLED_LOCAL_NUMPY_ONLY'}
    try:
        import torch
    except ModuleNotFoundError:
        pass
    else:
        torch.set_num_threads(2)
        # Use saved-feature precision, with the production distance code on CPU.
        qd, qm, bd, bm = [x.astype(np.float32) for x in [qd, qm, bd, bm]]
        td, tm = torch.from_numpy(bd).double(), torch.from_numpy(bm).double()
        bank = (td, tm, (td*td).sum(1), (tm*tm).sum(1), torch.from_numpy(perm))
        got = distances_gpu(qd, qm, bank, scales, torch, device='cpu')
        ref = cross_distances_numpy(qd.astype(np.float64), qm.astype(np.float64), bd.astype(np.float64), bm.astype(np.float64), scales, perm)
        error = max(float(np.max(np.abs(got[k]-ref[k]))) for k in PRIMITIVES + GAP_NAMES)
        assert error < 1e-12 and all(np.array_equal(got[k], ref[k]) for k in INDEX_NAMES)
        backend = dict(status='PRODUCTION_DISTANCE_CODE_CPU_PARITY_PASS', max_error=error, index_vectors=3)
    return dict(status='SYNTHETIC_SELFTEST_PASS', model_forwards=0, gpu_used=False,
                cases=['weighted_concat_equivalence','non_equivalence_to_deep_to_mid','independent_joint_candidate_order',
                       'canonical_ties','fixed_derangement','rotation_inverse','all_arm_mask_rules','852_forward_budget',
                       'image_equal_median_scales'], distance_backend=backend, runner_sha256=sha(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['selftest', 'preflight', 'rebuild', 'prepare'])
    ap.add_argument('--protocol', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--cache', type=Path)
    a = ap.parse_args()
    if a.stage != 'rebuild':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if a.stage == 'selftest':
        result = selftest()
        if a.output:
            save(a.output, result)
        print(json.dumps(result), flush=True)
        return
    assert a.protocol is not None and a.output is not None
    env = setup(a.protocol)
    a.output.mkdir(parents=True, exist_ok=False)
    try:
        if a.stage == 'preflight':
            preflight(env, a.output)
        elif a.stage == 'rebuild':
            rebuild(env, a.output)
        else:
            assert a.cache is not None
            prepare(env, a.output, a.cache)
    except Exception as e:
        save(a.output/'failure.json', dict(status='ENGINEERING_FAILURE', stage=a.stage, error=repr(e)))
        raise


if __name__ == '__main__':
    main()
