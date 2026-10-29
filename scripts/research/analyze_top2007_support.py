"""Read authenticated maps on CPU; attribute TOP2007 support without new models.

extract --cache CACHE --bundle BUNDLE --output NEW_DIR
summarize --bundle BUNDLE --extraction DIR --output NEW_DIR
GT masks are diagnostic only. No fitted score, threshold search or alarm changes.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[n] = '1'
import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import resource
import sys
import tempfile
import time
import zipfile
import numpy as np
from scipy.ndimage import label, distance_transform_edt, shift

FEATURES = dict(largest_component_fraction=1, effective_components=-1,
                spatial_radius=-1, border14_fraction=-1,
                excess_top196_fraction=1, WH_top_jaccard=1)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8<<20), b''):
            h.update(b)
    return h.hexdigest()


def read(p):
    with (gzip.open(p, 'rt') if str(p).endswith('.gz') else open(p)) as f:
        return json.load(f)


def save(p, d):
    with open(p, 'x') as f:
        json.dump(d, f, indent=2, allow_nan=False); f.write('\n')


def key(r):
    return r['class_name'], int(r['seed']), r['condition'], r['image']


def top_indices(a, k=2007):
    """Exactly k; first row-major indices resolve boundary ties deterministically."""
    a = np.asarray(a).ravel()
    cutoff = np.partition(a, a.size-k)[a.size-k]
    strict = np.flatnonzero(a > cutoff); tied = np.flatnonzero(a == cutoff)
    take = k-len(strict)
    indices = np.r_[strict, tied[:take]]
    assert len(indices) == k
    return indices, float(cutoff), tied, take


def mean_excluding(flat, mask):
    a = flat[~mask.ravel()]
    if len(a) < 2007:
        return None
    return float(np.partition(a, len(a)-2007)[-2007:].mean(dtype=np.float64))


def extract(cache, bundle, out):
    assert not out.exists()
    t0 = time.monotonic(); protocol = read(bundle/'protocol.json')
    assert sha(__file__) == protocol['source_sha256']
    for n, h in protocol['bundle_sha256'].items():
        assert sha(bundle/n) == h, n
    cal = read(bundle/'normal_calibration.json')
    with gzip.open(bundle/'predictions.jsonl.gz', 'rt') as f:
        pred = {key(r): r for r in map(json.loads, f)}
    meta = {key(r): r for r in read(bundle/'corrected_rows.json.gz')}
    index = read(bundle/'index.json')
    lookup = {(r['class_name'], r['condition'], r['image']): i for i, r in enumerate(index)}
    assert len(pred) == len(meta) == 11520
    # Asymmetric coordinate and tied support smoke checks, no model dependency.
    a = np.zeros((3, 7)); a[1, 5] = 3
    assert top_indices(a, 1)[0].tolist() == [12]
    assert top_indices(np.array([2., 1., 1., 0.]), 2)[0].tolist() == [0, 1]
    out.mkdir(parents=True)
    hashes = {}; count = tie_rows = 0; score_error = 0.
    exemplar_keys = {tuple(k) for pair in protocol['exemplar_pairs'] for k in (pair['positive'],pair['negative'])}
    exemplars = []; exemplar_hf = []; exemplar_gt = []; exemplar_top = []
    with tempfile.TemporaryDirectory(prefix='top2007-gt-') as tmp, gzip.open(out/'rows.jsonl.gz', 'xt') as output:
        with zipfile.ZipFile(bundle/'masks.npz') as z:
            z.extract('masks.npy', tmp)
        masks = np.load(Path(tmp)/'masks.npy', mmap_mode='r')
        assert masks.shape == (len(index), 448, 448)
        for group, calibration in sorted(cal.items()):
            folder = cache/'groups'/group
            for n in ('index.json', 'parameters.json', 'rawmaps.npy'):
                h = sha(folder/n); assert h == calibration['cache'][n]['sha256'], (group, n)
                hashes[f'{group}/{n}'] = h
            params = read(folder/'parameters.json'); original_index = read(folder/'index.json')
            array = np.load(folder/'rawmaps.npy', mmap_mode='r')
            assert array.shape == (len(original_index), 3, 448, 448) and array.dtype == np.float32
            offset = array.offset; array._mmap.close(); del array
            cls, seed = group.rsplit('_s', 1); seed = int(seed)
            kk = sorted((k for k in pred if k[:2] == (cls, seed)), key=lambda k: (['clean','dim_070','bright_130','shift_12_m8'].index(k[2]), k[3]))
            clean_support = {}
            with open(folder/'rawmaps.npy', 'rb') as source:
                for k in kk:
                    assert time.monotonic()-t0 < 900, 'CPU wall budget exceeded'
                    pr, mt = pred[k], meta[k]; i = pr['raw_index']
                    ix = original_index[i]
                    assert key(ix) == k and ix['group'] == 'test'
                    source.seek(offset+i*3*448*448*4)
                    raw = np.fromfile(source, np.float32, 3*448*448).reshape(3,448,448)
                    hf = (np.float32(.5)*raw[0]/params['scales']['W']['iqr'] + np.float32(.5)*raw[1]/params['scales']['H']['iqr']).astype(np.float32)
                    assert hashlib.sha256(hf.tobytes()).hexdigest() == pr['HF_payload_sha256']
                    flat = hf.ravel().astype(np.float64); top, cutoff, tied, take = top_indices(flat)
                    values = flat[top]; top_mean = float(values.mean())
                    error = abs(top_mean-pr['top2007']); score_error = max(score_error, error)
                    assert error < 1e-10 and flat.max() == pr['region'][0]
                    assert np.unravel_index(int(flat.argmax()), (448,448))[::-1] == tuple(mt['global_peak_xy'])
                    tie_rows += len(tied) > take
                    support = np.zeros((448,448), bool); support.ravel()[top] = True
                    mi = lookup[cls, k[2], k[3]]; info = index[mi]; gt = masks[mi].astype(bool)
                    cc, n = label(gt, np.ones((3,3), np.uint8)); areas = np.bincount(cc.ravel(), minlength=n+1)
                    small_ids = np.flatnonzero((areas <= 196) & (np.arange(len(areas)) > 0))
                    small = np.isin(cc, small_ids); assert bool(len(small_ids)) == mt['has_small']
                    halo = distance_transform_edt(~gt) <= 14 if gt.any() else gt
                    shape_cc, shape_n = label(support, np.ones((3,3), np.uint8))
                    ca = np.bincount(shape_cc.ravel())[1:]/2007
                    ys, xs = np.unravel_index(top, (448,448))
                    excess = np.maximum(values-cutoff, 0); es = float(excess.sum())
                    wtop = top_indices(raw[0])[0]; htop = top_indices(raw[1])[0]
                    wh_intersection = len(np.intersect1d(wtop, htop, assume_unique=True))
                    tau = calibration['thresholds']['HF']; f = calibration['fit']['top2007']
                    raw_tau = f['median'] + f['iqr']*tau
                    top_pass = pr['scores']['TOP2007'] > tau
                    assert (top_mean > raw_tau) == top_pass
                    ng, nh = mean_excluding(flat, gt), mean_excluding(flat, halo)
                    masks_by = {'GT':gt, 'small':small, 'halo14':halo}
                    gt_stats = {}
                    for name, mask in masks_by.items():
                        hit = mask.ravel()[top]; size = int(mask.sum()); hits = int(hit.sum())
                        gt_stats.update({f'{name}_pixels': size, f'top_{name}_pixels':hits,
                            f'top_{name}_fraction':hits/2007, f'{name}_recall':hits/size if size else None,
                            f'{name}_mass_fraction':float(values[hit].sum()/values.sum()),
                            f'{name}_excess_fraction':float(excess[hit].sum()/es) if es else None})
                    strict = flat > cutoff; tied_gt = int(gt.ravel()[tied].sum())
                    gt_min = int(gt.ravel()[strict].sum()) + max(0, take-(len(tied)-tied_gt))
                    gt_max = int(gt.ravel()[strict].sum()) + min(take, tied_gt)
                    if k[2] == 'clean':
                        clean_support[k[3]] = np.packbits(support)
                    clean = np.unpackbits(clean_support[k[3]]).reshape(448,448).astype(bool)
                    dy, dx = info['dy']*448/info['height'], info['dx']*448/info['width']
                    moved = shift(clean, (dy,dx), order=0, mode='constant', cval=False, prefilter=False)
                    visible = shift(np.ones_like(clean), (dy,dx), order=0, mode='constant', cval=False, prefilter=False)
                    intersection = int((moved & support & visible).sum()); union = int(((moved | support) & visible).sum())
                    row = dict(class_name=cls, seed=seed, condition=k[2], image=k[3],
                        label=mt['label'], has_small=mt['has_small'], only_small=mt['only_small'],
                        HF=pr['decisions']['HF'], BOX14=pr['decisions']['BOX14'], TOP_pass_at_HF_tau=top_pass,
                        TOP_only=pr['decisions']['HF'] and pr['scores']['MAX'] <= tau,
                        TOP_margin=pr['scores']['TOP2007']-tau, MAX_margin=pr['scores']['MAX']-tau,
                        old_small_local_hits=mt['old_small_local_hits'], peak_in_small=mt['peak_in_small'],
                        **gt_stats, cutoff=cutoff, raw_top=top_mean, raw_TOP_cutoff_HF=raw_tau,
                        tied_boundary_pixels=len(tied), tied_boundary_selected=take,
                        top_GT_pixels_min_ties=gt_min, top_GT_pixels_max_ties=gt_max,
                        no_GT_top_mean=ng, no_halo14_top_mean=nh,
                        no_GT_still_TOP_alarm=ng > raw_tau if ng is not None else None,
                        no_halo14_still_TOP_alarm=nh > raw_tau if nh is not None else None,
                        largest_component_fraction=float(ca.max()), effective_components=float(1/(ca@ca)),
                        spatial_radius=float(np.sqrt(np.var(xs)+np.var(ys))/448),
                        border14_fraction=float(np.mean((xs<14)|(xs>=434)|(ys<14)|(ys>=434))),
                        excess_top196_fraction=float(np.sort(excess)[-196:].sum()/es) if es else None,
                        WH_top_jaccard=wh_intersection/(4014-wh_intersection),
                        clean_support_iou=intersection/union, support_components=shape_n)
                    output.write(json.dumps(row, allow_nan=False, separators=(',',':'))+'\n'); count += 1
                    if k in exemplar_keys:
                        exemplars.append(list(k)); exemplar_hf.append(hf.copy())
                        exemplar_gt.append(gt.copy()); exemplar_top.append(support.copy())
            print(json.dumps(dict(group=group, observations=count, seconds=time.monotonic()-t0)), flush=True)
        del masks
    assert count == 11520 and not any(x in sys.modules for x in ('torch','cupy'))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=='darwin' else 1024)
    assert rss <= 3*1024**3
    assert len(exemplars) == len(exemplar_keys)
    np.savez_compressed(out/'examples.npz',hf=np.array(exemplar_hf),gt=np.array(exemplar_gt),top=np.array(exemplar_top))
    save(out/'examples.json',exemplars)
    save(out/'receipt.json', dict(status='COMPLETE_CPU_TOP2007_SUPPORT_EXTRACTION', source_sha256=sha(__file__),
        protocol_sha256=sha(bundle/'protocol.json'), input_sha256=protocol['bundle_sha256'],
        raw_cache_sha256=hashes, observations=count, HF_payload_checks=count, coordinate_checks=count,
        top_mean_max_error=score_error, ambiguous_boundary_tie_rows=tie_rows,
        GPU_calls=0, encoder_calls=0, model_fits=0, new_detector_predictions=0,
        oracle_scope='GT exclusion is label-informed algebra, not deployed alarm or causal image intervention.',
        elapsed_seconds=time.monotonic()-t0, peak_rss_bytes=rss,
        artifacts={n:sha(out/n) for n in ('rows.jsonl.gz','examples.npz','examples.json')}))


def quartiles(values):
    a = [v for v in values if v is not None]
    return dict(n=len(a), q25=float(np.quantile(a,.25)), median=float(np.median(a)), q75=float(np.quantile(a,.75))) if a else None


def directional_auc(pos, neg, feature):
    a = np.array([r[feature] for r in pos if r[feature] is not None])
    b = np.array([r[feature] for r in neg if r[feature] is not None])
    if not len(a) or not len(b):
        return None
    order = np.sort(FEATURES[feature]*b); a = FEATURES[feature]*a
    return float(np.mean((np.searchsorted(order,a,'left')+np.searchsorted(order,a,'right'))/(2*len(b))))


def summarize(bundle, extraction, out):
    assert not out.exists(); protocol = read(bundle/'protocol.json'); receipt = read(extraction/'receipt.json')
    assert sha(extraction/'rows.jsonl.gz') == receipt['artifacts']['rows.jsonl.gz']
    assert sha(bundle/'protocol.json') == receipt['protocol_sha256']
    with gzip.open(extraction/'rows.jsonl.gz','rt') as f:
        rows = list(map(json.loads, f))
    cohorts = dict(
        BOX14_new_small=lambda r:r['has_small'] and r['HF'] and not r['BOX14'],
        revoked_TOPonly_small=lambda r:r['has_small'] and r['TOP_only'] and not r['BOX14'],
        revoked_TOPonly_normal=lambda r:not r['label'] and r['TOP_only'] and not r['BOX14'],
        all_TOPonly_small=lambda r:r['has_small'] and r['TOP_only'],
        all_TOPonly_normal=lambda r:not r['label'] and r['TOP_only'],
        GT_supported_TOPonly_small=lambda r:r['has_small'] and r['TOP_only'] and r['top_small_pixels']>0,
        all_TOPsupported_small=lambda r:r['has_small'] and r['TOP_pass_at_HF_tau'],
        all_TOPsupported_normal=lambda r:not r['label'] and r['TOP_pass_at_HF_tau'])
    metrics = list(FEATURES)+['top_GT_fraction','top_small_fraction','top_halo14_fraction',
        'GT_recall','small_recall','GT_mass_fraction','small_mass_fraction','GT_excess_fraction',
        'small_excess_fraction','halo14_excess_fraction','TOP_margin','MAX_margin','clean_support_iou']
    slices = []; comparisons = []; pairs = []
    for cls in ['all']+sorted({r['class_name'] for r in rows}):
        for cond in ['all','clean','dim_070','bright_130','shift_12_m8']:
            rr = [r for r in rows if (cls=='all' or r['class_name']==cls) and (cond=='all' or r['condition']==cond)]
            groups = {name:[r for r in rr if choose(r)] for name,choose in cohorts.items()}
            for name, group in groups.items():
                slices.append(dict(class_name=cls,condition=cond,cohort=name,n=len(group),originals=len({r['image'] for r in group}),
                    no_GT_overlap=sum(r['top_GT_pixels']==0 for r in group),no_small_overlap=sum(r['top_small_pixels']==0 for r in group),
                    GT_overlap_tie_ambiguous=sum(r['top_GT_pixels_min_ties']!=r['top_GT_pixels_max_ties'] for r in group),
                    GT_exclusion_keeps_alarm=sum(r['no_GT_still_TOP_alarm'] is True for r in group),
                    halo14_exclusion_keeps_alarm=sum(r['no_halo14_still_TOP_alarm'] is True for r in group),
                    **{f:quartiles([r[f] for r in group]) for f in metrics}))
            for posname, negname in [('revoked_TOPonly_small','revoked_TOPonly_normal'),('all_TOPonly_small','all_TOPonly_normal'),('GT_supported_TOPonly_small','all_TOPonly_normal')]:
                pos, neg = groups[posname], groups[negname]
                comparisons.append(dict(class_name=cls,condition=cond,positive=posname,negative=negname,n_pos=len(pos),n_neg=len(neg),
                    AUC={f:directional_auc(pos,neg,f) for f in FEATURES}))
    # Same class, seed, condition; nearest joint TOP/MAX margins within fixed .5 calipers.
    for pname,nname in [('revoked_TOPonly_small','revoked_TOPonly_normal'),('all_TOPonly_small','all_TOPonly_normal'),('GT_supported_TOPonly_small','all_TOPonly_normal')]:
        pos, neg = [r for r in rows if cohorts[pname](r)], [r for r in rows if cohorts[nname](r)]
        for p in pos:
            candidates = [n for n in neg if all(p[f]==n[f] for f in ('class_name','seed','condition')) and abs(p['TOP_margin']-n['TOP_margin'])<=.5 and abs(p['MAX_margin']-n['MAX_margin'])<=.5]
            if not candidates:
                continue
            n = min(candidates,key=lambda n:((p['TOP_margin']-n['TOP_margin'])**2+(p['MAX_margin']-n['MAX_margin'])**2,n['image']))
            pairs.append(dict(comparison=pname,class_name=p['class_name'],seed=p['seed'],condition=p['condition'],
                positive_image=p['image'],negative_image=n['image'],
                **{f:float((FEATURES[f]*p[f]>FEATURES[f]*n[f])+.5*(p[f]==n[f])) if p[f] is not None and n[f] is not None else None for f in FEATURES}))
    paired = []
    for pname in ('revoked_TOPonly_small','all_TOPonly_small','GT_supported_TOPonly_small'):
        for cls in ['all']+sorted({r['class_name'] for r in rows}):
            for cond in ['all','clean','dim_070','bright_130','shift_12_m8']:
                pp=[p for p in pairs if p['comparison']==pname and (cls=='all' or cls==p['class_name']) and (cond=='all' or cond==p['condition'])]
                paired.append(dict(comparison=pname,class_name=cls,condition=cond,n=len(pp),
                    positive_originals=len({p['positive_image'] for p in pp}),negative_originals=len({p['negative_image'] for p in pp}),
                    win_fraction={f:float(np.mean([p[f] for p in pp if p[f] is not None])) if any(p[f] is not None for p in pp) else None for f in FEATURES}))
    out.mkdir()
    save(out/'summary.json',dict(status='DESCRIPTIVE_DEVELOPMENT_NO_NEW_DETECTOR',slices=slices,comparisons=comparisons,matched=paired,
        limitations=['Unmatched AUC can contain class/severity confounding; matched controls allow reuse and are not independent.',
                     'GT-supported subgroup uses evaluation labels and is not deployable selection.',
                     'No sign flipping, feature combination, threshold fitting, bootstrap significance or independent confirmation.',
                     'Clean-pair IoU requires the same physical image before perturbation and is diagnostic only.',
                     'Exact GT exclusion misses smoothing spillover; fixed halo14 is a sensitivity check, not proof of defect-free pixels.']))
    with gzip.open(out/'matched_pairs.json.gz','xt') as f:
        json.dump(pairs,f,allow_nan=False)
    save(out/'receipt.json',dict(status='COMPLETE_CPU_SUPPORT_COMPARISON',source_sha256=sha(__file__),protocol_sha256=sha(bundle/'protocol.json'),
        extraction_receipt_sha256=sha(extraction/'receipt.json'),observations=len(rows),GPU_calls=0,model_fits=0,new_detector_predictions=0,
        artifacts={p.name:sha(p) for p in out.iterdir()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True)
    for mode in ('extract','summarize'):
        s=sub.add_parser(mode)
        for name in ('bundle','output', 'cache' if mode=='extract' else 'extraction'):
            s.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.mode=='extract': extract(a.cache,a.bundle,a.output)
    else: summarize(a.bundle,a.extraction,a.output)
