"""CPU-only P1/P2 metrics with the frozen six-class numerical kernel.

One class/configuration is an independently resumable unit. Large prediction and
component records stay in RUN; OUT receives only compact, signed result rows.
Ground truth is used only after score export, never for threshold selection.
"""
import argparse
import fcntl
import hashlib
import json
import importlib.metadata
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import label
from research.course.visa12_baselines.common import (
    ROOT, DATA, RUN, PROTOCOL, MANIFEST, OUT, configurations,
    key, protocol, save, read, sha,
)
from research.course.metrics import threshold, image_metrics, PixelHistogram
from research.course.operating import operating_mask


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def code_signature():
    paths = [Path(__file__), ROOT / 'research/course/visa12_baselines/common.py',
             ROOT / 'research/course/metrics.py', ROOT / 'research/course/operating.py',
             ROOT / 'research/course/p1_operating_mask_protocol.json']
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def map_path(cid, sample):
    return RUN / 'predictions' / cid / sample['class_name'] / f'{key(sample["image"])}.npz'


def load_map(cid, s, verify=False):
    path = map_path(cid, s)
    meta = read(path.with_suffix('.json'))
    if any(meta.get(k) != v for k, v in dict(image=s['image'], role=s['role'],
            class_name=s['class_name'], configuration=cid).items()):
        raise ValueError(f'Prediction identity mismatch: {path}')
    if verify:
        validate_prediction_lineage(meta, path)
        if sha(path) != meta['map_sha256']:
            raise ValueError(f'Prediction map hash mismatch: {path}')
    with np.load(path, allow_pickle=False) as z:
        a = z['map'].copy()
    if a.shape != (448, 448) or not np.isfinite(a).all() or not np.isfinite(meta['score']):
        raise ValueError(f'Invalid map shape/nonfinite prediction: {path}')
    return a, meta


def gt(s):
    if not s['mask']:
        return np.zeros((448, 448), dtype=bool)
    with Image.open(DATA / s['mask']) as image:
        raw = image.convert('L')
    return np.asarray(raw.resize((448, 448), Image.Resampling.NEAREST)) > 0


def original_regions(sample):
    """Preserve legacy component geometry; invalidate cached masks by content."""
    if not sample['mask']:
        return None, dict(original_regions=0, represented_original_regions_448=0,
                          lost_original_regions_448=0, binary_regions_448=0)
    folder = RUN / 'gt_audit'
    folder.mkdir(parents=True, exist_ok=True)
    base = folder / key(sample['image'])
    meta, array = base.with_suffix('.json'), base.with_suffix('.npz')
    mask_sha = sha(DATA / sample['mask'])
    with base.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if meta.exists() and array.exists():
            info = read(meta)
            if (info.get('mask_sha256') == mask_sha and
                    info.get('evaluator_sha256') == sha(Path(__file__)) and
                    info.get('components_sha256') == sha(array)):
                with np.load(array, allow_pickle=False) as z:
                    return z['components'].copy(), info
        with Image.open(DATA / sample['mask']) as image:
            raw = np.asarray(image.convert('L')) > 0
        cc, n = label(raw, np.ones((3, 3)))
        projected = np.asarray(Image.fromarray(cc.astype(np.int32)).resize(
            (448, 448), Image.Resampling.NEAREST))
        represented = len(set(np.unique(projected)) - {0})
        _, n448 = label(projected > 0, np.ones((3, 3)))
        if not np.array_equal(projected > 0, gt(sample)):
            raise ValueError(f'Component projection differs from binary GT: {sample["image"]}')
        info = dict(image=sample['image'], class_name=sample['class_name'],
                    original_hw=list(raw.shape), original_regions=n,
                    represented_original_regions_448=represented,
                    lost_original_regions_448=n-represented, binary_regions_448=n448,
                    anomaly_pixels_original=int(raw.sum()),
                    anomaly_pixels_448=int((projected > 0).sum()),
                    mask_sha256=mask_sha, evaluator_sha256=sha(Path(__file__)))
        np.savez_compressed(array, components=cc.astype(np.int32))
        info['components_sha256'] = sha(array)
        save(meta, info)
        return cc, info


def validate_prediction_lineage(meta, path):
    run_identity = read(RUN / 'run_identity.json')
    expected = dict(protocol_sha256=sha(PROTOCOL), manifest_sha256=sha(MANIFEST),
                    identity_sha256=run_identity['identity_sha256'])
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f'Prediction run lineage mismatch: {path}')


def metric_environment():
    packages = ['numpy', 'scipy', 'scikit-learn', 'Pillow', 'opencv-python']
    result = {}
    for package in packages:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = 'NOT_INSTALLED_AS_THIS_DISTRIBUTION'
    return result


def input_signature(cid, test, cal):
    """Hash actual input bytes before accepting cached metrics, not just filenames."""
    records = []
    protocol_sha, manifest_sha = sha(PROTOCOL), sha(MANIFEST)
    for sample in cal + test:
        path = map_path(cid, sample)
        meta_path = path.with_suffix('.json')
        meta = read(meta_path)
        expected = dict(image=sample['image'], role=sample['role'],
                        class_name=sample['class_name'], configuration=cid,
                        protocol_sha256=protocol_sha, manifest_sha256=manifest_sha)
        validate_prediction_lineage(meta, meta_path)
        if any(meta.get(k) != v for k, v in expected.items()):
            raise ValueError(f'Prediction lineage mismatch: {meta_path}')
        map_sha = sha(path)
        if map_sha != meta['map_sha256']:
            raise ValueError(f'Prediction map hash mismatch: {path}')
        mask_sha = sha(DATA / sample['mask']) if sample['mask'] else None
        audited_mask = (sample.get('mask_audit') or {}).get('sha256')
        if audited_mask and audited_mask != mask_sha:
            raise ValueError(f'Mask differs from frozen audit: {sample["mask"]}')
        records.append(dict(image=sample['image'], role=sample['role'],
                            label=sample['label'], mask=sample['mask'], mask_sha256=mask_sha,
                            meta_sha256=sha(meta_path), map_sha256=map_sha))
    payload = dict(configuration=cid, protocol_sha256=protocol_sha,
                   manifest_sha256=manifest_sha, source_sha256=code_signature(),
                   run_identity_sha256=sha(RUN / 'run_identity.json'),
                   metric_environment=metric_environment(), inputs=records)
    return digest(payload), payload


def metric_row(p, cid, cls, test, cal):
    # Numerical operations below are retained from scripts/course/evaluate.py.
    normal=[];normal_max=[];scores=[];lo=float('inf');hi=-float('inf')
    for s in cal:
        a,meta=load_map(cid,s,True);normal.append(meta['score']);normal_max.append(float(a.max()))
    for s in test:
        a,meta=load_map(cid,s,True);lo=min(lo,float(a.min()));hi=max(hi,float(a.max()));scores.append(meta['score'])
    image=image_metrics([s['label'] for s in test],scores,normal,p['target_fpr']);mt=threshold(normal_max,p['target_fpr'])
    hist=PixelHistogram(lo,hi,65536);fine=PixelHistogram(lo,hi,131072)
    local_predictions=[];local_components=[]
    for s in test:
        a,meta=load_map(cid,s);point_mask=operating_mask(a,mt,cid);g=gt(s);hist.add(a,g);fine.add(a,g);cc,n=label(g,np.ones((3,3)))
        pred=meta['score']>image['threshold']
        code='TP' if pred and s['label'] else 'FP' if pred else 'FN' if s['label'] else 'TN'
        local_predictions.append(dict(configuration=cid,class_name=cls,image=s['image'],label=s['label'],score=meta['score'],threshold=image['threshold'],prediction=int(pred),result=code,mask=s['mask'],gt_fraction=float(g.mean()),map_threshold=mt,thresholded_pixel_fraction=float((a>mt).mean()),operating_mask_pixel_fraction=float(point_mask.mean()),timing=meta['timing'],extra=meta['extra'],prior_role=s.get('prior_role')))
        for c in range(1,n+1):
            region=cc==c;area=int(region.sum());coverage=float((a[region]>mt).mean());operating_coverage=float(point_mask[region].mean())
            local_components.append(dict(configuration=cid,class_name=cls,image=s['image'],component_id=c,area=area,area_fraction=area/g.size,size_group='<=1patch' if area<=196 else '<=4patches' if area<=784 else '>4patches',detected_any=bool(coverage>0),coverage=coverage,operating_coverage=operating_coverage,operating_detected_any=bool(operating_coverage>0),peak=float(a[region].max()),map_threshold=mt))
    pixel=hist.result();fpixel=fine.result();names=['pixel_auroc','pixel_ap','aupro_005','aupro_030'];delta={n:abs(pixel[n]-fpixel[n]) for n in names}
    # The finer result is reported if the coarse approximation differs materially.
    chosen=fpixel if max(delta.values())>.001 else pixel
    if max(delta.values())>.001:
        # Request explicit inspection rather than silently calling an unstable approximation exact.
        chosen['approximation_status']='REVIEW_REQUIRED_BIN_SENSITIVITY'
    else:chosen['approximation_status']='BIN_DOUBLING_DELTA_LE_0.001'
    chosen['bin_doubling_abs_delta']=delta
    original_components=[]
    for sample in test:
        cc,info=original_regions(sample)
        if cc is None:continue
        amap,meta=load_map(cid,sample);original_map=cv2.resize(amap,(cc.shape[1],cc.shape[0]),interpolation=cv2.INTER_LINEAR)
        for region_id in range(1,info['original_regions']+1):
            region=cc==region_id;area=int(region.sum());fraction=area/region.size;eq_area=fraction*448*448
            coverage=float((original_map[region]>mt).mean())
            original_components.append(dict(configuration=cid,class_name=cls,image=sample['image'],original_component_id=region_id,original_area=area,original_area_fraction=fraction,equivalent_area_448=eq_area,size_group='<=1patch' if eq_area<=196 else '<=4patches' if eq_area<=784 else '>4patches',detected_any=bool(coverage>0),coverage=coverage,peak=float(original_map[region].max()),map_threshold=mt))
    value = {**image, **chosen, 'map_threshold': mt,
             'threshold_calibration_track': '100 independent target normal images; separate from K references'}
    return dict(metrics=value, predictions=local_predictions, components=local_components,
                original_components=original_components)


def evaluate_class(p, m, cid, cls):
    test = [s for s in m['samples'] if s['class_name'] == cls and s['role'] == 'test']
    cal = [s for s in m['samples'] if s['class_name'] == cls and s['role'] == 'calibration']
    if len(cal) != 100 or any(s['label'] != 0 or s['mask'] for s in cal):
        raise ValueError(f'{cls}: requires exactly 100 normal-only calibration images')
    if not test or set(s['image'] for s in test) & set(s['image'] for s in cal):
        raise ValueError(f'{cls}: empty test or calibration/test overlap')
    missing = [str(map_path(cid, s)) for s in test + cal
               if not map_path(cid, s).is_file() or not map_path(cid, s).with_suffix('.json').is_file()]
    if missing:
        return dict(status='NOT_READY', configuration=cid, class_name=cls,
                    missing_predictions=len(missing))
    result_path = RUN / 'metrics' / cid / f'{cls}.json'
    compact_path = OUT / 'metrics' / cid / f'{cls}.json'
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        signature, inputs = input_signature(cid, test, cal)
        if result_path.exists() and compact_path.exists():
            compact = read(compact_path)
            if (compact.get('input_signature_sha256') == signature and
                    compact.get('detail_sha256') == sha(result_path)):
                cached = read(result_path)
                if (cached.get('input_signature_sha256') == signature and
                        cached.get('metrics') == compact.get('metrics')):
                    return dict(status='VERIFIED_CACHE', configuration=cid, class_name=cls)
        start = time.monotonic()
        result = metric_row(p, cid, cls, test, cal)
        # Detect concurrent prediction/source changes; immutable exports are required.
        after_signature, _ = input_signature(cid, test, cal)
        if after_signature != signature:
            raise RuntimeError('Evaluation inputs changed while reading; no result committed')
        receipt = dict(schema='visa12-evaluation-row-v1', status='EVALUATED',
                       evidence_type='OUR_EXPERIMENT', verification_status='VERIFIED',
                       configuration=cid, class_name=cls,
                       input_signature_sha256=signature,
                       protocol_sha256=sha(PROTOCOL), manifest_sha256=sha(MANIFEST),
                       source_sha256=inputs['source_sha256'],
                       metric_environment=inputs['metric_environment'],
                       run_identity_sha256=inputs['run_identity_sha256'],
                       elapsed_seconds=time.monotonic()-start,
                       gt_used_for='metrics/post-hoc analysis only; no parameter or threshold selection',
                       test_images=len(test), calibration_normals=len(cal))
        save(result_path, dict(**receipt, inputs=inputs, **result))
        save(compact_path, dict(**receipt, metrics=result['metrics'],
                               detail_path=str(result_path.relative_to(ROOT)),
                               detail_sha256=sha(result_path)))
        print(json.dumps(dict(status='EVALUATED', configuration=cid, class_name=cls,
                             elapsed_seconds=receipt['elapsed_seconds']), ensure_ascii=False), flush=True)
        return dict(status='EVALUATED', configuration=cid, class_name=cls)


def evaluate(allow_partial=False, class_names=None, configuration_ids=None):
    p, m = protocol()
    classes = list(m['classes']) if class_names is None else class_names
    configs = configurations(p) if configuration_ids is None else configuration_ids
    if not set(classes) <= set(m['classes']) or not set(configs) <= set(configurations(p)):
        raise ValueError('Only frozen execution classes/configurations are permitted')
    results = [evaluate_class(p, m, cid, cls) for cid in configs for cls in classes]
    incomplete = [r for r in results if r['status'] == 'NOT_READY']
    if incomplete and not allow_partial:
        raise RuntimeError(f'{len(incomplete)} requested class/configurations are not ready')
    return results


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--allow-partial', action='store_true')
    ap.add_argument('--class-name', action='append', dest='classes')
    ap.add_argument('--configuration', action='append', dest='configs')
    args = ap.parse_args()
    print(json.dumps(evaluate(args.allow_partial, args.classes, args.configs), ensure_ascii=False))
