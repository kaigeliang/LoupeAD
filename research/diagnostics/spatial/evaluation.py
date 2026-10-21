"""Post-export GT join, normal-only thresholds and paired spatial diagnostics."""
from dataclasses import dataclass
import hashlib
import numpy as np
from .baselines import ARMS, apply_baselines
from .geometry import binary_mask, project_annotation
from scipy.ndimage import binary_dilation


def calibration_partition(selection):
    """Only frozen IDs, no image/GT reads; 16 fit +16 threshold per class."""
    out, used = {}, set()
    for cls, d in selection['classes'].items():
        ids = d['calibration']
        queries = d['queries']['normal'] + d['queries']['anomaly']
        refs = {i for seed in d['references'].values() for paths in seed.values() for i in paths}
        if len(ids) != 32 or len(set(ids)) != 32 or len(set(queries)) != len(queries):
            raise ValueError('Frozen calibration/query inventory mismatch')
        if set(ids) & (set(queries) | refs) or set(queries) & refs:
            raise ValueError('Reference/calibration/development overlap')
        all_ids = set(ids) | set(queries) | refs
        if all_ids & used:
            raise ValueError('Cross-class identity overlap')
        used |= all_ids
        order = sorted(ids, key=lambda i: (hashlib.sha256(('P2-direction-v1|'+i).encode()).hexdigest(), i))
        out[cls] = dict(calibration_fit=order[:16], calibration_threshold=order[16:],
                        development_query=queries)
    return out


def require_partition(records, partition):
    """Optional strict binding for real cached scores before evaluation."""
    for r in records:
        if r.sample_id not in partition[r.class_name][r.role]:
            raise ValueError('Record not in frozen role partition')


def ranking_metrics(labels, scores):
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.shape != y.shape or not y.size or not np.isfinite(s).all() or not set(np.unique(y)) <= {0,1}:
        raise ValueError('Invalid ranking inputs')
    order = np.argsort(-s, kind='stable'); y = y[order].astype(int); s = s[order]
    end = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s)-1]
    tp = np.cumsum(y)[end].astype(float); fp = (end+1)-tp
    positives, negatives = int(y.sum()), int(len(y)-y.sum())
    ap = float(np.sum(np.diff(np.r_[0,tp])/positives * tp/(tp+fp))) if positives else None
    auc = float(np.trapz(np.r_[0,tp/positives], np.r_[0,fp/negatives])) if positives and negatives else None
    return dict(auroc=auc, ap=ap, positives=positives, negatives=negatives,
                status='MEASURED' if positives and negatives else 'SINGLE_CLASS')


def aupro(maps, gts, regions, valid_masks, limit=.30):
    """Exact tied-score curve, equal weight per region, linear FPR interpolation.

    Not pooled pixel recall. The normal-pixel FPR denominator includes normal
    pixels on both normal and anomalous images in the declared valid frame.
    """
    if not 0 < limit <= 1:
        raise ValueError('Invalid PRO integration limit')
    scores, negatives, masses = [], [], []
    nregions = 0
    for s, gt, rs, valid in zip(maps,gts,regions,valid_masks):
        mass = np.zeros_like(s, dtype=float)
        union = np.zeros_like(gt, dtype=bool)
        for region in rs:
            region = np.asarray(region, bool) & valid
            if region.any():
                nregions += 1
                mass[region] += 1/int(region.sum())
                union |= region
        if not np.array_equal(union, gt & valid):
            raise ValueError('Region identities must cover evaluated positive pixels')
        scores.append(s[valid]); negatives.append((~gt)[valid]); masses.append(mass[valid])
    s, neg, mass = np.concatenate(scores), np.concatenate(negatives), np.concatenate(masses)
    if not nregions or not neg.any():
        return dict(value=None, regions=nregions, normal_pixels=int(neg.sum()), fpr_limit=limit,
                    status='NO_REGIONS' if not nregions else 'NO_NORMAL_PIXELS')
    order = np.argsort(-s, kind='stable'); ordered = s[order]
    end = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(s)-1]
    x = np.r_[0,np.cumsum(neg[order])[end]/neg.sum()]
    y = np.r_[0,np.cumsum(mass[order])[end]/nregions]
    # Vertical segments cost zero area. Retain each segment: collapsing equal
    # FPR coordinates before interpolation can incorrectly inflate earlier area.
    area = 0.
    for x0,x1,y0,y1 in zip(x[:-1],x[1:],y[:-1],y[1:]):
        if x0 >= limit:
            break
        if x1 > x0:
            stop = min(x1,limit)
            end_y = y0+(y1-y0)*(stop-x0)/(x1-x0)
            area += (stop-x0)*(y0+end_y)/2
    return dict(value=float(area/limit), regions=nregions, normal_pixels=int(neg.sum()),
                fpr_limit=limit, normalized=True, tie_policy='whole tie groups; linear FPR interpolation', status='MEASURED')


def pixel_metrics(maps, gts, regions, valid_masks=None, limit=.30):
    if not maps or not (len(maps)==len(gts)==len(regions)):
        raise ValueError('Pixel inventory mismatch')
    if valid_masks is None:
        valid_masks = [np.ones_like(gt, bool) for gt in gts]
    if len(valid_masks) != len(maps):
        raise ValueError('Valid-mask inventory mismatch')
    checked = []
    for s,gt,rs,v in zip(maps,gts,regions,valid_masks):
        s=np.asarray(s,dtype=float);gt=binary_mask(gt);v=binary_mask(v)
        if s.shape!=gt.shape or gt.shape!=v.shape or not np.isfinite(s).all():
            raise ValueError('Pixel geometry/nonfinite error')
        if any(np.asarray(a).shape != s.shape for a in rs):
            raise ValueError('Component geometry mismatch')
        checked.append((s,gt,rs,v))
    if not sum(v.sum() for s,gt,rs,v in checked):
        return dict(status='NO_VALID_PIXELS', auroc=None, ap=None,
                    aupro=dict(value=None,status='NO_VALID_PIXELS', fpr_limit=limit))
    scores=np.concatenate([s[v] for s,gt,rs,v in checked])
    labels=np.concatenate([gt[v] for s,gt,rs,v in checked])
    result=ranking_metrics(labels,scores)
    result['aupro']=aupro([a[0] for a in checked],[a[1] for a in checked],
                          [a[2] for a in checked],[a[3] for a in checked],limit)
    return result


@dataclass(frozen=True)
class Thresholds:
    model: str
    class_name: str
    alpha: float
    normal_fit_ids: tuple
    threshold_ids: tuple
    maps: dict
    official_image: float


def normal_threshold(scores, alpha):
    a=np.asarray(scores,dtype=float)
    if a.ndim!=1 or not a.size or not np.isfinite(a).all() or not 0<alpha<1:
        raise ValueError('Invalid normal threshold fit')
    k=int(np.ceil((len(a)+1)*(1-alpha)))
    return float(np.sort(a)[k-1]) if k<=len(a) else float('inf')


def fit_thresholds(records, scale, alpha=.10):
    records=list(records);ids=[r.sample_id for r in records]
    if not records or any(r.role!='calibration_threshold' for r in records) or len(ids)!=len(set(ids)):
        raise ValueError('Only unique calibration_threshold records permitted')
    if set(ids)&set(scale.sample_ids):
        raise ValueError('Fit/threshold overlap')
    results=[apply_baselines(r,scale) for r in records]
    return Thresholds(scale.model,scale.class_name,alpha,scale.sample_ids,tuple(sorted(ids)),
                      {a:normal_threshold([d['maps'][a].max() for d in results],alpha) for a in ARMS},
                      normal_threshold([r.official_image_score for r in records],alpha))


@dataclass(frozen=True)
class Annotation:
    sample_id: str
    mask: np.ndarray
    image_label: int

    def validate(self):
        m=binary_mask(self.mask)
        if self.image_label not in (0,1) or bool(m.any()) != bool(self.image_label):
            raise ValueError('Image label/mask mismatch or missing GT')
        return self


def evaluate_group(records, annotations, scale, thresholds):
    """One model/class; strict ID join after scoring. Never fit on evaluation GT."""
    records=list(records);ids=[r.sample_id for r in records]
    if not records or len(set(ids))!=len(ids) or set(annotations)!=set(ids):
        raise ValueError('Evaluation requires exact, unique annotation/score IDs')
    if (thresholds.model,thresholds.class_name)!=(scale.model,scale.class_name) or thresholds.normal_fit_ids!=scale.sample_ids:
        raise ValueError('Threshold/statistics provenance mismatch')
    if set(ids)&(set(thresholds.threshold_ids)|set(scale.sample_ids)) or any(r.role!='development_query' for r in records):
        raise ValueError('Evaluation/calibration overlap or wrong role')
    results=[apply_baselines(r,scale) for r in records]
    projected=[];labels=[]
    for r in records:
        ann=annotations[r.sample_id].validate()
        if ann.sample_id!=r.sample_id:
            raise ValueError('Annotation identity mismatch')
        projected.append(project_annotation(ann.mask,r.geometry));labels.append(ann.image_label)
    official=ranking_metrics(labels,[r.official_image_score for r in records])
    normals=np.asarray(labels)==0;anomalies=~normals
    def decisions(values,threshold):
        pred=np.asarray(values)>threshold
        return dict(threshold=float(threshold) if np.isfinite(threshold) else None,
                    threshold_status='FINITE' if np.isfinite(threshold) else 'UNATTAINABLE_NORMAL_SAMPLE_SIZE',
                    normal_count=int(normals.sum()), anomaly_count=int(anomalies.sum()),
                    false_positive_images=int(pred[normals].sum()),
                    fpr=float(pred[normals].mean()) if normals.any() else None,
                    fpr_wilson95=wilson_interval(int(pred[normals].sum()),int(normals.sum())),
                    recall=float(pred[anomalies].mean()) if anomalies.any() else None)
    official.update(decisions([r.official_image_score for r in records],thresholds.official_image))
    out={};component_rows=[];native_rows=[]
    for r,p in zip(records,projected):
        for c in p['components']:
            occupied=c['native_occupancy']>0
            stages={s:r.maps[s] for s in ['native_pre_mask','native'] if s in r.maps}
            if 'native_layers' in r.maps:
                stages.update({f'native_layer_{i}':a for i,a in enumerate(r.maps['native_layers'])})
            for stage,a in stages.items():
                native_rows.append(dict(sample_id=r.sample_id,component_id=c['component_id'],stage=stage,
                    status='MEASURED_COARSE_FOOTPRINT' if occupied.any() else 'NOT_COVERED',
                    occupied_cells=int(occupied.sum()),occupancy_mass=c['native_occupancy_mass'],
                    maximum=float(a[occupied].max()) if occupied.any() else None,
                    occupancy_weighted_mean=float((a*c['native_occupancy']).sum()/c['native_occupancy_mass']) if occupied.any() else None))
    for arm in ARMS:
        maps=[d['maps'][arm] for d in results]
        full_gts=[p['full_gt'] for p in projected]
        full_regions=[[c['map_mask'] for c in p['components'] if c['map_mask'].any()] for p in projected]
        covered_gts=[];covered_regions=[];valids=[]
        for r,p,s in zip(records,projected,maps):
            rs=[c['covered_mask'] for c in p['components'] if c['status']=='COVERED']
            valid=p['valid_mask'].copy()
            for c in p['components']:
                if c['status']=='NOT_COVERED':valid &= ~c['map_mask']
            gt=np.logical_or.reduce(rs) if rs else np.zeros_like(valid)
            covered_gts.append(gt);covered_regions.append(rs);valids.append(valid)
            threshold=thresholds.maps[arm];prediction=s>threshold
            for c in p['components']:
                region=c['covered_mask'];measured=c['status']=='COVERED'
                ring=binary_dilation(region,iterations=3)&valid&~gt
                component_rows.append(dict(model=r.model,class_name=r.class_name,sample_id=r.sample_id,
                    component_id=c['component_id'],arm=arm,status=c['status'],
                    original_area=c['original_area'],native_occupancy_mass=c['native_occupancy_mass'],
                    maximum=float(s[region].max()) if measured else None,
                    hit=bool((prediction&region).any()) if measured else None,
                    pixel_recall=float(prediction[region].mean()) if measured else None,
                    local_ring_pixels=int(ring.sum()),
                    local_peak_minus_ring_median=float(s[region].max()-np.median(s[ring])) if measured and ring.any() else None,
                    background_peak=float(s[valid&~gt].max()) if (valid&~gt).any() else None))
        maxima=[s.max() for s in maps]
        extra_scores=ranking_metrics(labels,maxima)
        extra_scores.update(decisions(maxima,thresholds.maps[arm]))
        out[arm]=dict(full_map_frame=pixel_metrics(maps,full_gts,full_regions),
                      covered_diagnostic=pixel_metrics(maps,covered_gts,covered_regions,valids),
                      auxiliary_map_max_image=extra_scores,
                      predicted_pixels_outside_gt=int(sum(((s>thresholds.maps[arm])&~gt&v).sum()
                                                         for s,gt,v in zip(maps,covered_gts,valids))))
    paired=[]
    index={(r['sample_id'],r['component_id'],r['arm']):r for r in component_rows}
    for row in component_rows:
        if row['arm']=='official':continue
        base=index[row['sample_id'],row['component_id'],'official']
        paired.append(dict(sample_id=row['sample_id'],component_id=row['component_id'],arm=row['arm'],
                           status=row['status'],recovered=(row['hit'] and not base['hit']) if row['hit'] is not None else None,
                           harmed=(base['hit'] and not row['hit']) if row['hit'] is not None else None,
                           peak_delta=row['maximum']-base['maximum'] if row['maximum'] is not None else None))
    return dict(schema='spatial-evaluation-v1',model=scale.model,class_name=scale.class_name,
                status='OFFLINE_EVALUATION_ONLY',sample_ids=ids,official_image=official,arms=out,
                components=component_rows,native_components=native_rows,paired_components=paired,
                component_count=sum(len(p['components']) for p in projected),
                not_covered=sum(c['status']=='NOT_COVERED' for p in projected for c in p['components']),
                calibration=dict(normal_fit_ids=list(scale.sample_ids),threshold_ids=list(thresholds.threshold_ids),
                                 normal_mad_scale=scale.scale,alpha=thresholds.alpha,
                                 comparison='strict greater-than; image maxima for map thresholds'),
                baseline_parameters=results[0]['parameters'],
                metric_note='Frame is declared per model; full_map_frame is NOT automatically the course original-image benchmark. Covered scores are diagnostic; NOT_COVERED denominator retained. Native official image route unchanged.')


def wilson_interval(successes,n,z=1.959963984540054):
    if not n:return None
    p=successes/n;denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return [float(max(0,center-half)),float(min(1,center+half))]


def paired_pixel_bootstrap(maps_by_arm,gts,regions,valid_masks,strata,*,repeats=200,seed=17):
    """Percentile CIs over paired image clusters, NOT independent regions/pixels.

    Caller supplies per-image (class,label) strata. These are descriptive pilot
    intervals; no significance/benefit claim is inferred. Does not fit controls.
    """
    n=len(gts)
    if repeats<2 or len(strata)!=n or len(valid_masks)!=n or len(regions)!=n or 'official' not in maps_by_arm or any(len(v)!=n for v in maps_by_arm.values()):
        raise ValueError('Invalid paired bootstrap inventory')
    groups={}
    for i,s in enumerate(strata):groups.setdefault(tuple(s),[]).append(i)
    rng=np.random.default_rng(seed);deltas={a:{m:[] for m in ['ap','aupro']} for a in maps_by_arm if a!='official'}
    for _ in range(repeats):
        idx=np.concatenate([rng.choice(v,len(v),replace=True) for v in groups.values()])
        result={a:pixel_metrics([ss[i] for i in idx],[gts[i] for i in idx],
                    [regions[i] for i in idx],[valid_masks[i] for i in idx]) for a,ss in maps_by_arm.items()}
        for a,ms in deltas.items():
            for m,values in ms.items():
                value=lambda d:d['ap'] if m=='ap' else d['aupro']['value']
                left,right=value(result[a]),value(result['official'])
                if left is not None and right is not None:values.append(left-right)
    return dict(unit='image',paired=True,stratified=True,repeats=repeats,seed=seed,
                delta_percentile95={a:{m:dict(interval=np.quantile(v,[.025,.975]).tolist() if v else None,
                    valid_replicates=len(v)) for m,v in ms.items()} for a,ms in deltas.items()})
