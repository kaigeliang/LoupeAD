"""Frozen CPU-only diagnosis and one decision-only pixel-support control.

No production analyzer is imported. --self-test touches synthetic data only;
--check-inputs verifies provenance only. --run is intentionally explicit because
it evaluates the predeclared candidate on exposed development observations.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

PROTOCOL_SHA256 = 'd5391a5d59d913c9398cb4e6e2f1603c50e99704dd51df2d9bb4fd40d8790177'
PROTOCOL_PATH = Path('research/outputs/local_response_diagnosis_v1/protocol.json')
OLD = Path('research/outputs/rank_error_bridge_v1')
SOURCE = Path('research/outputs/p3_crop_boundary_v1/evidence/crop6_v1')
ORIGINALS = ('AD_P', 'W_same_readout', 'HiCrop', 'LoCrop', 'HiFusion', 'LoFusion')
MAPS = dict(zip(ORIGINALS, ('W', 'W', 'H', 'L', 'HF', 'LF')))
STRATA = ('small_gt_hit', 'large_gt_hit_only', 'pixel_positive_no_gt_hit', 'pixel_empty')
BASE, CAND = 'HiFusion', 'HF_pixel_supported'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as f:
        return json.load(f)


def read_csv(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def write_csv(path, rows, fields=None):
    fields = fields or (list(rows[0]) if rows else ['empty'])
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v
                        for k, v in row.items()})


def key(r):
    return r['class_name'], int(r['seed']), r['condition'], r['image']


def close(a, b, name, tol=1e-9):
    require(math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a)-float(b)) <= tol,
            'Parity failure: ' + name)


def frozen_threshold(values):
    require(len(values) == 50 and all(math.isfinite(float(v)) for v in values), 'Expected 50 finite calibration values')
    return sorted(values)[48]


def pixel_supported(alarm, raw_max, pixel_threshold):
    """GT-free, parameter-free gate; strict inequality preserves tie semantics."""
    require(math.isfinite(raw_max) and math.isfinite(pixel_threshold), 'Nonfinite pixel readout')
    return bool(alarm and raw_max > pixel_threshold)


def failure_stratum(pixel_positive, small_hits, large_hits):
    require(small_hits >= 0 and large_hits >= 0, 'Negative hit count')
    require(pixel_positive or not (small_hits or large_hits), 'Hit in an empty binary mask')
    if small_hits:
        return STRATA[0]
    if large_hits:
        return STRATA[1]
    return STRATA[2] if pixel_positive else STRATA[3]


def component_stats(components, map_name='HF'):
    small = [c for c in components if c['small']]
    large = [c for c in components if not c['small']]
    return dict(has_small=bool(small), only_small=bool(components) and not large,
                small_components=len(small), large_components=len(large),
                small_hits=sum(c['hits'][map_name] > 0 for c in small),
                large_hits=sum(c['hits'][map_name] > 0 for c in large),
                small_coverage_sum=sum(c['hits'][map_name]/c['area'] for c in small),
                all_coverage_sum=sum(c['hits'][map_name]/c['area'] for c in components))


def binary_metrics(rows, predictions, map_name='HF', ranking_scores=None):
    require(len(rows) == len(predictions), 'Prediction count')
    counts = collections.Counter()
    for r, pred in zip(rows, predictions):
        y = r['label']; counts[('TP' if pred else 'FN') if y else ('FP' if pred else 'TN')] += 1
        s = component_stats(r['components'], map_name)
        for name in ('small_components', 'small_hits', 'small_coverage_sum', 'all_coverage_sum'):
            counts[name] += s[name]
        counts['small_images'] += s['has_small']; counts['small_image_TP'] += bool(pred and s['has_small'])
        counts['only_small_images'] += s['only_small']; counts['only_small_TP'] += bool(pred and s['only_small'])
        counts['gated_small_hits'] += pred * s['small_hits']
        counts['gated_small_coverage_sum'] += pred * s['small_coverage_sum']
        counts['all_components'] += len(r['components'])
        counts['gated_all_hits'] += pred * (s['small_hits'] + s['large_hits'])
        counts['gated_all_coverage_sum'] += pred * s['all_coverage_sum']
    fields = ('TP FP FN TN small_images small_image_TP only_small_images only_small_TP small_components small_hits small_coverage_sum gated_small_hits gated_small_coverage_sum all_components gated_all_hits gated_all_coverage_sum').split()
    out = {k: counts[k] for k in fields}
    for name, num, den in [('recall', counts['TP'], counts['TP']+counts['FN']),
                           ('fpr', counts['FP'], counts['FP']+counts['TN']),
                           ('small_recall', counts['small_image_TP'], counts['small_images']),
                           ('only_small_recall', counts['only_small_TP'], counts['only_small_images']),
                           ('gated_small_hit_rate', counts['gated_small_hits'], counts['small_components']),
                           ('gated_small_mean_coverage', counts['gated_small_coverage_sum'], counts['small_components'])]:
        out[name] = num/den if den else None
    if ranking_scores is not None:
        # Used only to reproduce old metrics; the new binary gate has no rank score.
        out['auroc'], out['ap'] = rank_metrics([r['label'] for r in rows], ranking_scores)
    return out


def rank_metrics(labels, scores):
    groups = collections.defaultdict(lambda: [0, 0])
    for y, score in zip(labels, scores):
        require(math.isfinite(score), 'Nonfinite score')
        groups[score][int(y)] += 1
    npos, nneg = sum(labels), len(labels)-sum(labels)
    require(npos and nneg, 'AUROC requires both labels')
    neg_below = concordance = 0
    for score in sorted(groups):
        neg, pos = groups[score]
        concordance += pos * (neg_below + .5*neg)
        neg_below += neg
    tp = seen = ap = 0
    for score in sorted(groups, reverse=True):
        neg, pos = groups[score]; tp += pos; seen += pos + neg
        ap += (pos/npos) * (tp/seen)
    return concordance/(npos*nneg), ap


def verify_inputs(root):
    require(sha(root/PROTOCOL_PATH) == PROTOCOL_SHA256, 'Frozen protocol SHA mismatch')
    protocol = read_json(root/PROTOCOL_PATH)
    checked = {str(PROTOCOL_PATH): PROTOCOL_SHA256}
    def check(relative, expected):
        path = root/relative
        require(path.is_file() and sha(path) == expected, 'Input SHA mismatch: '+str(relative))
        checked[str(relative)] = expected
    for f, h in protocol['input_sha256'].items(): check(f, h)
    prior = read_json(root/OLD/'protocol.json')
    for f, h in prior['input_sha256'].items(): check(f, h)
    receipt = read_json(root/OLD/'results/receipt.json')
    ext = read_json(root/OLD/'map_extract/receipt.json')
    audit = read_json(root/OLD/'independent_audit.json')
    require(receipt['status'] == 'COMPLETE_VERIFIED_REPLAY', 'Old replay incomplete')
    require(audit['status'].startswith('PASS'), 'Old independent audit did not pass')
    for entry in (receipt, ext, audit):
        require(entry['protocol_sha256'] == sha(root/OLD/'protocol.json'), 'Old protocol chain')
    require(receipt['extractor_receipt_sha256'] == sha(root/OLD/'map_extract/receipt.json'), 'Extractor receipt chain')
    require(audit['producer_receipt_sha256'] == sha(root/OLD/'results/receipt.json'), 'Independent audit chain')
    require(audit['extractor_receipt_sha256'] == sha(root/OLD/'map_extract/receipt.json'), 'Independent extraction chain')
    for f,h in receipt['output_sha256'].items(): check(OLD/'results'/f,h)
    for f,h in ext['output_sha256'].items():
        check(OLD/'map_extract'/f,h)
        require(receipt['extracted_payload_sha256'][f] == h, 'Payload receipt chain')
    require(ext['source_receipt_sha256'] == protocol['source']['root_score_receipt_sha256'], 'Raw source receipt identity')
    # All consumed portable bytes are checked. Remote raw maps are not consumed,
    # and their historical hash receipt is not represented as a fresh byte audit.
    return protocol, checked, ext


def load_observations(root, protocol, ext):
    readouts = read_json(root/OLD/'map_extract/readouts.json.gz')
    lookup = {key(r): r for r in readouts}
    require(len(readouts) == len(lookup) == protocol['scope']['all_readout_rows'], 'Readout identities')
    comps = collections.defaultdict(list); comp_ids = set()
    for c in read_json(root/OLD/'map_extract/components.json.gz'):
        require(c['area'] > 0 and c['small'] == (c['area'] <= 196), 'Component size definition')
        require(all(0 <= v <= c['area'] for v in c['hits'].values()), 'Invalid component hit pixels')
        ident = key(c) + (c['component_id'],)
        require(ident not in comp_ids and key(c) in lookup, 'Component duplicate/unknown image')
        comp_ids.add(ident); comps[key(c)].append(c)
    evaluation = read_json(root/SOURCE/'evaluation/index.json')
    ev = {(r['class_name'],r['condition'],r['image']):r for r in evaluation}
    require(len(ev) == len(evaluation) == 3840, 'Evaluation index')
    all_rows = {}; px_by = {}; thresholds = {}; fits = {}
    for cls in protocol['scope']['classes']:
        for seed in protocol['scope']['seeds']:
            group = f'{cls}_s{seed}'; folder = root/SOURCE/'groups'/group
            rows = read_json(folder/'scores.json'); params = read_json(folder/'parameters.json')
            cal = [r for r in rows if r['group'] == 'normal_threshold']
            require(len(cal) == len({r['image'] for r in cal}) == 50, 'Calibration identities')
            require(all(r['condition'] == 'clean' and lookup[key(r)]['label'] == 0 for r in cal), 'Calibration must be clean normal')
            tp = params['arms'][BASE]['top']; mp = params['arms'][BASE]['max']
            require(tp['iqr'] > 0 and mp['iqr'] > 0, 'Degenerate HF scale')
            fits[cls,seed] = params['arms'][BASE]
            top_scores = {key(r):(lookup[key(r)]['maps']['HF']['top']-tp['median'])/tp['iqr'] for r in rows}
            for method in ORIGINALS:
                theta = frozen_threshold([r['scores'][method] for r in cal])
                close(theta, params['arms'][method]['threshold'], group+' image threshold '+method)
                thresholds[cls,seed,method] = theta
            thresholds[cls,seed,'HF_top'] = frozen_threshold([top_scores[key(r)] for r in cal])
            for name in ('W','H','L','HF','LF'):
                theta = frozen_threshold([lookup[key(r)]['maps'][name]['max'] for r in cal])
                close(theta, ext['groups'][group]['pixel_thresholds'][name], group+' pixel threshold '+name)
                px_by[cls,seed,name] = theta
            for r in rows:
                k = key(r); er = lookup[k]
                require(er['group'] == r['group'] and k[:2] == (cls,seed), 'Readout/score identity')
                raw_max = er['maps']['HF']['max']; zmax = (raw_max-mp['median'])/mp['iqr']
                close(max(top_scores[k],zmax),r['scores'][BASE],group+' reconstructed HF score')
                if r['group'] != 'test': continue
                require(k not in all_rows and r['condition'] in protocol['scope']['conditions'], 'Test identity/scope')
                e = ev[cls,r['condition'],r['image']]; cc = comps[k]
                require(int(e['label']) == int(er['label']), 'Label parity')
                require(sum(c['area'] for c in cc) == e['mask448_pixels'], 'GT area parity')
                positive = raw_max > px_by[cls,seed,'HF']; s = component_stats(cc)
                # Hits imply a nonempty thresholded map, independent of image label.
                stratum = failure_stratum(positive, s['small_hits'], s['large_hits'])
                scores = dict(r['scores']); scores['HF_top'] = top_scores[k]
                all_rows[k] = dict(class_name=cls,seed=seed,condition=k[2],image=k[3],label=int(e['label']),
                    scores=scores,components=cc,stats=s,raw_top=er['maps']['HF']['top'],raw_max=raw_max,
                    pixel_threshold=px_by[cls,seed,'HF'],pixel_positive=positive,stratum=stratum,zmax=zmax,
                    thresholds={m:thresholds[cls,seed,m] for m in ORIGINALS+('HF_top',)})
    require(len(all_rows) == protocol['scope']['test_observations'], 'Test count')
    require(len({k[3] for k in all_rows}) == protocol['scope']['unique_test_images'], 'Original image count')
    for r in all_rows.values():
        r['baseline'] = r['scores'][BASE] > r['thresholds'][BASE]
    return all_rows


def verify_old_metrics(root, observations):
    groups = collections.defaultdict(list)
    for k,r in sorted(observations.items()): groups[k[:3]].append(r)
    rebuilt = {}
    for group, rows in groups.items():
        for method in ORIGINALS+('HF_top',):
            scores = [r['scores'][method] for r in rows]
            pred = [score > r['thresholds'][method] for score,r in zip(scores,rows)]
            rebuilt[group+(method,)] = binary_metrics(rows,pred,MAPS.get(method,'HF'),scores)
    cells = read_csv(root/OLD/'results/cells.csv')
    require(len(cells) == len(rebuilt) == 504, 'Old cell coverage')
    fields = 'TP FP FN TN recall fpr auroc ap small_images small_image_TP small_recall only_small_images only_small_TP small_components small_hits small_coverage_sum gated_small_hits gated_small_coverage_sum'.split()
    for c in cells:
        actual = rebuilt[(c['class_name'],int(c['seed']),c['condition'],c['method'])]
        for f in fields:
            if c[f] == '' and actual[f] is None: continue
            close(actual[f],float(c[f]),'old cell '+f)
    im = read_csv(root/SOURCE/'evaluation/results/image_metrics.csv')
    for c in im:
        actual = rebuilt[(c['class_name'],int(c['seed']),c['condition'],c['arm'])]
        for f in ('TP','FP','FN','TN','recall','fpr','auroc','ap'):close(actual[f],float(c[f]),'old image '+f)
    pm = read_csv(root/SOURCE/'evaluation/results/pixel_metrics.csv')
    mapping = dict(zip(('W','H','L','HF','LF'),('W_same_readout','HiCrop','LoCrop','HiFusion','LoFusion')))
    for c in pm:
        actual=rebuilt[(c['class_name'],int(c['seed']),c['condition'],mapping[c['arm']])]; old=json.loads(c['counts'])
        for a,b in [('small_components','small_n'),('small_hits','small_hit'),('small_coverage_sum','small_coverage')]:close(actual[a],old[b],'old pixel '+a)
    require(len(im)==432 and len(pm)==360, 'Old metric coverage')
    return dict(rank_error_cells=504,original_image_cells=432,original_small_pixel_cells=360)


def prior_diagnosis(root, protocol, observations):
    prior = [r for r in read_csv(root/OLD/'results/paired_images.csv.gz')
             if r['baseline']==BASE and r['candidate']=='HF_top' and r['transition']=='TP_to_FN' and r['has_small']=='1']
    rows=[]; selected={}; lost=[]
    for p in prior:
        k=key(p);r=observations[k];s=r['stats']
        require(r['label']==1 and s['has_small'] and r['baseline'] and r['scores']['HF_top']<=r['thresholds']['HF_top'], 'Prior failure identity')
        for a,b in [('baseline_score',r['scores'][BASE]),('candidate_score',r['scores']['HF_top']),('baseline_threshold',r['thresholds'][BASE]),('candidate_threshold',r['thresholds']['HF_top'])]:close(float(p[a]),b,'Prior paired '+a)
        row={k:r[k] for k in ('class_name','seed','condition','image')}
        row.update(stratum=r['stratum'],only_small=int(s['only_small']),small_components=s['small_components'],large_components=s['large_components'],
                   small_local_hits=s['small_hits'],large_local_hits=s['large_hits'],small_local_coverage_sum=s['small_coverage_sum'],
                   original_score=r['scores'][BASE],top_only_score=r['scores']['HF_top'],original_threshold=r['thresholds'][BASE],top_only_threshold=r['thresholds']['HF_top'],
                   raw_top=r['raw_top'],raw_max=r['raw_max'],pixel_threshold=r['pixel_threshold'],zmax=r['zmax'],
                   max_dominates=int(r['zmax']>r['scores']['HF_top']))
        rows.append(row);selected[k]=r
        for c in r['components']:
            if c['small'] and c['hits']['HF']>0:
                lost.append(dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],component_id=c['component_id'],area=c['area'],baseline_hit_pixels=c['hits']['HF'],top_only_raw_hit_pixels=c['hits']['HF'],baseline_gated_hit=1,top_only_gated_hit=0,coverage=c['hits']['HF']/c['area']))
    require(len(selected)==len(rows)==protocol['prior_failure_cohort']['observations'], 'Prior observation count')
    by_image=collections.defaultdict(list)
    for r in rows:by_image[r['image']].append(r)
    require(len(by_image)==protocol['prior_failure_cohort']['unique_images'], 'Prior unique count')
    reps={r['image']:r for r in protocol['prior_failure_cohort']['representatives']}
    require(set(by_image)==set(reps), 'Frozen representative image identities')
    images=[]
    for image,rr in sorted(by_image.items()):
        count=collections.Counter(r['stratum'] for r in rr)
        require(len(rr)==reps[image]['lost_observations'], 'Frozen image repetition count')
        require(any(key(r)==key(reps[image]) for r in rr), 'Frozen representative observation')
        images.append(dict(image=image,class_name=rr[0]['class_name'],observations=len(rr),
                           exclusive_image_stratum=next(iter(count)) if len(count)==1 else 'mixed_across_observations',
                           strata_counts=dict(count),only_small_observations=sum(r['only_small'] for r in rr),
                           conditions=dict(collections.Counter(r['condition'] for r in rr)),
                           seeds=sorted({r['seed'] for r in rr}),representative_seed=reps[image]['seed'],representative_condition=reps[image]['condition']))
    old_lost=[r for r in read_csv(root/OLD/'results/small_component_changes.csv.gz') if r['baseline']==BASE and r['candidate']=='HF_top' and r['change']=='lost']
    old_ids={key(r)+(int(r['component_id']),):(int(r['area']),int(r['baseline_hit_pixels']),int(r['candidate_hit_pixels'])) for r in old_lost}
    actual_ids={key(r)+(r['component_id'],):(r['area'],r['baseline_hit_pixels'],r['top_only_raw_hit_pixels']) for r in lost}
    require(len(old_lost)==len(old_ids) and old_ids==actual_ids, 'Full old small-component loss list parity')
    tables=[]
    for dimension in ('class_name','condition','class_condition'):
        buckets=collections.defaultdict(list)
        expected = ((c, q) for c in protocol['scope']['classes'] for q in protocol['scope']['conditions']) if dimension == 'class_condition' else ((v,) for v in protocol['scope']['classes' if dimension == 'class_name' else 'conditions'])
        for group in expected:
            buckets[group] = []
        for r in rows:
            group=(r['class_name'],r['condition']) if dimension=='class_condition' else (r[dimension],)
            buckets[group].append(r)
        for group,rr in sorted(buckets.items()):
            tables.append(dict(dimension=dimension,group=' / '.join(group),observations=len(rr),unique_images=len({r['image'] for r in rr}),
                               only_small=sum(r['only_small'] for r in rr),mixed=sum(not r['only_small'] for r in rr),
                               **{s:sum(r['stratum']==s for r in rr) for s in STRATA},lost_small_component_hits=sum(r['small_local_hits'] for r in rr)))
    return rows,images,tables,lost


def summarize(cells, scopes):
    output=[]
    for scope in ['all4']+list(scopes):
        for method in (BASE,CAND):
            rr=[r for r in cells if r['method']==method and (scope=='all4' or r['condition']==scope)]
            total={k:sum(r[k] for r in rr) for k in ('TP','FP','FN','TN','small_images','small_image_TP','only_small_images','only_small_TP','small_components','gated_small_hits','gated_small_coverage_sum','gated_all_hits','gated_all_coverage_sum')}
            output.append(dict(scope=scope,method=method,cells=len(rr),macro_fpr=statistics.mean(r['fpr'] for r in rr),macro_recall=statistics.mean(r['recall'] for r in rr),
                **total,small_image_recall=total['small_image_TP']/total['small_images'] if total['small_images'] else None,
                only_small_image_recall=total['only_small_TP']/total['only_small_images'] if total['only_small_images'] else None,
                gated_small_hit_rate=total['gated_small_hits']/total['small_components'] if total['small_components'] else None,
                gated_small_mean_coverage=total['gated_small_coverage_sum']/total['small_components'] if total['small_components'] else None))
    return output


def quantile(values, probability):
    a=sorted(values);position=(len(a)-1)*probability;i=math.floor(position);j=math.ceil(position)
    return a[i]+(a[j]-a[i])*(position-i)


def bootstrap_intervals(observations, protocol):
    """One sampled image weight is shared by every seed and condition of that ID."""
    draws=protocol['bootstrap']['draws'];require(draws==2000,'Frozen bootstrap draws')
    rng=random.Random(protocol['bootstrap']['seed']);classes=protocol['scope']['classes'];conditions=protocol['scope']['conditions']
    strata=collections.defaultdict(set)
    for r in observations.values():strata[r['class_name'],r['label']].add(r['image'])
    ids={s:sorted(v) for s,v in strata.items()}
    # Per-original-image sufficient statistics retain every repeated decision.
    stat={}
    for scope in ['all4']+conditions:
        groups=collections.defaultdict(lambda: [0,0,0,0])
        for r in observations.values():
            if scope!='all4' and r['condition']!=scope:continue
            a=groups[r['class_name'],r['label'],r['image']];delta=int(r['candidate'])-int(r['baseline'])
            a[0]+=delta;a[1]+=1;a[2]+=delta*r['stats']['has_small'];a[3]+=r['stats']['has_small']
        stat[scope]=groups
    samples=collections.defaultdict(list)
    for _ in range(draws):
        weights={s:collections.Counter(rng.choices(ids[s],k=len(ids[s]))) for s in sorted(ids)}
        for scope,groups in stat.items():
            accum=collections.defaultdict(lambda:[0,0]);small_num=small_den=0
            for (cls,label,image),(delta,n,sd,sn) in groups.items():
                w=weights[cls,label].get(image,0);a=accum[cls,label];a[0]+=w*delta;a[1]+=w*n;small_num+=w*sd;small_den+=w*sn
            for label,metric in [(0,'macro_fpr_delta'),(1,'macro_recall_delta')]:
                samples[scope,metric].append(statistics.mean(accum[cls,label][0]/accum[cls,label][1] for cls in classes))
            require(small_den>0,'Undefined small-recall bootstrap replicate')
            samples[scope,'pooled_small_image_recall_delta'].append(small_num/small_den)
    return [dict(scope=s,metric=m,draws=draws,lower=quantile(v,.025),upper=quantile(v,.975),unit='fraction',
                 resampling_unit='original image; class/label stratified; shared seed/condition weights') for (s,m),v in sorted(samples.items())]


def evaluate_gate(observations, protocol):
    rows=[];removed=[];groups=collections.defaultdict(list);normal_bounds=collections.defaultdict(collections.Counter)
    invariant_count=0
    for k,r in sorted(observations.items()):
        new=pixel_supported(r['baseline'],r['raw_max'],r['pixel_threshold']);r['candidate']=new
        require(not new or r['baseline'],'Gate created alarm')
        # Boolean-mask identity follows from max(B)>theta iff B contains a pixel.
        # If an alarm is removed, B was empty; otherwise both final masks agree.
        require(new==r['baseline'] or not r['pixel_positive'],'Binary-mask logical identity')
        s=r['stats']
        require(new*s['small_hits']==r['baseline']*s['small_hits'],'Lost a small hit')
        require(new*(s['small_hits']+s['large_hits'])==r['baseline']*(s['small_hits']+s['large_hits']),'Lost a GT hit')
        close(new*s['small_coverage_sum'],r['baseline']*s['small_coverage_sum'],'Small coverage identity')
        close(new*s['all_coverage_sum'],r['baseline']*s['all_coverage_sum'],'All coverage identity')
        invariant_count+=1;groups[k[:3]].append(r)
        state=lambda pred:('TP' if pred else 'FN') if r['label'] else ('FP' if pred else 'TN')
        row=dict(class_name=k[0],seed=k[1],condition=k[2],image=k[3],label=r['label'],baseline_prediction=int(r['baseline']),candidate_prediction=int(new),
                 transition=state(r['baseline'])+'_to_'+state(new),pixel_positive=int(r['pixel_positive']),raw_max=r['raw_max'],pixel_threshold=r['pixel_threshold'],
                 original_score=r['scores'][BASE],original_threshold=r['thresholds'][BASE],stratum=r['stratum'],
                 has_small=int(s['has_small']),only_small=int(s['only_small']),small_local_hits=s['small_hits'],large_local_hits=s['large_hits'])
        rows.append(row)
        if new!=r['baseline']:removed.append(row)
        if not r['label']:
            c=normal_bounds[k[:3]];c['normal_observations']+=1
            if r['baseline']:
                c['baseline_FP']+=1;c['pixel_positive_FP' if r['pixel_positive'] else 'pixel_empty_FP']+=1
    cells=[]
    for (cls,seed,condition),rr in sorted(groups.items()):
        for method,field in [(BASE,'baseline'),(CAND,'candidate')]:
            cells.append(dict(class_name=cls,seed=seed,condition=condition,method=method,**binary_metrics(rr,[r[field] for r in rr])))
    require(len(groups)==72 and len(cells)==144,'Candidate 72-cell coverage')
    summaries=summarize(cells,protocol['scope']['conditions']);summary={(r['scope'],r['method']):r for r in summaries}
    new_small=[r for r in removed if r['label'] and r['has_small']]
    gates=dict(total_FP_strictly_reduced=summary['all4',CAND]['FP']<summary['all4',BASE]['FP'],
        each_condition_macro_FPR_nonincrease=all(summary[c,CAND]['macro_fpr']<=summary[c,BASE]['macro_fpr']+1e-12 for c in protocol['scope']['conditions']),
        each_condition_macro_recall_nondecrease=all(summary[c,CAND]['macro_recall']>=summary[c,BASE]['macro_recall']-1e-12 for c in protocol['scope']['conditions']),
        zero_new_any_small_FN=not new_small,zero_lost_original_small_component_hits=True)
    bounds=[]
    for (cls,seed,condition),c in sorted(normal_bounds.items()):
        bounds.append(dict(class_name=cls,seed=seed,condition=condition,normal_observations=c['normal_observations'],baseline_FP=c['baseline_FP'],
                           retained_pixel_positive_FP=c['pixel_positive_FP'],removable_pixel_empty_FP_upper_bound=c['pixel_empty_FP'],
                           realized_FP_removed=c['pixel_empty_FP'],family='Retain all pixel-positive images; suppress only pixel-empty original alarms'))
    invariance=dict(status='PASS_LOGICAL_IDENTITY_AND_COMPONENT_REPLAY',observations=invariant_count,
        identity='G_new * B_HF = G_HF * B_HF pointwise; B_HF = (HF > original pixel threshold)',
        proof='G_new=G_HF AND any(B_HF). If any(B_HF), gates agree; otherwise both final binary masks are empty.',
        raw_pixel_traversal_performed=False,raw_map_sample_checks=0,
        verification='All sealed finite HF max readouts, original pixel thresholds, all component hit/coverage records; no raw pixels reread',
        new_FP=0,recovered_FN=0,lost_gated_small_hits=0,lost_gated_all_hits=0,
        interpretation='Zero new FP/recovered FN and conserved binary localization are mathematical properties, not empirical method gains.')
    return rows,removed,cells,summaries,gates,bounds,invariance


def main(args):
    started=time.monotonic();root=args.root.resolve()
    protocol,checked,ext=verify_inputs(root)
    if args.check_inputs:
        print(json.dumps(dict(status='PASS_INPUT_HASHES_ONLY',verified_files=len(checked),candidate_evaluated=False)))
        return
    require(args.run and args.out is not None,'Use --run --out only after protocol/implementation review')
    out=args.out.resolve();require(not out.exists(),'Refuse to overwrite an existing output directory')
    observations=load_observations(root,protocol,ext)
    old_verified=verify_old_metrics(root,observations)
    failures,images,diagnosis,lost=prior_diagnosis(root,protocol,observations)
    rows,removed,cells,summaries,gates,bounds,invariance=evaluate_gate(observations,protocol)
    intervals=bootstrap_intervals(observations,protocol)
    out.mkdir(parents=True)
    for name,data in [('prior_failure_observations.csv',failures),('prior_failure_images.csv',images),('prior_failure_strata.csv',diagnosis),
                      ('prior_lost_small_components.csv',lost),('paired_observations.csv.gz',rows),('revoked_alarm_ids.csv',removed),
                      ('cells.csv',cells),('summary.csv',summaries),('paired_intervals.csv',intervals),('normal_FP_upper_bounds.csv',bounds)]:
        write_csv(out/name,data,fields=list(rows[0]) if name=='revoked_alarm_ids.csv' else None)
    write_json(out/'binary_mask_invariance.json',invariance)
    receipt=dict(status='COMPLETE_FROZEN_DEVELOPMENT_REPLAY',protocol_sha256=PROTOCOL_SHA256,analyzer_sha256=sha(__file__),input_sha256=checked,
        original_metrics_verified=old_verified,prior_failure_observations=len(failures),prior_failure_unique_images=len(images),prior_lost_small_component_hits=len(lost),
        test_observations=len(rows),unique_test_images=len({r['image'] for r in rows}),class_seed_condition_cells=72,method_cell_rows=144,
        candidate=CAND,new_AUROC_AP='NOT_DEFINED: decision-only control',gates=gates,screen='PASS_DESCRIPTIVE_SCREEN' if all(gates.values()) else 'NO_GO',
        revoked_alarm_decisions=len(removed),revoked_unique_images=len({r['image'] for r in removed}),
        revoked_normal_FP=sum(not r['label'] for r in removed),new_anomaly_FN=sum(r['label'] for r in removed),new_small_FN=sum(r['label'] and r['has_small'] for r in removed),
        invariance=invariance,bootstrap=dict(protocol['bootstrap'],implementation='Python random.Random(seed).choices within each class/label stratum per draw; same image weight for all seeds/conditions'),
        new_gpu_jobs=0,new_encoder_forwards=0,elapsed_seconds=time.monotonic()-started,
        raw_source_verification='Portable consumed inputs checked bytewise; historical raw-map provenance chained through frozen extraction receipt, no fresh raw-map byte audit',
        limitations=protocol['limits']+['Prior 64-image error cohort is selected development, not holdout.','Bootstrap is conditional on original normal calibration and exposed development; source groups unknown.','No new AUROC/AP is defined for the binary control.','The zero-loss localization property preserves binary pixel false positives too.'],
        output_sha256={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    write_json(out/'receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ['status','screen','gates','test_observations','revoked_alarm_decisions','new_anomaly_FN']}))


def self_test():
    require(frozen_threshold([0.]*48+[2.,2.])==2.,'Tied calibration')
    require(not pixel_supported(True,2.,2.),'Strict pixel tie')
    require(not pixel_supported(False,4.,2.),'No recovered alarms')
    require(not pixel_supported(True,1.,2.),'Empty mask alarm must be removed')
    require(failure_stratum(True,0,0)=='pixel_positive_no_gt_hit','GT-external hotspot')
    require(failure_stratum(True,0,1)=='large_gt_hit_only','Mixed GT only-large hit')
    require(failure_stratum(True,1,1)=='small_gt_hit','Mixed GT small-hit priority')
    for values in [[0.,1.,2.],[0.,1.,2.00001],[3.,3.,0.]]:
        b=[v>2. for v in values]
        for alarm in [False,True]:
            gate=pixel_supported(alarm,max(values),2.)
            require([alarm*x for x in b]==[gate*x for x in b],'Pointwise mask invariance')
    require(rank_metrics([0,1],[1.,1.])==(.5,.5),'Tied ranking parity')
    print('PASS synthetic: strict ties, empty-mask suppression, GT-external/mixed strata, binary-mask conservation, tied old ranking')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--out',type=Path)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run',action='store_true');mode.add_argument('--check-inputs',action='store_true');mode.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    else:main(args)
