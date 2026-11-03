"""Independent fixed-model prospective-source audit; CPU only, no producer imports.
Geometry/edit primitives inherited from the independent archived transfer auditor.
"""
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def key(image):
    return hashlib.sha256(image.encode()).hexdigest()[:20]


class Checks:
    def __init__(self):
        self.counts = Counter()
        self.maximum_errors = defaultdict(float)

    def yes(self, condition, tag, context=''):
        if not condition:
            raise AssertionError((tag, context))
        self.counts[tag] += 1

    def close(self, actual, expected, tag, atol=1e-8, context=''):
        a, b = np.asarray(actual, float), np.asarray(expected, float)
        self.yes(a.shape == b.shape, 'shape:' + tag, context)
        self.yes(bool(np.isfinite(a).all() and np.isfinite(b).all()), 'finite:' + tag, context)
        error = float(np.max(np.abs(a - b))) if a.size else 0.
        self.maximum_errors[tag] = max(self.maximum_errors[tag], error)
        self.yes(error <= atol, tag, (context, error, atol))


def canonical(rgb):
    return np.array(Image.fromarray(rgb).resize((448, 448), Image.Resampling.BILINEAR))


def reconstruct_map(raw, keep):
    # Half-pixel bilinear resize with boundary replication, independent of cv2.
    source = np.asarray(raw, float) * keep
    xy = np.maximum(0., np.minimum(31., (np.arange(448) + .5) / 14 - .5))
    low = np.floor(xy).astype(int)
    high = np.minimum(low + 1, 31)
    frac = xy - low
    temp = source[:, low] * (1 - frac)[None, :] + source[:, high] * frac[None, :]
    result = temp[low] * (1 - frac)[:, None] + temp[high] * frac[:, None]
    # scipy ndimage reflect is half-sample symmetric; sigma4, truncate4 => radius16.
    offsets = np.arange(-16, 17)
    kernel = np.exp(-(offsets ** 2) / 32)
    kernel /= kernel.sum()
    for axis in (0, 1):
        pads = [(0, 0), (0, 0)]
        pads[axis] = (16, 16)
        padded = np.pad(result, pads, mode='symmetric')
        result = sum(weight * (padded[i:i+448, :] if axis == 0 else padded[:, i:i+448])
                     for i, weight in enumerate(kernel))
    return result.astype(np.float32)


def reconstruct_anchors(keep):
    valid = np.zeros((32, 32), bool)
    for r in range(1, 31):
        for c in range(1, 31):
            valid[r, c] = keep[r-1:r+2, c-1:c+2].all()
    result = []
    for anchor in range(4):
        r0, c0 = (anchor // 2) * 16, (anchor % 2) * 16
        candidates = [(r, c) for r in range(r0, r0+16) for c in range(c0, c0+16)
                      if valid[r, c]]
        if not candidates:
            result.append(dict(anchor=anchor, valid=False, row=None, col=None, box=None))
            continue
        r, c = min(candidates, key=lambda rc: ((rc[0]-r0-7.5)**2 + (rc[1]-c0-7.5)**2, rc))
        x, y = 14*c + 7, 14*r + 7
        result.append(dict(anchor=anchor, valid=True, row=r, col=c, box=[x-14, y-14, x+14, y+14]))
    return result


def reconstruct_edit(native, anchor, family, amplitude, image):
    if not anchor['valid']:
        return native.copy(), None, 0.
    height, width = native.shape[:2]
    x0, y0, x1, y1 = anchor['box']
    left, top, right, bottom = (round(x0*width/448), round(y0*height/448),
                                round(x1*width/448), round(y1*height/448))
    patch = native[top:bottom, left:right].astype(float)
    yc = (np.arange(top, bottom) + .5) * 448 / height - (y0+y1)/2
    xc = (np.arange(left, right) + .5) * 448 / width - (x0+x1)/2
    Y, X = np.meshgrid(yc, xc, indexing='ij')
    index = anchor['anchor']
    polarity = 1 if hashlib.sha256((image+'|'+str(index)).encode()).digest()[0] & 1 else -1
    if family == 'line':
        length_axis, cross_axis = (X, Y) if index % 2 == 0 else (Y, X)
        line = (np.abs(length_axis) < 7) & (np.abs(cross_axis) < 1)
        proposal = patch + polarity * amplitude * line[:, :, None]
    elif family == 'chroma':
        radius_squared = X*X + Y*Y
        shape = np.where(radius_squared < 49, np.exp(-radius_squared/24.5), 0.)
        color = np.array([1. if (channel-index % 3) % 3 == 0 else -.5 for channel in range(3)])
        proposal = patch + polarity * amplitude * shape[:, :, None] * color
    else:
        axis = 1 if index % 2 == 0 else 0
        n = patch.shape[axis]
        order = ((np.arange(n) - max(1, round(n/4))) % n if family == 'shift'
                 else np.arange(n-1, -1, -1))
        donor = np.take(patch, order, axis=axis)
        wy = np.sin(np.pi * (np.arange(bottom-top)+.5)/(bottom-top))**2
        wx = np.sin(np.pi * (np.arange(right-left)+.5)/(right-left))**2
        proposal = patch + amplitude * (wy[:, None]*wx[None, :])[:, :, None] * (donor-patch)
    fraction = float(np.count_nonzero((proposal < 0) | (proposal > 255)) / proposal.size)
    changed = native.copy()
    changed[top:bottom, left:right] = np.rint(np.minimum(255, np.maximum(0, proposal))).astype(np.uint8)
    return changed, [left, top, right, bottom], fraction


def fitted_prediction(x, y, test, penalty):
    # Solve augmented least squares, not producer's normal equations.
    x, y, test = np.array(x, float), np.array(y, float), np.array(test, float)
    mu = np.sum(x, axis=0) / len(x)
    sd = np.sqrt(np.sum((x-mu)**2, axis=0) / len(x))
    sd[sd < 1e-12] = 1.
    z = (x-mu)/sd
    design = np.column_stack((np.ones(len(x)), z))
    regularizer = np.zeros((x.shape[1], x.shape[1]+1))
    regularizer[:, 1:] = np.sqrt(penalty) * np.eye(x.shape[1])
    matrix = np.vstack((design / np.sqrt(len(x)), regularizer))
    response = np.r_[y / np.sqrt(len(x)), np.zeros(x.shape[1])]
    beta = np.linalg.lstsq(matrix, response, rcond=None)[0]
    return np.column_stack((np.ones(len(test)), (test-mu)/sd)) @ beta


def linear_quantile(values, q):
    ordered = np.sort(np.asarray(values, float))
    position = q * (len(ordered)-1)
    a, b = math.floor(position), math.ceil(position)
    return float(ordered[a] * (b-position) + ordered[b] * (position-a)) if a != b else float(ordered[a])


def clustered_interval(values, protocol):
    rng = np.random.Generator(np.random.PCG64(protocol['bootstrap_seed']))
    total = np.zeros(protocol['bootstrap_replicates'])
    for class_values in values:
        v = np.asarray(class_values)
        indices = rng.integers(low=0, high=len(v), size=(len(total), len(v)))
        total += np.sum(v[indices], axis=1) / len(v) / len(values)
    return [linear_quantile(total, .025), linear_quantile(total, .975)]


ARMS = ['simple', 'probe', 'shuffle']
MODES = ['same', 'cross']


def features(records, family, arm, salt):
    rows, truth = [], []
    for record in records:
        rotation = 1 + int.from_bytes(hashlib.sha256((salt+'|shuffle|'+record['image']).encode()).digest()[:4], 'big') % 3
        for anchor in range(4):
            data = record['anchors'][anchor]
            for strength, amplitude in enumerate([.5, 1.]):
                measure = data['measures'][4+2*family+strength]
                controls = data['controls'] + [v['energy'] for v in data['measures'][:4]]
                controls += [amplitude, measure['energy'], measure['changed_fraction'], measure['clipped_fraction']]
                reduced = [value for index, value in enumerate(controls) if index not in (3,4,6,26)]
                if arm != 'simple':
                    where = anchor if arm == 'probe' else (anchor+rotation) % 4
                    reduced += [v['delta'] for v in record['anchors'][where]['measures'][:4]]
                rows.append(reduced);truth.append(measure['delta'])
    return np.asarray(rows,float),np.asarray(truth,float)


def recursive_compare(actual, expected, check, prefix='summary'):
    if isinstance(expected,dict):
        for key,value in expected.items():
            check.yes(key in actual,'summary_key',prefix+'.'+key)
            recursive_compare(actual[key],value,check,prefix+'.'+key)
    elif isinstance(expected,list):
        check.yes(len(actual)==len(expected),'summary_length',prefix)
        for i,value in enumerate(expected):
            recursive_compare(actual[i],value,check,prefix+'.'+str(i))
    elif expected is None:
        check.yes(actual is None,'summary_none',prefix)
    elif isinstance(expected,(str,int)):
        check.yes(actual==expected,'summary_discrete',prefix)
    else:
        check.close(actual,expected,'summary_numeric',1e-11,prefix)


def statistics(prediction,target,names,p):
    n=len(names)
    rng=np.random.Generator(np.random.PCG64(p['bootstrap_seed']))
    draws=rng.integers(0,n,size=(p['bootstrap_replicates'],n))
    def ratio(a,b):
        denominator=sum(a)/len(a)
        if denominator<=1e-12:raise ValueError('Degenerate relative endpoint')
        return 1-(sum(b)/len(b))/denominator
    def interval(a,b):
        values=[]
        # Full ratio recomputed in each shared source draw; no fixed denominator.
        for indices in draws:
            selected_a=[a[i] for i in indices];selected_b=[b[i] for i in indices]
            denominator=sum(selected_a)/len(selected_a)
            if denominator<=1e-12:raise ValueError('Degenerate bootstrap endpoint')
            values.append(1-(sum(selected_b)/len(selected_b))/denominator)
        return [linear_quantile(values,.025),linear_quantile(values,.975)]
    output={}
    for mode,name in enumerate(MODES):
        losses=np.empty((3,n));direction_losses=np.empty((2,3,n))
        for arm in range(3):
            for source in range(n):
                for family in range(2):
                    targetfamily=family if mode==0 else 1-family
                    values=[abs(float(prediction[model,family,arm,mode,source,row])-float(target[targetfamily,source,row]))
                            for model in range(12) for row in range(8)]
                    direction_losses[family,arm,source]=sum(values)/len(values)
                losses[arm,source]=(direction_losses[0,arm,source]+direction_losses[1,arm,source])/2
        simple,probe,shuffle=losses
        def describe(a,b,with_interval=False,primary=False):
            try:
                effect=ratio(a,b)
                result=dict(relative_improvement=effect,reason=None)
                if with_interval:result['ci95']=interval(a,b)
                return result
            except ValueError as exc:
                if primary:raise
                result=dict(relative_improvement=None,reason=str(exc))
                if with_interval:result['ci95']=None
                return result
        main=describe(simple,probe,with_interval=True,primary=name=='cross')
        shuffled=describe(shuffle,probe,with_interval=True)
        output[name]=dict(mae={arm:float(sum(losses[a])/n) for a,arm in enumerate(ARMS)},**main,
            shuffle_relative=shuffled['relative_improvement'],shuffle_ci95=shuffled['ci95'],shuffle_reason=shuffled['reason'],
            source_wins=int(sum(a>b for a,b in zip(simple,probe))),sources=n,
            leave_one_source_out=[dict(omitted=image,**describe([simple[j] for j in range(n) if j!=i],[probe[j] for j in range(n) if j!=i])) for i,image in enumerate(names)],
            per_direction={op:describe(direction_losses[f,0],direction_losses[f,1]) for f,op in enumerate(['shift','flip'])},
            source_losses=[dict(image=image,**{arm:float(losses[a,i]) for a,arm in enumerate(ARMS)}) for i,image in enumerate(names)])
    lo,hi=output['cross']['ci95']
    decision='PROSPECTIVE_SOURCE_INCREMENT_SUPPORTED' if lo>0 else ('NOT_SUPPORTED_NEW_SOURCES' if hi<=0 else 'INCONCLUSIVE')
    return dict(status=decision,primary='cross',metrics=output,replacement='NOT_ASSESSED')


def audit_confirmation(args,check):
    repo,run=args.repo,args.run
    stage=repo/'research/outputs/probe_confirmation_v1'
    p=read(stage/'protocol.json');seal=read(stage/'freeze.json');manifest=read(run/'manifest.json')
    models=read(run/'models.json');receipt=read(run/'inference/receipt.json');results=read(run/'results.json')
    limitations=[]
    for path,digest_expected in seal['sources'].items():
        check.yes(digest(repo/path)==digest_expected,'frozen_source_identity',path)
    for path,digest_expected in seal['prepared'].items():
        check.yes(digest(run/path)==digest_expected,'frozen_prepared_identity',path)
    for path,expected in [(args.prior/'manifest.json',p['prior_manifest_sha256']),
                          (args.prior/'inference/artifacts.json',p['prior_artifacts_sha256']),
                          (args.prior/'forward_ledger.jsonl',p['prior_ledger_sha256']),
                          (args.refit/'fits.json',p['refit_fits_sha256']),
                          (repo/'research/outputs/course_p1p2/manifest.json',p['course_manifest_sha256'])]:
        check.yes(digest(path)==expected,'prior_input_identity',str(path))
    check.yes(receipt['status']=='ENGINEERING_PASS','engineering_receipt')
    check.yes(receipt['manifest_sha256']==digest(run/'manifest.json'),'receipt_manifest')
    check.yes(receipt['ledger_sha256']==digest(run/'forward_ledger.jsonl'),'receipt_ledger')
    check.yes(receipt['artifacts_sha256']==digest(run/'inference/artifacts.json'),'receipt_artifacts')
    for path,value in read(run/'inference/artifacts.json').items():
        check.yes(digest(run/'inference'/path)==value,'inference_artifact_identity',path)
    check.yes(receipt['seconds']<=p['wall_seconds'],'reported_wall_budget')
    prior_ledger=[json.loads(line) for line in (args.prior/'forward_ledger.jsonl').read_text().splitlines()]
    ledger=[json.loads(line) for line in (run/'forward_ledger.jsonl').read_text().splitlines()]
    check.yes(len(prior_ledger)==p['prior_forwards']==receipt['prior_forwards']==3400,'prior_charged_forwards')
    check.yes([r['n'] for r in prior_ledger]==list(range(1,3401)),'prior_ledger_continuity')
    check.yes([r['n'] for r in ledger]==list(range(1,len(ledger)+1)),'new_ledger_continuity')
    check.yes(len(ledger)==p['planned_new_forwards']==receipt['new_forwards']==578,'new_charged_forwards')
    check.yes(len(ledger)<=p['new_forward_cap'] and len(ledger)+len(prior_ledger)<=p['cumulative_cap'],'cumulative_hard_cap')
    check.yes(receipt['cumulative_forwards']==3978,'reported_cumulative')
    expected_ids=[f'reference|{r["image"]}|{angle}' for r in manifest['references'] for angle in p['rotations']]
    expected_ids += [f'parity|{r["image"]}' for r in manifest['parities']]
    for r in manifest['samples']:
        expected_ids += [f'clean|{r["image"]}',f'sham|{r["image"]}']
        expected_ids += [f'edit|{r["image"]}|{a}|{family}|{amplitude}' for a in range(4) for family,amplitude in p['probes']+p['challenges']]
    check.yes([r['identity'] for r in ledger]==expected_ids,'exact_forward_identity_order')
    old=read(args.prior/'manifest.json');course=read(repo/'research/outputs/course_p1p2/manifest.json')
    excluded={r['image']:r for r in old['exclusions']+old['samples']+[r for rows in old['parities'].values() for r in rows]}
    for rows in old['references'].values():
        for r in rows:excluded[r['image']]=r
    check.yes(set(excluded)==set(r['image'] for r in manifest['excluded']),'complete_exclusion_pool')
    check.yes(len(manifest['samples'])==p['sources']==16,'planned_new_sources')
    check.yes(len(set(r['image'] for r in manifest['samples']))==16,'unique_new_source_IDs')
    check.yes(not set(excluded).intersection(r['image'] for r in manifest['samples']),'new_source_ID_isolation')
    for field in ['sha256','rgb_sha256','canonical_sha256']:
        oldhash={r[field] for r in manifest['excluded']};newhash=[r[field] for r in manifest['samples']]
        check.yes(not oldhash.intersection(newhash) and len(set(newhash))==16,'new_source_'+field+'_isolation')
    native_cache={}
    for record in manifest['excluded']+manifest['samples']+manifest['references']+manifest['parities']:
        image=record['image']
        with Image.open(args.data/image) as im:rgb=np.asarray(im.convert('RGB')).copy()
        identity=dict(sha256=digest(args.data/image),rgb_sha256=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest(),
                      canonical_sha256=hashlib.sha256(canonical(rgb).tobytes()).hexdigest(),native_wh=[rgb.shape[1],rgb.shape[0]])
        for field,value in identity.items():check.yes(record[field]==value,'native_'+field,image)
        if image in excluded:
            check.yes(identity['sha256']==excluded[image]['sha256'] and identity['rgb_sha256']==excluded[image]['rgb_sha256'],'old_source_byte_continuity',image)
        if image in {r['image'] for r in manifest['samples']}:native_cache[image]=rgb
    order=lambda image:hashlib.sha256((p['selection_salt']+'|'+image).encode()).digest()
    candidates=sorted([r['image'] for r in course['samples'] if r['class_name']=='capsules' and r['role']=='train' and r['label']==0 and r['image'] not in excluded],key=order)
    seen={field:{r[field] for r in manifest['excluded']} for field in ['sha256','rgb_sha256','canonical_sha256']}
    selected=[];skipped=[]
    for image in candidates:
        with Image.open(args.data/image) as im:rgb=np.asarray(im.convert('RGB')).copy()
        current=dict(sha256=digest(args.data/image),rgb_sha256=hashlib.sha256(str(rgb.shape).encode()+rgb.tobytes()).hexdigest(),
                     canonical_sha256=hashlib.sha256(canonical(rgb).tobytes()).hexdigest())
        if any(current[field] in seen[field] for field in seen):skipped.append(image);continue
        selected.append(image)
        for field in seen:seen[field].add(current[field])
        if len(selected)==16:break
    check.yes(selected==[r['image'] for r in manifest['samples']],'exact_new_source_selection')
    check.yes(skipped==manifest['duplicate_skips'],'exact_duplicate_skip_log')
    check.yes([r['image'] for r in manifest['references']]==[r['image'] for r in old['references']['capsules']],'fixed_reference_identity')
    expected_parity=sorted(r['image'] for r in old['samples'] if r['class_name']=='capsules')[:2]
    check.yes([r['image'] for r in manifest['parities']]==expected_parity,'parity_identity_selection')
    for record,reported in zip(manifest['parities'],receipt['parity']):
        check.yes(reported['image']==record['image'] and reported['raw_max_error']<=p['parity_tolerance'] and reported['keep_equal'],'reported_parity')
        check.yes(digest(args.prior/record['raw_relative'])==record['raw_sha256'],'old_parity_array_identity')
        new_path=run/'inference'/('parity_'+key(record['image'])+'.npz')
        if new_path.exists():
            with np.load(new_path,allow_pickle=False) as a,np.load(args.prior/record['raw_relative'],allow_pickle=False) as b:
                newraw=a['raw'];newkeep=a['keep'];oldraw=b['raw'][0];oldkeep=b['keep']
            check.yes(newraw.shape==oldraw.shape,'new_parity_map_shape')
            error=float(np.max(np.abs(newraw-oldraw)))
            check.yes(error<=p['parity_tolerance'] and np.array_equal(newkeep,oldkeep),'independent_full_grid_parity')
            check.close(reported['raw_max_error'],error,'parity_report_recomputed',0.)
        else:
            limitations.append('New parity map not stored for '+record['image']+'; only logged parity and old array hash checked.')
    previous_models=[r for r in read(args.refit/'fits.json') if r['class_name']=='capsules' and r['recipe']=='dedup_nested']
    check.yes(models['refit_fits_sha256']==p['refit_fits_sha256'],'models_old_fit_identity')
    check.yes(models['states']==previous_models and len(previous_models)==72,'all_fixed_states_exactly_preserved')
    state_keys=[(r['seed'],r['fold'],r['train_operator'],r['arm']) for r in previous_models]
    check.yes(len(set(state_keys))==72,'unique_fixed_states')
    group_keys=sorted({(r['seed'],r['fold']) for r in previous_models})
    check.yes(group_keys==[(seed,fold) for seed in [17,29,43] for fold in range(4)],'twelve_fixed_groups')
    for record in previous_models:
        check.yes(not set(record['fit_sources']+record['evaluation_sources']).intersection(selected),'all_old_model_source_isolation')
    threshold=read(repo/'research/outputs/course_p1p2/metrics_by_class.json')['ad_common448_k4_s17']['capsules']
    records=[];incomplete=[]
    for sample in manifest['samples']:
        image=sample['image'];entry=read(run/'inference'/(key(image)+'.json'))
        for field,value in sample.items():check.yes(entry[field]==value,'new_record_identity',(image,field))
        with np.load(run/'inference'/(key(image)+'.npz'),allow_pickle=False) as a:raw,keep=a['raw'],a['keep']
        check.yes(raw.shape==(34,32,32) and keep.shape==(32,32),'raw_map_shapes')
        check.yes(np.isfinite(raw).all() and raw.min()>=0,'finite_nonnegative_raw')
        sham=float(np.max(np.abs(raw[0]-raw[1])))
        check.yes(sham<=p['sham_tolerance'],'identity_sham')
        check.close(entry['sham_error'],sham,'recorded_sham',0.)
        aa=reconstruct_anchors(keep)
        check.yes([r['anchor'] for r in entry['anchors']]==aa,'independent_anchor_geometry')
        base=canonical(native_cache[image]);amap=reconstruct_map(raw[0],keep)
        top=np.sort(np.where(keep,raw[0],0).ravel())[-10:].astype(float)
        bound=11*np.finfo(raw.dtype).eps*max(float(np.mean(np.abs(top))),np.finfo(raw.dtype).tiny)
        check.close(entry['clean_score'],float(top.mean()),'float32_top_score',bound)
        for index,anchor in enumerate(aa):
            record=entry['anchors'][index]
            if not anchor['valid']:
                check.yes(record['controls'] is None and record['measures']==[None]*8,'invalid_anchor_preserved')
                continue
            l,t,r,b=anchor['box'];local=amap[t:b,l:r];pixels=base[t:b,l:r].astype(float)/255;gray=pixels.mean(axis=2)
            controls=[float(local.mean()),float(local.max()),float(local.std()),threshold['threshold']-entry['clean_score'],threshold['map_threshold']-float(local.max()),entry['clean_score'],
                      float(gray.mean()),float(gray.std()),float(np.abs(gray[1:]-gray[:-1]).mean()),float(np.abs(gray[:,1:]-gray[:,:-1]).mean()),
                      *pixels.mean(axis=(0,1)).tolist(),*pixels.std(axis=(0,1)).tolist(),anchor['row']/31,anchor['col']/31,float(keep.mean())]
            check.close(record['controls'],controls,'full_clean_controls',2e-7)
            for edit,(family,amplitude) in enumerate(p['probes']+p['challenges']):
                changed,box,clipped=reconstruct_edit(native_cache[image],anchor,family,amplitude,image)
                processed=canonical(changed);meta=entry['edits'][8*index+edit]
                check.yes(meta['anchor']==index and meta['family']==family and meta['amplitude']==amplitude,'edit_identity')
                check.yes(meta['native_box']==box,'native_edit_geometry')
                check.yes(meta['canonical_sha256']==hashlib.sha256(processed.tobytes()).hexdigest(),'edit_canonical_SHA')
                difference=(processed[t:b,l:r].astype(float)-base[t:b,l:r])/255
                emap=reconstruct_map(raw[2+8*index+edit],keep)
                expected=dict(delta=float((emap-amap)[t:b,l:r].mean()),energy=float(np.sqrt(np.mean(difference*difference))),
                              changed_fraction=float(np.any(difference!=0,axis=2).mean()),clipped_fraction=clipped)
                for field,value in expected.items():check.close(record['measures'][edit][field],value,'edit_'+field,2e-7 if field=='delta' else 1e-12)
        complete=all(a['anchor']['valid'] and all(v is not None and v['energy']>p['energy_min'] for v in a['measures']) for a in entry['anchors'])
        check.yes(entry['complete']==complete,'complete_support_recomputed')
        (records if complete else incomplete).append(entry if complete else image)
    check.yes(results['complete']==len(records),'complete_source_count')
    if len(records)<p['min_complete']:
        check.yes(results['status']=='INCONCLUSIVE_SUPPORT','insufficient_support_verdict')
        return dict(status='PASS_SUPPORT_STOP_VERIFIED',complete=len(records),limitations=limitations)
    check.yes(results.get('excluded',[])==incomplete,'incomplete_exclusion_list')
    n=len(records);names=[r['image'] for r in records]
    saved_predictions=(run/'predictions.npz').is_file()
    if saved_predictions:
        with np.load(run/'predictions.npz',allow_pickle=False) as a:prediction,target=a['predictions'],a['targets']
        check.yes(np.isfinite(prediction).all() and np.isfinite(target).all(),'finite_predictions')
    else:
        check.yes(results['status']=='INCONCLUSIVE_METRIC','only_metric_stop_can_omit_predictions')
        prediction=np.empty((12,2,3,2,n,8))
        target=np.stack([features(records,f,'simple',p['shuffle_salt'])[1].reshape(n,8) for f in range(2)])
    check.yes(prediction.shape==(12,2,3,2,n,8),'fixed_prediction_axes')
    check.yes(target.shape==(2,n,8),'target_axes')
    for family in range(2):
        _,truth=features(records,family,'simple',p['shuffle_salt'])
        check.close(target[family].ravel(),truth,'target_saved_raw_delta',0.)
    bykey={(r['seed'],r['fold'],r['train_operator'],r['arm']):r for r in previous_models}
    for group,(seed,fold) in enumerate(group_keys):
        for family,operator in enumerate(['shift','flip']):
            for a,arm in enumerate(ARMS):
                state=bykey[seed,fold,operator,arm]['model_state']
                mu=np.asarray(state['mean']);sd=np.asarray(state['std']);coef=np.asarray(state['coefficient'])
                check.yes(np.isfinite(mu).all() and np.isfinite(sd).all() and np.isfinite(coef).all() and (sd>0).all(),'fixed_state_valid')
                for mode in range(2):
                    x,_=features(records,family if mode==0 else 1-family,arm,p['shuffle_salt'])
                    # Separate standardization and explicit weighted sum, no producer apply_state.
                    standardized=(x-mu)/sd
                    y=np.sum(standardized*coef,axis=1)+float(state['intercept'])
                    if saved_predictions:
                        check.close(prediction[group,family,a,mode].ravel(),y,'fixed_model_prediction',1e-11)
                    else:
                        prediction[group,family,a,mode]=y.reshape(n,8)
    try:
        rebuilt=statistics(prediction,target,names,p)
    except ValueError as exc:
        check.yes(results['status']=='INCONCLUSIVE_METRIC' and results['reason']==str(exc),'primary_metric_stop_independently_reconstructed')
        return dict(status='PASS_METRIC_STOP_VERIFIED',complete_sources=n,limitations=limitations,audit_encoder_forwards=0,audit_model_fits=0)
    recursive_compare(results,rebuilt,check)
    check.yes(results['new_fits']==0,'no_refit')
    check.yes(results['new_forwards']==578 and results['cumulative_forwards']==3978,'analysis_budget_report')
    ar=read(run/'analysis_receipt.json')
    for field,path in [('models_sha256',run/'models.json'),('freeze_sha256',stage/'freeze.json'),('results_sha256',run/'results.json'),('predictions_sha256',run/'predictions.npz')]:
        check.yes(ar[field]==digest(path),'analysis_receipt_identity',field)
    check.yes(ar['prediction_count']==prediction.size and ar['source_count']==n and ar['new_fits']==0,'analysis_receipt_counts')
    return dict(status='PASS_INDEPENDENT_PROSPECTIVE_SOURCE_AUDIT',producer_status=rebuilt['status'],fixed_models_checked=72,
                scalar_predictions_checked=int(prediction.size),complete_sources=n,incomplete_sources=incomplete,
                primary_cross=rebuilt['metrics']['cross'],secondary_same=rebuilt['metrics']['same'],limitations=limitations,
                prior_encoder_forwards=3400,new_scientific_encoder_forwards=578,cumulative_scientific_encoder_forwards=3978,
                audit_encoder_forwards=0,audit_model_fits=0)


def main():
    ap=argparse.ArgumentParser()
    for arg in ['repo','run','prior','refit','data','output']:ap.add_argument('--'+arg,type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    files=[p for p in args.run.rglob('*') if p.is_file() and p.suffix in ['.json','.jsonl','.npz']]
    files += [args.prior/'manifest.json',args.prior/'inference/artifacts.json',args.prior/'forward_ledger.jsonl',args.refit/'fits.json']
    before={str(p):digest(p) for p in files};check=Checks()
    result=dict(status='FAIL',review='Independent CPU reconstruction; no producer modules imported',audit_encoder_forwards=0,audit_model_fits=0,
                scientific_scope='New source IDs outside this probe/refit pool, after class and endpoint were selected on development. No external dataset, acquisition-group independence, general edit-family, real-defect or baseline-replacement claim.',
                geometry_primitives='Inherited from independent probe-transfer auditor SHA36142ecfc0d4d8dee5303135462d5fbf1fea31bf9faa64834e1206c2356b2ab8; native editing, bilinear resize and Gaussian convolution reconstructed without producer imports.',
                statistical_scope='Paired source bootstrap with full ratio recomputed per shared source resample; all model/operator/position/strength observations stay within source. Conditional on fixed states/reference; no refit uncertainty.')
    try:result.update(audit_confirmation(args,check))
    except Exception as exc:result['error']=repr(exc);raise
    finally:
        unchanged={str(p):digest(p) for p in files}==before
        result.update(check_counts=dict(check.counts),maximum_errors=dict(check.maximum_errors),inputs_sha256=before,inputs_unchanged=unchanged,auditor_sha256=digest(__file__),numpy=np.__version__)
        if not unchanged:result['status']='FAIL_INPUT_CHANGED'
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({k:result[k] for k in ['status','producer_status','fixed_models_checked','scalar_predictions_checked','complete_sources','maximum_errors'] if k in result},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
